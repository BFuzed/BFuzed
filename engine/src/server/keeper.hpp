#pragma once
// The keeper looks after the engine: which model is loaded, why, how long it stays, and who waits for it.
//
// Four things say everything:
//   place   what is really there: nothing, a model that loads, one that serves, one that ends
//   want    what should be there, who wanted it, and whether running requests are waited for
//   holds   who has paused it: the user, the shortcut, a game; while there is one nothing is loaded, and what was there comes back afterwards
//   line    the requests that wait, in the order in which they came
// One thread compares place and want and does the next step. Everybody else, a person, a request, a time that is over, a download, only changes one of the other three and wakes it. So an order that comes while
// something is under way is never lost, and there is no state in which it is not known what comes next.
//
// Nothing automatic ever cuts off a running reply.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "server/board.hpp"
#include "server/engine_host.hpp"
#include "server/levels.hpp"
#include "server/load_help.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
enum class When {
    Ask,                                                      // requests run: nothing is done, and the answer says how many
    Idle,                                                     // when they have finished
    Now,                                                      // they are cancelled; what does not end within 15 seconds goes with the engine
};

struct Who {                                                  // who wants it
    enum Kind { You, Request, Start, Download, Pause, Update, Error, Idle, AfterRequest } kind = You;
    std::string name;                                         // Request: the program that asks; Pause: what it was paused for; Update: "update", or another reason for the server to end: "restart", "stop"
};

class Keeper : public Module {
public:
    struct Options {
        EngineMaker engine = make_engine;
        std::string program;                                  // of the engine
        std::string state;                                    // the file in which it remembers a load that is under way: UserData/state.json; empty: nowhere
        std::function<std::string(const Level& level, bool loading, const std::string& message)> fault;        // writes the error file, gives its name; may be empty
        std::function<LoadHelp(const Level& level, const std::string& message)> help;                          // a load that failed: the engine's words in one short sentence for people, and the keys that would solve it; may be empty
        std::function<uint64_t(const std::vector<std::string>& buses)> vram;                                  // that these cards have together, for the line that says how a model lies; may be empty
        std::function<void(const std::string& level)> interrupted;                                             // the last run ended while this was to be loaded at the start: it is not tried again by itself; may be empty
    };
    Keeper(Levels& levels, Board& board, Timers& timers, Options opt);
    ~Keeper() override;

    // ---- the rules (settings "at-start", "load-on-request", "requests-change-model", "unload-after", ...) ----
    struct Rules {
        std::string at_start;                                 // a level (its id or a name of it), "last", or empty: nothing
        bool load_on_request = true;
        bool may_change = true;                               // requests may change the model
        std::optional<double> unload_after = 3600.0;          // seconds without requests; 0: after each request (ten seconds); empty: never
        double longest_wait = 600.0;                          // seconds that a request waits for a model
    };
    void set_rules(const Rules& r);                           // a running time follows at once

    // ---- what people want ----
    struct Result {
        enum Is {
            Done,                                             // it is so already
            Begun,                                            // it is under way
            Waits,                                            // it is done when `running` requests have finished
            Busy,                                             // When::Ask, and `running` requests are in the way: nothing was changed
            Refused,                                          // `code`, `message`
        } is = Done;
        int running = 0;
        std::vector<std::string> clients;                     // whose they are, each once
        std::string code, message, keys;                      // keys: what would help, a JSON array as in a note; may be empty
        uint64_t order = 0;                                   // for wait()
    };
    // `fresh`: anew, also when it is loaded. An empty id: the one before, or the usual one. What nobody would ask for again (at the start, after an update or a download) is
    // waited for, some minutes, when it is not here or not complete yet: its drive may come late, or the library has not seen its last file.
    Result load(const std::string& id, When when, const Who& who, bool fresh = false);
    Result unload(When when, const Who& who);
    Result stop_loading();
    // `by`: "you", "shortcut", "game"; `name`: of the game. `until`: seconds since 1970; empty: until resume().
    Result pause(const std::string& by, const std::string& name, When when, std::optional<double> until = {});
    Result resume(const std::string& by, bool load = true);   // takes away the pause of this one; empty: of everybody. `load`: what was there comes back when the last one is gone
    bool change_now();                                        // what waits for running requests is done at once; false: nothing waits
    bool cancel_change();                                     // or not at all; what requests wait for is then answered by the model that is loaded
    void keep(bool on);                                       // this time it stays loaded
    // Until what an order wanted is so, or it failed, or something else is wanted meanwhile (Refused, "replaced"), or whoever asked has gone.
    Result wait(uint64_t order, Conn& who);
    void changed(const std::string& id, std::vector<std::string> reload);                                  // settings of this level: these wait until it is loaded again
    void levels_changed();                                    // a level has come or gone, or another one is the usual one
    void free_vram(uint64_t bytes);                           // on the cards, whenever somebody has looked
    // Takes over what a load brings along ("preset", "set") before the model is loaded; false: it has answered by itself. Set while the server is put together.
    std::function<bool(Asked& a, const std::string& id)> settings;

    // ---- what requests want ----
    struct Asking {
        std::string model;                                    // as the request names it; empty: it does not
        std::string client;                                   // "Open WebUI"; empty: it does not say
        bool alone = false;                                   // nobody runs beside it (a measurement); only for those who may manage
    };
    // The place of one request: first in the line, then in the engine. Whatever it holds is given back when it goes.
    class Place {
    public:
        enum class Is { Ready, Waits, Refused };
        ~Place();
        Place(const Place&) = delete;
        Place& operator=(const Place&) = delete;
        Is wait(double most);                                 // until it is Ready or Refused, so many seconds at the most: then Waits, and the place in the line is kept
        void leave();                                         // the client has gone: wait() returns at once. From any thread
        std::pair<std::string, std::string> why() const;      // `reason` and `text` as they are at this moment; empty: it does not wait. From any thread
        void on_cut(std::function<void()> f);                 // `f`: the requests are ended at once and this one has not gone; close its connections
        void begun();                                         // nobody else can answer it any more (the client has the beginning of its answer): an engine that falls now has cut it off. From any thread

        int port = 0;                                         // Ready: where its engine listens,
        std::string key;                                      // and what that wants to see
        Level level;                                          // Ready: what answers
        int status = 0, retry_after = 0;                      // Refused
        std::string code, message;
        std::string reason, text;                             // Waits: "loading", "unloading", "change", "alone", and a sentence

    private:
        friend class Keeper;
        struct Inner;
        explicit Place(std::shared_ptr<Inner> in);
        std::shared_ptr<Inner> in_;
    };
    std::unique_ptr<Place> line_up(const Asking& a);

    // ---- how it is ----
    struct Status {
        std::string state;                                    // "none", "unloaded", "loading", "ready", "unloading", "paused", "failed", "updating"
        std::optional<Level> model;                           // the one it is about
        bool loaded = false;
        int running = 0, queued = 0;
        long long pid = 0;                                    // of the engine that is there
        std::string why, then;                                // the two sentences
        std::string json;                                     // the topic "engine"
    };
    Status status() const;
    // For the parts that build on it: an engine is there, what it reports, it has gone, the state is another one. On the thread that found out, no lock held.
    struct Told {
        std::function<void(const Level& level, Engine& engine, double seconds)> ready;                       // seconds: that the load took
        std::function<void(const Json& report)> report;       // everything it says
        std::function<void(const EngineEnd& end, bool loading)> gone;
        std::function<void(const Status& now)> changed;       // the topic has been put: each state once, in their order, and that of a load before its engine is started
    };
    void tell(Told to);                                       // one more who is told, while the server is put together; what he does not care for stays empty
    bool ask_engine(const std::string& path, const std::string& json, int timeout_ms, Engine::Reply& r);   // false: none is loaded, or it does not answer

    std::vector<Route> routes() override;                     // /v1/load, unload, reload, load/stop, pause, resume, keep, change/cancel, change/now
    void start() override;                                    // what is to be loaded at the start
    void stop() override;                                     // the engine ends in order; whoever waits is told

private:
    void load_awaited();

    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
