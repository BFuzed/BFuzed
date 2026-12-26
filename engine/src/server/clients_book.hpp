#pragma once
// Every request of the programs, from the moment it comes until long after its end: what the front knows of it (whose it is, what it asked for, what it waits for) and what the engine tells of it
// (serve/reporter.hpp), put together. Figures and names only, never what was asked or answered.
//
// It makes the topics
//   work      what runs and what is queued, the speed of now, the sums of today            while somebody looks, twice a second at most
//   pulse     the last 300 seconds of work, over a change of the model as well
//   recent    the last 50 requests that have ended; the last 500 are kept, over a new start of the server, too
//   clients   who has asked in the last hour, and who was refused, why, and what can be done about it
// and tells the statistics of each request that has ended.
#include <array>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "chat_format.hpp"
#include "server/board.hpp"
#include "server/levels.hpp"
#include "server/routes.hpp"
#include "server/statistics.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class ClientsBook {
public:
    // What it asks of others. Each may be empty; all are called without a lock, from any thread.
    struct Around {
        std::function<std::string(const std::string& client)> shown;                          // the name that the user has given to a client
        std::function<Statistics::Today()> today;
        std::function<void(const FinishedRequest&)> finished;
        std::function<void(bool)> busy;                       // the first request has come, the last one has ended
        // Who has set a value that the client did not bring: "you", "preset" and its name, ...; empty: Auto.
        std::function<std::pair<std::string, std::string>(const std::string& family, const std::string& key)> by;
        // The same for a request that named a preset behind the model's name.
        std::function<std::pair<std::string, std::string>(const std::string& family, const std::string& preset, const std::string& key)> by_preset;

        std::function<std::string(const std::string& model, const std::string& message)> fault;                               // makes the file of an error and gives its name
        std::function<std::string(const std::string& website)> allow_website;                  // the body of the call that puts a website on the list

    };
    // `file`: UserData/requests.json; empty: nothing is kept over a new start. `write_after`: seconds from the first request that is not on the drive to its writing.
    ClientsBook(Board& board, Timers& timers, std::string file, double write_after, Around around);
    ~ClientsBook();
    ClientsBook(const ClientsBook&) = delete;
    ClientsBook& operator=(const ClientsBook&) = delete;

    void start();                                             // reads what was kept
    void write();                                             // to the drive, what is not there yet: before the end, when a model is unloaded
    void keep(bool on);                                       // whether requests are kept on the drive (they go with the statistics)

    // ---- told by the front ----
    struct Coming {
        std::string client;                                   // counted_client(); empty: it does not say
        std::string api;                                      // "chat" | "responses" | "messages" | "completions" | "embeddings"
        std::string device;                                   // another device; empty: this computer
        std::string asked;                                    // the model that it names,
        std::string preset;                                   // and the preset behind it; empty: none that there is
        bool test = false;                                    // the page's own question, the benchmark: in the list, in no sum
        // While it waits in front of the engine; both can be called from any thread, also when it does so no more:
        std::function<void()> cancel;                         // ends it
        std::function<std::pair<std::string, std::string>()> why;                              // what it waits for: "loading", "Qwen 4 35B BFuzed6.59 is loading."; empty: it does not
    };
    uint64_t come(Coming c);                                  // its number, from which its name is made: "r12"
    void passes(uint64_t n, const Level& answers, bool as_asked);                              // it goes to the engine; as_asked: the level that answers is the one it named, or it named none
    void waits_again(uint64_t n);                             // that one has ended before it did anything for it: another one is waited for
    void refused(uint64_t n, const std::string& code, const std::string& message, int status = 0);                              // in front of the engine; status: of the answer
    void cancelled(uint64_t n);                               // by a person, while it waited
    void left(uint64_t n);                                    // its client has gone. Of one that the engine has the engine tells the rest
    void answered(uint64_t n, int status);                    // the engine's answer has gone out; the engine tells the rest
    void cut_off(uint64_t n);                                 // the engine has ended in the middle of its answer
    void others_changed();                                    // the engine is in another state: what requests wait for can be something else
    // How many wait for their turn, those behind the ones that the engine answers at once included.
    size_t queued() const;
    // What the engine works on, in words: "Open WebUI: generating, 812 tokens". Of an engine that has just fallen: what it worked on then.
    std::vector<std::string> running() const;
    // Somebody who was not let in at all.
    void turned_away(const HttpRequest& req, const Caller& who, const Denied& why, const std::string& client, const std::string& address);              // address: of this server

    // ---- told by the keeper ----
    void engine_ready(const Level& level);
    void report(const Json& j);                               // everything the engine says; what is not about requests is passed over
    void engine_gone();
    void engine_error(const std::string& file);               // it has ended by itself, and this is the file of that error: the requests that ended with it have the same one

    // ---- asked by routes ----
    void list(Asked& a) const;                                // GET /v1/requests?before=&limit=&client=&end=
    void one(Asked& a) const;                                 // GET /v1/requests/r12
    // Ends one that waits in front of the engine: true. `in_engine`: the engine has it (its number is told), or all of them were meant.
    bool cancel(const std::string& id, uint64_t& in_engine) const;
    void cancel_waiting() const;                              // all that wait in front of the engine
    void renamed();                                           // a client is called something else from now on

private:
    struct Live {
        uint64_t n = 0;
        Coming c;
        std::string asked;                                    // the model it named, when another one answers
        std::string model;                                    // the id of the level that answers
        double came = 0.0, since = 0.0, passed = -1.0;        // on the wall; on the clock of rules; when it went to the engine (< 0: it has not)
        int prompt = -1, cached = 0;                          // as far as the engine has told
        bool begun = false;
        double begun_at = 0.0, beside = 0.0;                  // when, on the clock of rules, and crowd_ at that moment
        Timers::Id closes = 0;                                // the front has done with it, and the engine has not said how it ended
    };
    struct Past {                                             // one that has ended
        uint64_t n = 0;
        std::string client, api, device, asked, model, preset;
        bool test = false;
        double ended = 0.0, seconds = 0.0, waited = 0.0, prefill_seconds = 0.0, prefill = 0.0, first = 0.0, output_seconds = 0.0, speed = 0.0;
        int prompt = 0, cached = 0, output = 0, reasoning = 0, context = 0;
        int drafted = 0, kept = 0;                            // tokens that a draft had proposed, and those of them that became part of the reply
        int status = 0;                                       // of the answer to one that was refused or has failed; 0: not known
        std::string end, error, code, file;
        double at_once = 1.0;                                 // FinishedRequest::at_once
        Json ran, draft;
    };
    struct Refusals { std::array<uint32_t, 60> counts{}; double last = 0.0; std::string text, keys; };
    struct Refusal { std::string reason, text, keys; };       // the word for its kind, the sentence, what can be done about it (JSON)
    static Refusal refusal_of(const Past& p);
    struct Seen {
        std::string api, device;
        std::array<uint32_t, 60> counts{};                    // of the last hour, by minutes
        double last = 0.0;
        std::map<std::string, Refusals> refused;
    };
    struct Topic {                                            // one that is made anew when something has changed, not more often than twice a second, and only while somebody wants it
        std::string name;
        bool wanted = false, stale = true;
        double told = -1e9;
        Timers::Id later = 0;
    };

    void changed(Topic& t);                                   // without the lock
    void show(Topic& t);
    std::string work_json(bool manages);
    void show_soon();                                         // one that has just come is shown when it still waits a moment later; with the lock
    std::string recent_json() const;
    std::string clients_json();
    JsonObject to_json(const Past& p) const;
    static Json to_kept(const Past& p);
    static Past from_kept(const Json& j);
    void end(uint64_t n, Past p);                             // without the lock: it has ended, and everybody is told
    Past past_of(const Live& l) const;                        // under the lock: what the front knows of it, and the engine's last picture
    void close_later(uint64_t n, const std::string& end, const std::string& code, const std::string& message, int status);
    void seen(const Live& l);
    void seen_before(const Past& p);                          // the same of one that ended before this server began; under the lock
    std::string words_of(const Live& l) const;                // under the lock: what the engine is doing with it
    void fell(const Live& l);                                 // under the lock: the engine ends in the middle of it; what it did is asked for a moment later
    void note_refusal(const std::string& client, const std::string& api, const std::string& device, const std::string& reason, const std::string& text, const std::string& keys);
    void tick();                                              // the minutes of the last hour, up to now
    void count_crowd();                                       // under the lock: up to now, and how many the engine works on from now on
    void tell_busy();                                         // whether there are requests, to whoever wants to know that; without the lock
    std::string shown(const std::string& client) const { return around_.shown && !client.empty() ? around_.shown(client) : client; }
    void write_later();
    void say(const Past& p) const;

    Board& board_;
    Timers& timers_;
    const std::string file_;
    const double write_after_;
    const Around around_;

    mutable std::mutex mu_;
    std::mutex show_mu_;                                      // one picture after the other
    std::mutex busy_mu_;
    bool busy_ = false;                                       // as it was told last
    std::map<uint64_t, Live> live_;                           // in the order they came
    std::deque<Past> past_;                                   // oldest first
    uint64_t last_ = 0;                                       // number
    std::map<std::string, Seen> seen_;                        // by client; "": they do not say who they are
    int64_t minute_ = 0;
    Json picture_;                                            // the engine's last `work`
    int parallel_ = 0, context_ = 0;                          // of the engine that runs
    double crowd_ = 0.0, crowd_at_ = 0.0;                     // seconds of work, of all requests together: what a request had beside it comes out of the difference between its end and its beginning
    size_t at_once_ = 0;                                      // requests that the engine works on
    struct Best { double output = 0.0, prefill = 0.0; };
    double last_output_ = 0.0, last_prefill_ = 0.0;
    std::string last_model_;                                  // whose figures these are
    std::map<std::string, Best> best_;                        // by level
    std::string model_;                                       // that runs
    struct Second { double at = 0.0; Json output, prefill; double rest = 0.0; int failed = 0; };
    std::deque<Second> pulse_;
    uint64_t pulse_n_ = 0;                                    // number of the newest one
    Topic work_{"work"}, recent_{"recent"}, clients_{"clients"};
    bool keeps_ = true, unsaved_ = false, stopped_ = false;
    Timers::Id writes_ = 0, soon_ = 0;
    struct Fallen { double at = 0.0; std::string words; };
    std::map<uint64_t, Fallen> fallen_;                       // by number; the last ones
    struct { double at = -1e9; std::string file; } engine_error_;                             // the last one, on the clock of rules
    std::thread writer_;
};

}  // namespace bfuzed
