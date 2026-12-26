#pragma once
// Looks for something new, for the catalogue of the models and for the program itself, and brings a new version of the program in when the user wants it.
//
// It looks some seconds after the start and then once a day, unless that is turned off; the plain requests for two files are all that goes out. A new version is told, and nothing is fetched before the user has
// said yes. Then only the parts in which something differs are fetched (server/package.hpp, server/downloads.hpp), the version is put together beside the one that runs, and when no request runs any more the
// server ends, change() puts the new one in place, and whoever has started the server starts the program anew. That one takes the old version back when the new one does not come up (server/versions.hpp).
//
// It starts before a model is loaded: whoever has gone back to the version before gets his settings of then back first.
//
// While nothing is looked for or fetched there is no thread: one timer waits for the next day.
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "platform/https.hpp"
#include "server/board.hpp"
#include "server/catalog_keeper.hpp"
#include "server/downloads.hpp"
#include "server/notes.hpp"
#include "server/package.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"
#include "server/versions.hpp"

namespace bfuzed {
// Why nothing can be changed here, for the user.
inline constexpr const char* kNotOurFolder = "BFuzed cannot change its own folder. Download the new version and unpack it over this one.";

struct UpdatesOptions {
    https::Sources sources;
    std::string project = "BFuzed/BFuzed";                    // at sources.releases and sources.raw
    std::string agent;                                        // User-Agent; the same for everybody
    std::string root, own;                                    // BFuzed/, and the version that runs
    std::string state;                                        // the file that remembers: UserData/updates.json
    std::string edited;                                       // where files of the page go that somebody has changed: UserData/edited
    std::string cannot;                                       // why the program cannot change its own folder, a sentence; empty: it can
    double first_look = 3.0, quiet = 60.0;                    // seconds after the start: of the first look; until something new is told
    double every = 24 * 3600.0;
};

class Updates : public Module {
public:
    Updates(UpdatesOptions opt, Board& board, Notes& notes, Timers& timers, Downloads& downloads, CatalogKeeper& catalog);
    ~Updates() override;

    // What the server does for it. None has to be there; they are set while the server is put together.
    enum class Restart { WhenIdle, Now, Not };                // when no request runs any more; at once; after all not
    struct Hooks {
        std::function<void(std::shared_ptr<const Catalog>)> catalog;                          // another catalogue is in force
        std::function<void(Restart)> restart;                 // the server is to end and to be started again. change() is called when everything else has ended
        std::function<std::string(const std::string& text)> restore_point;                    // makes one of the user's settings, `text` says what for; its name
        std::function<void(const std::string& name)> restore;                                 // the settings as they were then: the user has gone back to the version before
        std::function<std::string(const std::string& message, const std::string& detail)> fault;                                   // writes down that an update has failed: the name of the error's file
    } hooks;

    std::vector<Route> routes() override;
    void start() override;
    void listens();                                           // the server can be reached: when it is a new version, it has come up
    void stop() override;
    // After everything has ended, before the program is started again: puts the new version in place, if one is to be. False: nothing has changed.
    bool change();

    void automatic(bool on);                                  // the setting "Look for updates"
    void heard(const DownloadEvent& e);                       // of the downloads
    // Looks now. `done`: what came of it, as a sentence, on another thread. Is one under way already, its end is told.
    void look(std::function<void(const std::string& text)> done = {});
    void show_catalog();                                      // something that the topic "catalog" depends on has changed: the cards, what fits, a speed

private:
    struct Found {                                            // the newest version there is, when it is newer than this one
        std::string version, date, page, name, cannot;        // name: of its package for this computer; cannot: why this program cannot bring it in
        std::vector<std::string> news;
        PackageList list;
        uint64_t to_fetch = 0;
    };
    enum class State {
        None,
        Available,
        Fetching,
        Checking,                                             // it is put together, and every file compared
        Ready,                                                // it lies here and takes over at the next start
        Waiting,                                              // the server restarts as soon as it can
        Failed,
    };
    struct Failure {
        std::string version;
        std::string fault;                                    // "download", "files": it could not be put together, "place": or not be put in place, "start": it did not come up
        std::string message, detail;                          // for the user; what the system or the program said
        std::string error;                                    // the file of the error; empty: it is none of ours, such as a drive that is full
    };
    struct Remembered {                                       // UserData/updates.json
        double looked = 0.0, answered = 0.0;                  // the last try, the last that brought an answer; seconds since 1970
        double later = 0.0;                                   // until then the new version is not spoken of
        std::string skip;                                     // this version is not offered
        std::set<std::string> known;                          // CatalogKeeper::known
        std::vector<std::string> withdrawn;                   // signing keys that do not count any more
        std::string updated_from;                             // this version came from that one, and the user has not been told
        std::string point;                                    // the restore point that was made before it
        bool restore = false;                                 // the user goes back: the version that starts next takes the settings back
    };

    void begin(std::function<void()> work);                   // on a thread of its own, one after the other; the thread ends when nothing is left
    void look_now();
    bool look_for_catalog(https::Session& net);               // both: true when somebody has answered, with something of ours or with nothing at all
    bool look_for_version(https::Session& net);
    bool fetch(https::Session& net, const https::Request& r, std::string& body, https::Answer& a);
    void trouble(const https::Answer& a);
    void not_genuine(Signature s, const std::string& err);
    void withdraw(const std::string& by, const std::vector<std::string>& keys);
    void next_look(double seconds);

    // The user wants the version that was found. An error for him, or nothing.
    std::string get(const std::string& when);
    std::string from_file(const std::string& path, const std::string& when);
    void fetch_now();
    void put_together_now();
    void apply(const std::string& when);
    void not_now();
    void cancel();
    void fail(const std::string& fault, const std::string& message, const std::string& detail, bool ours = true);
    void set_state(State s);
    void follow();                                            // how far the download is, once a second
    void tell();                                              // the note about a new version, when it is time for it
    void show();                                              // the topic "update"
    void save();
    void load();
    bool may_change(std::string& why) const;

    const UpdatesOptions opt_;
    Board& board_;
    Notes& notes_;
    Timers& timers_;
    Downloads& downloads_;
    CatalogKeeper& catalog_;
    Versions versions_;

    mutable std::mutex mu_;                                   // of all below
    State state_ = State::None;
    std::unique_ptr<Found> found_;
    std::string when_;                                        // "idle", "now", "next start": what the user said
    std::optional<Failure> failed_;
    std::string trouble_kind_, trouble_, trouble_detail_;     // of the last look
    std::string from_file_;                                   // the package lies here: nothing is fetched
    std::string target_;                                      // change(): the version to be put in place
    bool going_back_ = false;                                 // that is the one before this one
    bool automatic_ = true;
    std::string previous_;                                    // the one to go back to
    int edited_ = 0;
    std::string edited_in_;
    double checking_ = 0.0;
    Remembered kept_;
    double started_ = 0.0;
    std::vector<std::function<void(const std::string&)>> waiting_;                            // for the end of a look
    bool looking_ = false;
    Timers::Id look_id_ = 0, tell_id_ = 0, follow_id_ = 0;

    std::mutex work_mu_;                                      // of the thread
    std::thread work_;
    std::deque<std::function<void()>> jobs_;
    bool working_ = false;
    std::atomic<bool> stop_{false};
    https::Connection* line_ = nullptr;                       // under way: stop() ends it
};

}  // namespace bfuzed
