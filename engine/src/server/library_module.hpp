#pragma once
// The library (server/library.hpp) as a part of the server: the topic "library", everything below /v1/library, and GET /v1/files, from which a browser chooses files of this computer.
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "server/board.hpp"
#include "server/library.hpp"
#include "server/library_line.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class LibraryModule : public Module {
public:
    struct Options {
        NamedFiles named;                                     // what the command line says about files
        std::shared_ptr<const Catalog> catalog;               // null: the one that came with the program, until set_catalog()
    };
    LibraryModule(Board& board, Timers& timers, Notes& notes, Options opt);
    ~LibraryModule() override;

    Library& library() { return *library_; }

    // ---- what others know, asked for when it is needed; each of these may be missing. Set while the server is put together ----
    std::function<std::optional<Room>()> room;                // the memory that a model would find now
    std::function<void(const std::string& id, JsonObject& level)> level;                    // their members of a level: "used", "by_request", "loaded"
    std::function<LibraryOptions::Use(const std::string& path)> used;                       // who has a file in use
    // A file of the loaded model is to be deleted: the model is unloaded as the request says ("when"), and the file goes when engine() tells that it has ended. False: it is not done, and the request has its answer.
    std::function<bool(Asked& a)> unload;
    std::function<void()> refreshed;                          // the user has pressed Refresh: he wants to know what is new, elsewhere as well
    // What was found damaged is fetched: "qwen4-35b/BFuzed6.59", or a family and a role. Of the downloads, as if somebody had asked for it just now.
    std::function<void(const std::string& model, const std::string& role, bool load_after)> repair;
    void on_change(std::function<void()> f) { hearers_.push_back(std::move(f)); }           // the library has changed, or what it recommends; on the thread that found out

    // ---- what others tell, at any time ----
    void set_catalog(std::shared_ptr<const Catalog> c);
    void touched();                                           // something of theirs in the topic is different now: memory, a level that was loaded
    // The level that an engine has in its hands ("qwen4-35b/BFuzed6.59"), so its files are in use; empty: there is none. `loads`: it reads them now, and nothing of ours reads beside it.
    void engine(const std::string& id, bool loads);

    Advice advice(const std::string& family) const;           // which level suits this computer, by the memory that the topic goes by

    // ---- a load has found that something is damaged. All files of the level are read and compared, and it is not loaded meanwhile ----
    void suspect(const std::string& id);
    bool suspected(const std::string& id) const;              // that is under way
    // Somebody wants it repaired. True: nobody knows yet what is damaged, so it is looked at first; then `repair` is called, or it is said that there are no errors. False: it is known already.
    bool look_first(const std::string& model, const std::string& role, bool load_after);

    std::vector<Route> routes() override;
    void start() override;
    void stop() override;

private:
    void heard(const LibraryEvent& e);
    void put(bool changed = false);                           // the topic; `changed`: the levels may be other ones now, so whoever hears of it is told in any case
    void tick(bool changed = false);                          // once a second while something moves and somebody looks
    void look_at_folder(const Picture& p);                    // the note about a models folder that is not there
    DeletePlan plan_of(Asked& a) const;                       // the files that a request means: "paths", or "model" with or without "level" and "role"
    struct Doomed { std::vector<std::string> paths; std::string title; };
    void erase_now(Doomed d);                                 // on a thread of its own
    struct Doubt {                                            // files that are checked because a load has found something damaged
        std::string model, role, title;
        std::set<std::string> jobs;                           // those that have not ended
        bool damaged = false, repair = false, load_after = false;
        std::string failed, why;                              // a file that could not be checked: the sentence, and the word of the reason
    };
    struct Called {                                           // for a line of the log, while it lives: as it is typed and marked as ours, or, of a file that nobody knows, its own name
        std::string name;
        bool ours = false;
        const char* line() const;
    };
    Called called(const std::string& title) const;
    bool doubt(Doubt d);                                      // false: there is nothing to look at, or it is known already
    bool looked_at(const std::string& job, const std::optional<JobStatus>& end);            // a check has ended, or was given up (empty); false: it was not one of these

    Board& board_;
    Timers& timers_;
    Notes& notes_;
    std::mutex put_mu_;                                       // one picture after the other
    std::shared_ptr<const Catalog> catalog_;
    mutable std::mutex mu_;                                   // all of these
    Timers::Id timer_ = 0;
    bool over_ = false, loads_ = false;
    std::string engine_;
    std::map<std::string, Advice> advice_;                    // by family
    std::vector<Doubt> doubts_;
    std::set<std::string> ended_;                             // jobs whose end was dealt with
    std::vector<Doomed> doomed_;                              // deletes that wait until the engine has ended,
    std::vector<std::thread> threads_;                        // and those that are done now
    std::vector<std::function<void()>> hearers_;
    std::unique_ptr<Library> library_;                        // the last one: nothing of it runs any more when the others go
};

}  // namespace bfuzed
