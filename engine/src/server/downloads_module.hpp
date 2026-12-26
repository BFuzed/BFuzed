#pragma once
// The downloads (server/downloads.hpp) as a part of the server: what a level needs becomes a download, by the catalogue and by what the library has found; the topic "downloads", everything below /v1/downloads,
// the word when one is done or cannot go on, and "load when it is finished".
#include <cstdint>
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
#include "server/catalog.hpp"
#include "server/downloads.hpp"
#include "server/library.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class DownloadsModule : public Module {
public:
    struct Options {
        std::string dir;                                      // UserData/downloads: the list, and what is known of finished files
        https::Sources sources;
        std::string agent;                                    // User-Agent; the same for everybody
    };
    DownloadsModule(Board& board, Notes& notes, Timers& timers, Options opt);
    ~DownloadsModule() override;

    Downloads& all() { return downloads_; }
    // `f` gets every event after it was dealt with here. While the server is put together.
    void hear(std::function<void(const DownloadEvent&)> f) { hearers_.push_back(std::move(f)); }

    // ---- what others know and do; each of these may be missing. Set while the server is put together ----
    std::function<std::shared_ptr<const Catalog>()> catalog;
    Library* library = nullptr;
    std::function<void(const std::string& level)> load;       // a download that is to be loaded when it is finished is finished
    std::function<void(bool on)> awake;                       // one runs, or goes on by itself: the computer is to stay awake
    std::function<bool()> stays_awake;                        // and it does: for the topic
    std::function<bool(uint64_t bytes_per_second)> keep_limit;                                // the settings keep the limit for the next start; without them it is kept here
    std::function<std::string(const std::string& title, const std::string& message, const std::string& detail, const std::string& model)> fault;       // writes down that one has failed: the name of the error's file
    // A repair is wanted. True: nobody knows yet what is damaged, so the files are read first, and repair() comes when it is known.
    std::function<bool(const std::string& model, const std::string& role, bool load_after)> look_first;
    void repair(const std::string& model, const std::string& role, bool load_after);          // as if somebody had asked for it just now

    void library_changed();                                   // what is said to be downloaded may not be there any more
    // An engine reads the files of this level ("qwen4-35b/BFuzed6.59"): what is being fetched to their drives holds still until it is told that this is over (`loads` false). `loaded`: it is ready.
    void engine(const std::string& level, bool loads, bool loaded);

    std::vector<Route> routes() override;
    void start() override;
    void stop() override;

private:
    struct Request {                                          // what the page or a program asks for
        std::string model, role;                              // "qwen4-35b/BFuzed6.59", or "qwen4-35b" and "ple"; names are understood as well: "Qwen 4 35B BFuzed6.59"
        std::string folder;                                   // the models folder it goes to; empty: that of the library
        std::optional<std::set<std::string>> parts;           // the optional ones that come along; empty: all of them
        bool repair = false, newer = false, load_after = false;
    };
    struct Made {                                             // what becomes of it
        Wanted wanted;
        const CatalogFamily* family = nullptr;
        const CatalogLevel* level = nullptr;
        std::string folder;                                   // the models folder
        bool other_folder = false;                            // not that of the library: it has to be told
        struct Row { std::string role, title, about; uint64_t bytes = 0; bool there = false, optional = false; int file = -1; };                      // file: of `wanted`
        std::vector<Row> rows;                                // what the page shows of it; small texts are not among them
        bool first_level = false;
        std::string away;                                     // the drive of the models folder is not there: the sentence that says so
    };
    static Request read(const Asked& a);
    bool make(Asked& a, const Request& r, const Catalog& c, Made& m) const;                     // false: refused
    std::string plan(const Made& m) const;
    void add(Asked& a);
    void load_after(const std::string& id, bool on);

    void heard(const DownloadEvent& e);
    void put();                                               // the topic
    void tick();
    void look_later();                                        // the next tick, when somebody looks and something moves
    void tell(const DownloadStatus& d);                       // notes: what cannot go on, a full drive
    void take_note(const std::string& id);
    void adopt();                                             // half files that nobody has on his list
    void put_away(const std::function<bool(const DownloadStatus& d, const std::string& level)>& whom);                    // takes finished ones off the list
    void put_away_old();
    void keep_awake();

    Board& board_;
    Notes& notes_;
    Timers& timers_;
    const Options opt_;
    std::vector<std::function<void(const DownloadEvent&)>> hearers_;
    std::mutex engine_mu_;
    std::string loaded_;                                      // the level that is loaded,
    std::string read_for_;                                    // the one that an engine reads, and
    std::vector<std::string> read_;                           // its files
    std::mutex put_mu_;                                       // one picture after the other
    std::mutex mu_;                                           // the rest
    Timers::Id timer_ = 0, old_ = 0;
    bool over_ = false, awake_ = false;
    std::set<std::string> noted_;                             // ids of notes that are out
    std::thread adopting_;
    Downloads downloads_;                                     // the last one: nothing of it runs any more when the others go
};

}  // namespace bfuzed
