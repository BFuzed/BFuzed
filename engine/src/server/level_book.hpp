#pragma once
// The levels of this computer as the keeper and the programs' API see them: put together of what the library knows of their files, the settings of how each is started, and the catalogue of what suits this
// computer. What it knows by itself is little: when each was loaded last, how long that took, and whether requests may load it (UserData/levels.json).
//
// A picture is made when the library changes and when settings do, so an answer to a request costs a look into a table.
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "server/levels.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class LibraryModule;

class LevelBook : public Levels, public Module {
public:
    LevelBook(LibraryModule& library, Timers& timers, std::string file);
    ~LevelBook() override;

    // ---- what others know. Set while the server is put together; each may be missing ----
    std::function<void(const std::string& family, Start& s)> settings;                      // adds the words of its settings, its preset; or says in `err` what stands in the way
    std::function<void(const std::string& id)> begins;        // an engine of this level is about to be started with these words
    std::function<void(const std::string& id, double seconds)> was_loaded;                  // it is ready, and that took so long
    std::function<Coming()> on_its_way;                       // of the downloads: Levels::coming
    std::function<bool(const std::string& name)> is_preset;   // there is a preset of this name
    std::function<std::vector<std::string>()> presets;        // their names
    std::function<void()> changed;                            // the levels are other ones now

    void settings_changed();                                  // any of what these say is different
    bool ever() const;                                        // a level was loaded on this computer before, whether it is still here or not

    std::vector<Level> all() const override;
    std::optional<Level> find(const std::string& id) const override;
    Meaning meaning(const std::string& name, bool by_request = false) const override;
    bool looked(double patience = 0.0) const override;
    std::optional<Level> usual(bool by_request = false) const override;
    Coming coming() const override;
    uint64_t version(const std::string& id) const override;
    Start start(const std::string& id) override;
    Start check(const std::string& id) const override;
    void loaded(const std::string& id, double seconds) override;
    double usual_seconds(const std::string& id) const override;
    // The id of what a name says, whether it is here or not: "muse-30b/BFuzed4.46" of a level, "muse-30b" of a model; empty: nobody knows it.
    std::string id_of(const std::string& name) const;
    // Adds how the engine of this level calls itself in its replies: the official name, unless the user has given its model one of his own.
    void name_it(const std::string& id, std::vector<std::string>& words) const;

    std::vector<Route> routes() override;                     // POST /v1/library/level: may requests load it, its nickname; /v1/library/requests is the same
    void start() override;
    void stop() override;

private:
    struct Own { double last = 0.0, seconds = 0.0; bool by_request = true; std::string nick; };
    struct Word {                                             // what a plain name stands for
        std::string family, id, api;                          // the model; the level, empty: only the model; how what is meant is called
        int at = -1;                                          // the level: its place in `all`; -1: it is not here
        std::string why;                                      // and then: what stands in the way
    };
    struct Picture {
        std::vector<Level> all;                               // the one loaded last first
        std::vector<size_t> listed;                           // places in `all`, as the catalogue has them: the closest to the original first
        std::unordered_map<std::string, Word> words;          // by its plain names (names::plain)
        std::vector<std::string> models;                      // the plain names of models: somebody may write a level behind one that there is not
        struct Best { std::optional<Level> by_hand, by_request; };
        std::map<std::string, Best> best;                     // what a model without a level means; "": what nothing at all does
        std::map<std::string, uint64_t> versions;
        bool looked = false;
    };
    static std::string here(const Picture& p, const std::string& family, const std::vector<std::string>& more = {});                       // " Here: qwen4-35b:16, qwen4-35b:6.59."
    std::string nick_in_the_way(const std::string& id, const std::string& nick) const;                     // why this level cannot have this nickname; empty: it can
    void change(Asked& a);
    void look();                                              // makes the picture anew
    void save();
    std::shared_ptr<const Picture> picture() const;

    LibraryModule& library_;
    Timers& timers_;
    const std::string file_;
    mutable std::mutex mu_;
    mutable std::condition_variable news_;                    // another picture
    std::mutex look_mu_;                                      // one picture after the other
    std::map<std::string, Own> own_;
    std::shared_ptr<const Picture> picture_ = std::make_shared<Picture>();
    Timers::Id later_ = 0;
    bool saved_ = true;
};

}  // namespace bfuzed
