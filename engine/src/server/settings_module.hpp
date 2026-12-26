#pragma once
// What the user has set (config/user_settings.hpp) as a part of the server: the topics "settings" and "settings:<model>", the calls that change them, presets, pins, the settings of now as a command, and what
// the rest of the server has to know of all this.
//
// A change is on the drive before it is answered; then it counts: in the server's own rules (on_change), in the engine that runs where that can take it over at once. What needs the model to be loaded again waits,
// and everybody who looks sees it with its price.
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "config/config_file.hpp"
#include "config/user_settings.hpp"
#include "server/backup.hpp"
#include "server/board.hpp"
#include "server/keeper.hpp"
#include "server/levels.hpp"
#include "server/load_help.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/settings_facts.hpp"
#include "server/start_plans.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class SettingsModule : public Module {
public:
    struct Options {
        std::string folder;                                   // UserData
        std::vector<std::string> words;                       // the command line, as it was given
        bool studio = false;                                  // BFuzed Studio belongs to this installation
        std::string engine;                                   // the engine program, for what a start would take; empty: nobody is asked
        config::ConfigFile file;                              // --config
    };
    // What is kept is read here, so that whoever is put together after this one can ask for it already.
    SettingsModule(Board& board, Timers& timers, Notes& notes, Options opt);
    ~SettingsModule() override;

    config::UserSettings& values() { return *values_; }       // values().on("statistics"), values().number("unload-after")
    const config::UserSettings& values() const { return *values_; }

    // ---- what others know, asked for when it is needed; each of these may be missing. Set while the server is put together ----
    std::function<std::vector<Level>()> levels;               // Levels::all
    std::function<std::string()> last;                        // the id of the level that was loaded last, or that would be loaded without a name
    std::function<std::string(const std::string& name)> level_id;                           // of a level by any of its names; empty: there is none
    std::function<std::string(const std::string& name)> id_of;                              // of a model or a level by any of its names, whether it is here or not; empty: nobody knows it
    std::function<bool()> has_battery;                        // this computer
    std::function<std::optional<std::pair<std::string, double>>()> holder;                  // the other program that holds most of the VRAM, and how much, in GB
    std::function<bool(const std::string& family)> draft_model;                             // it is on this computer
    std::function<double(const std::string& level)> load_seconds;                           // how long it takes here; 0: not known
    std::function<std::vector<std::string>(const std::string& level)> files;                // the words of the command line that name its files
    std::function<bool(const std::string& path, const std::string& json)> engine;           // asks the engine that is loaded; false: it did not say yes
    std::function<void(const std::string& level, std::vector<std::string>& words)> name_it; // adds how the engine of this level calls itself in its replies
    std::function<long long()> engine_pid;                    // its process; 0: none
    std::function<std::optional<std::vector<config::Facts::Gpu>>()> cards;                  // as nvidia-smi numbers them; what the engine that runs holds counts as free. Empty: not known yet

    // ---- what others tell ----
    bool set(const std::string& key, const Json& value);      // as if the user had set it: for a part that has a key of its own for the same thing. False: it cannot be
    void on_change(std::function<void()> f) { hearers_.push_back(std::move(f)); }           // something is set differently now; on the thread that did it, no lock held
    void touched();                                           // levels, cards, a disk: what the rules know of this computer may be different now
    void engine_starts(const std::string& level);             // with words_of(level)
    void engine_says(const Json& report);                     // {"listens": ..., "loaded": {..., "auto": {"max-seq": 32768}}}: it is ready, and what Auto came to
    void engine_ended();

    // ---- for whoever loads ----
    struct Words {
        std::vector<std::string> words;                       // the settings as its engine's command line, without the files of the model
        std::string preset;                                   // "Coding"; empty: Auto
        bool modified = false;                                // not quite as the preset has it
        std::string err, keys;                                // it cannot start with them: why, for the user, and what he can do (JSON, as in a note)
    };
    Words words_of(const std::string& level) const;           // "qwen4-35b/BFuzed6.59", or the family alone: all of its levels have the same settings
    void add_to(const std::string& level, Levels::Start& s) const;                          // the same, behind the words that name its files
    std::string running() const;                              // the level whose engine is there; empty: none is
    std::string level_for(config::Family f) const;            // the one that runs, or that would be loaded of this model; empty: there is none
    std::vector<std::string> waiting() const { return values_->waiting(); }                 // settings that the engine that runs does not have yet
    std::vector<std::string> custom() const { return values_->custom(values_->shown()); }   // what differs from Auto, in words: "Context length 64K"
    Keeper::Rules rules() const;                              // of loading and unloading
    // What a load brings along: {"preset": "Coding", "set": {"max-seq": 65536}}. False: it cannot be, and the request is answered.
    bool with_load(Asked& a, const std::string& level);

    // A model did not load, and the engine says so: the short sentence for the user, and the keys that solve it.
    LoadHelp help(const std::string& level, const std::string& message) const;

    // The parts of a backup: "settings", "presets", "studio".
    std::vector<BackupPart*> backup();

    std::vector<Route> routes() override;                     // /v1/settings, /v1/presets/..., /v1/pins, /v1/command
    void start() override;
    void stop() override;

private:
    class Part;

    config::Facts facts(config::Family f) const;
    void put();                                               // the topics
    void changed(bool live);
    void tell_engine();
    void plan();                                              // in the background: what the next start would take, and what Auto comes to
    void look_at_plan();                                      // on the thread of the plans
    void plan_again(double seconds);                          // once, for one that was too young to be asked for anew
    void forget_plans();                                      // those of settings that are not so any more
    void look_at_adapters(const std::vector<std::string>& files, const std::vector<std::string>& words);     // on the thread of the plans: whether they can be used, and what they need
    std::string copies_folder() const;                        // of the merged copies of a model with adapters in it
    void delete_copies(Asked& a);                             // those that no adapter in use needs
    bool in_use(const std::filesystem::path& copy) const;     // the engine that runs may lie on it, or be writing it
    std::vector<std::string> not_settings() const;            // what the command line of this run says besides: the port, the folder. Never a key
    void get(Asked& a);
    void change(Asked& a);
    void preset(Asked& a, const std::string& what);
    std::string model_of(const std::string& name) const;      // the id of what a call names; what nobody knows as it is
    void name_by_id(Json& body) const;                        // the same for "model" in the body of a call
    void command(Asked& a);
    void answer(Asked& a, bool ok, const std::string& json, const config::UserSettings::Refused& no);

    Board& board_;
    Timers& timers_;
    Notes& notes_;
    const Options opt_;
    std::vector<std::string> said_;                           // what the user has to know after the files and the command line were read
    std::unique_ptr<config::UserSettings> values_;
    std::vector<std::unique_ptr<Part>> parts_;
    std::vector<std::function<void()>> hearers_;

    std::mutex put_mu_, tell_mu_;                             // one after the other: the last word is the newest
    mutable std::mutex mu_;                                   // the rest
    std::string running_;                                     // the level whose engine is there
    bool ready_ = false;
    Timers::Id later_ = 0, again_ = 0;
    bool over_ = false;
    mutable config::Facts of_computer_;                       // looked up now and then
    mutable double looked_ = -1e9;
    struct Found {                                            // in folders that the user can choose
        double at = -1e9;
        std::string ffmpeg_dir, pdfium_dir, cache_dir;
        std::string ffmpeg;
        bool pdfium = false;
        DiskRoom disk;
    };
    mutable std::map<config::Family, Found> found_;
    struct Planned { std::vector<std::string> words; StartPlan plan; double at = -1e9; };
    std::map<config::Family, Planned> planned_;               // of the level that runs, or would be loaded
    std::vector<std::string> started_;                        // what the engine that runs was started with
    std::optional<StartPlan> now_;                            // and what that takes
    struct Adapters {                                         // as the engine has looked at them
        std::string of;                                       // the words that it was asked with
        std::map<std::string, std::string> wrong;             // by path: why it cannot be used; "": it can
        std::optional<config::Facts::MergedCopy> copy;
        std::string copy_file;
        double unused = 0;
    };
    Adapters adapters_;
    StartPlans plans_;                                        // the last one: its thread uses all of the others
};

}  // namespace bfuzed
