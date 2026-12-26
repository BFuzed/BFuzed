#pragma once
// What the user has set: values for each model (shared by its levels), for the computer, for the program and for Studio, and presets. Only what differs from Auto is kept, in UserData/settings.json,
// UserData/presets.json and UserData/studio.json (which BFuzed Studio reads before the server is there). Where several places say something, the first of these counts:
//   1. a change made since the server started,  2. the command line,  3. the configuration file,  4. what the user set earlier,  5. the preset of the model,  6. Auto.
// What a value may be stands in the table (config/option_table.hpp), what goes together in the rules (config/option_rules.hpp).
//
// change() is the one way in, for the page, the tray and scripts: it holds a change against the table and the rules, says what else it changes and what waits for a reload, and makes it, or, asked only to
// try, does not. A value set by hand is never replaced quietly by another one.
#include <algorithm>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config/option_rules.hpp"
#include "config/option_table.hpp"

namespace bfuzed::config {
// What a load with certain words would take, as the engine program works it out without loading anything.
struct Plan {
    double vram = 0, ram = 0;                                 // bytes
    std::string text;                                         // "A sixth of the model then lies in RAM."
    std::string problem;                                      // it would not load, and why; empty: it would
    std::string key;                                          // the setting that is too large, and
    Json largest;                                             // the largest value of it that fits
};

class UserSettings {
public:
    // What the settings ask of the rest of the server. Each may be empty, and is called without a lock.
    struct Around {
        std::function<Facts(Family)> facts;
        std::function<double(Family)> load_seconds;           // how long a load of this model takes here; 0: nobody knows
        std::function<double()> now;                          // seconds since 1970
        // Something is different now. `live`: the engine that runs can take some of it over at once.
        std::function<void(bool live)> changed;
        std::function<Family()> last;                         // of the model that was loaded last
        std::function<std::string(const std::string& name)> level_id;                        // of a level by any of its names; empty: there is none
    };
    struct Refused {
        int status = 400;
        const char* code = "invalid_value";
        std::string key;                                      // the setting it is about
        std::string message;                                  // the sentence under its row
    };

    UserSettings(std::string folder, Around around);          // UserData
    // Reads what is kept; `notes`: what the user has to know (a file that could not be read, settings of an older version taken over).
    void open(std::vector<std::string>& notes);
    // The words of the command line, or those of a configuration file for this model (Both: for each). What a model cannot take is left out for it; `notes` then says so.
    enum class From { File, Line };
    void words_of_this_run(From from, Family f, const std::vector<std::string>& words, std::vector<std::string>& notes);

    // ---- asked by the server ----
    // The value in force: what is set, or what Auto stands for; Null: Auto, and it is worked out elsewhere.
    Json value(const std::string& key, Family f = Qwen) const;
    double number(const std::string& key, Family f = Qwen, double otherwise = 0) const;
    std::string text(const std::string& key, Family f = Qwen) const;
    bool on(const std::string& key, Family f = Qwen) const;
    std::string by(Family f, const std::string& key) const;   // "you", "preset", "command_line", "file"; empty: Auto
    std::string chosen(const std::string& key, Family f) const;                   // a text that is set; empty: Auto. No fact is asked for, so whoever gives them may ask
    std::string preset(Family f) const;                       // its name; empty: Auto
    bool modified(Family f) const;                            // the user has set something beside it
    bool has_preset(const std::string& name) const;           // Auto as well; written in any way that words_with() understands
    std::vector<std::string> preset_names() const;            // without Auto
    std::vector<std::string> custom(Family f) const;          // what differs from Auto of the settings that an engine reads, in words: "Context length 64K"
    std::string studio_values() const;                        // JSON: what is set of Studio's group: {"on-close":"quit"}

    // The words for the engine program, without those that name files of the model.
    std::vector<std::string> engine_words(Family f) const;
    // The same with a preset in the place of the model's own, for a request that names one ("Qwen 4 35B:Coding"): only what counts at once is different. False: there is no such preset.
    // The name counts whatever its capital letters, blanks, '-' and '_' are.
    bool words_with(Family f, const std::string& preset, std::vector<std::string>& words) const;
    // Who has set a value for such a request, as by() says it; `name`: the preset as it is called.
    std::string by_with(Family f, const std::string& preset, const std::string& key, std::string& name) const;
    // What stands in the way of a load, before anything is read; empty: nothing that is known.
    struct Obstacle { std::string key, text, keys; };
    std::optional<Obstacle> obstacle(Family f) const;

    // An engine has been started with engine_words(f); it is ready, and `autos` says what Auto came to ({"max-seq": 214016}); it has ended.
    void engine_starts(Family f);
    void engine_ready(const Json& autos);
    void engine_ended();
    std::vector<std::string> waiting() const;                 // settings that the engine that runs does not have yet
    void planned(std::optional<Plan> with, std::optional<Plan> now);          // what the reload would take; asked for by whoever has seen that something waits

    // ---- asked by the page, the tray and scripts; the answers are JSON ----
    std::string topic(Family f) const;
    // `would_be`: for a body with "try": the words for the engine program as they would be then.
    bool change(const Json& body, std::string& answer, Refused& no, std::vector<std::string>* would_be = nullptr);
    bool preset_call(const std::string& what, const Json& body, std::string& answer, Refused& no);       // save, apply, revert, rename, copy, delete, import
    bool preset_text(const std::string& name, std::string& text) const;                                  // for the export
    bool pin(const Json& body, std::string& answer, Refused& no);
    // `shell`: "powershell", "cmd", "sh"; `more`: words that are no settings (the port, the folder).
    std::string command(Family f, const std::string& shell, bool everything, const std::string& model, const std::vector<std::string>& more = {}) const;
    Family shown() const;                                     // of the model that is loaded, or was last

    // ---- for a backup ----
    Json give(bool studio) const;                             // Null: nothing is set
    bool take(bool studio, const Json& data, std::string& err);                   // Null: as on the first day
    struct Difference { std::string what, now, then; };
    bool differences(bool studio, const Json& data, std::vector<Difference>& all, std::vector<std::string>& notes, std::string& err) const;
    std::vector<std::pair<std::string, std::string>> paths_in(const Json& data) const;                    // files and folders that such a part names: "Adapters", "D:\\x.safetensors"
    Json give_presets() const;
    bool preset_differences(const Json& data, std::vector<Difference>& all, std::vector<std::string>& notes, std::string& err) const;
    bool take_presets(const Json& data, std::string& err);

private:
    struct Preset {
        Values values;
        Family of = Both;                                     // the model it was made with
        double used = 0;
        int order = 0;
        Json rest;                                            // what a newer version has written there
    };
    struct Model {
        Values own;                                           // Null: Auto by hand, although the preset says something else
        std::string preset;
    };
    // Everything that is kept. A change works on a copy, which takes the place of this one when it holds.
    struct Kept {
        std::map<Family, Model> models;
        Values shared;                                        // of the computer, the program and Studio
        std::vector<std::string> pins = {"reasoning-effort", "temp"};
        std::map<std::string, Preset> presets;
        std::set<std::pair<Family, std::string>> changed;     // since the server started: they win over the command line (Both: the shared ones). Not written down
        Json rest, rest_studio;                               // {"<section>": {...}}: settings that this version does not know
    };
    struct Held { Json value; const char* from = nullptr; };  // from: null: Auto
    const std::string* preset_named(const std::string& name) const;                                       // as it is called; null: there is none
    Kept with_preset(Family f, const std::string& preset) const;                                           // as if it had been applied, but for what needs a reload
    struct Running {
        Family f;
        std::map<std::string, std::string> values;            // of the settings that need a reload, as JSON text
        Kept before;                                          // what was kept then: what "Discard" goes back to
        Kept live;                                            // what is in force for its requests: the changes that count at once are in it
        Json autos;
        bool ready = false;
    };
    struct Edit {                                             // a change on its way
        Family f = Qwen;
        Kept kept;                                            // as it would be
        Facts facts;
        std::vector<std::string> touched;                     // what was named
        std::vector<std::pair<std::string, std::string>> along;               // what is changed with it, and the sentence about it

        bool named(std::string_view key) const { return std::find(touched.begin(), touched.end(), key) != touched.end(); }
    };

    const Values& own(const Kept& k, const Option& o, Family f) const;
    Values& own(Kept& k, const Option& o, Family f) const;
    Held held(const Kept& k, const Option& o, Family f) const;
    static bool means(const Preset& p, const Option& o, Family f, Json& v);                              // whether the preset says something of this setting that this model knows, and what
    Values in_force(const Kept& k, Family f) const;
    std::vector<std::string> words(const Kept& k, Family f, bool all, const Facts& facts) const;
    std::vector<std::string> waiting_in(const Kept& k) const;
    bool modified(const Kept& k, Family f) const;
    std::string row(const Kept& k, const Option& o, Family f, const Judged& j, const Facts& facts, int order, const std::vector<std::string>& waits) const;
    std::string holds(const Values& v, Family f, const Facts& facts) const;                               // "Temperature 0.3, context length 64K"

    bool set(Edit& e, const std::string& key, const Json& given, Refused& no) const;
    void reset(Edit& e, const Option& o) const;
    bool settle(Edit& e, Refused& no) const;                  // the rules: what is changed along, what cannot be
    // The answer, and unless it is only a try, the change. `live`: the engine that runs can take some of it over. `more`: JSON members for the answer.
    bool finish(Edit& e, bool only_try, bool& live, std::string& answer, Refused& no, const std::string& more = {});
    bool save(const Kept& k, std::string& err, bool all = false) const;                                   // those of the three files that are not as they were
    static Json settings_json(const Kept& k);
    static Json studio_json(const Kept& k);
    static Json section_json(const Kept& k, Scope s, const Json* rest);
    static Json presets_json(const Kept& k);
    static Json json_of_pins(const std::vector<std::string>& pins);
    static void first_presets(Kept& k);
    static bool read_settings(const Json& j, Kept& k, std::string& err);
    static void read_studio(const Json& j, Kept& k);
    static bool read_presets(const Json& j, Kept& k, std::string& err);
    bool take_old_file(Kept& k, std::string& note) const;
    Facts facts(Family f) const;                              // of the computer, and what the engine that runs says of Auto. Without the lock
    double clock() const { return around_.now ? around_.now() : 0; }

    const std::string folder_;
    const Around around_;
    mutable std::mutex mu_;
    Kept kept_;
    std::map<From, std::map<Family, Values>> run_;            // the command line, the configuration file
    std::optional<Running> running_;
    Family last_ = Both;                                      // of the engine that ran last; Both: none did yet
    std::optional<Plan> plan_with_, plan_now_;
};

std::vector<std::pair<std::string, std::vector<std::string>>> split_options(const std::vector<std::string>& words);          // {"--temp", {"0.7"}}, ...
// The words for the engine program that these values mean; `all`: what Auto stands for as well.
std::vector<std::string> words_of_values(Family f, const Values& v, const std::map<std::string, Judged>& judged, bool all = false);

}  // namespace bfuzed::config
