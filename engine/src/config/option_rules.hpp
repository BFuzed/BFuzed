#pragma once
// The rules between settings, in one place: what cannot be chosen now and why, what has no effect, what can do harm, what Auto comes to. judge() looks at the values of one model and at the facts of the
// computer and says it for every setting; it changes nothing and asks nobody. The page shows it beside each row, a change is held against it before it is made (config/user_settings.hpp), and a load that is
// asked for is, too: so nothing that these rules know is found out only after a model file has been read.
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "config/option_table.hpp"

namespace bfuzed::config {
// What is known of the computer and of the files. Nobody has to know everything: what is empty is not known, and then no rule speaks of it. Sizes in GB of 2^30 bytes.
struct Facts {
    struct Gpu {
        std::string name;                                     // "RTX 5090"
        int series = 0;                                       // 30, 40, 50; 0: not one that BFuzed runs on
        double total = 0, free = 0;                           // free: without what BFuzed itself holds
    };
    std::vector<Gpu> gpus;                                    // as nvidia-smi numbers them
    bool gpus_known = false;
    double ram_total = 0, ram_free = 0;
    double level = 0;                                         // bits of the level that is loaded, or was loaded last; 16: BFuzed16
    std::optional<bool> draft_model, checksums, pdfium;       // is there
    std::string draft_size;                                   // "0.8 GB": what a download of it would bring
    std::optional<std::string> ffmpeg;                        // its version; empty: none was found
    double cache_disk_free = -1, cache_disk_used = -1;        // of the disk that holds the prompt cache; what the cache takes there
    std::string cache_disk;                                   // "D:"
    struct Level { std::string id, title, off; };             // "qwen4-35b/BFuzed6.59", "Qwen 4 35B BFuzed6.59", why it cannot be loaded now
    std::vector<Level> levels;                                // those on this computer
    bool levels_known = false;
    std::function<std::string(const std::string& name)> level_id;                            // of a level by any of its names; empty: there is none
    std::map<std::string, std::string> folders;               // by setting: where it lies when none is chosen
    std::map<std::string, std::string> adapters;              // by path: why an adapter cannot be used
    struct MergedCopy { double bytes = 0, free = -1; std::string drive; bool there = false; };
    std::optional<MergedCopy> lora_copy;                      // adapters that change the experts need a copy of the model with them in it
    double lora_unused = 0;                                   // bytes of such copies that no adapter in use needs
    std::map<std::string, Json> autos;                        // what Auto comes to, as the engine says it, by setting
    struct Trouble {                                          // the next start would fail
        std::string key, text;                                // the setting that asks for too much, or that it is about; why
        Json works;                                           // the nearest value that works; Null: Auto
        bool model = false;                                   // no setting does: the model itself needs more than there is
    };
    std::optional<Trouble> trouble;
    std::optional<bool> battery;                              // there is one
    bool windows = true, studio = true;                       // studio: BFuzed Studio belongs to this installation
};

struct Say {
    enum Kind {
        Lock,                                                 // it cannot be set, or not to this: with the way out
        Failed,                                               // it no longer works, or a load failed with it
        Harm,                                                 // it can do harm; it can be set all the same
        Mute,                                                 // no effect now
        Fact,                                                 // to know, no warning
        Given                                                 // where the value comes from
    } kind;
    std::string text;
    std::string keys;                                         // JSON: the ways out, as in the notes of the server ([{"what", "text", ...}]); empty: none
};

struct Known {                                                // a choice that only this computer has: a card, a model
    std::string value, title, text, off;                      // off: why it cannot be chosen now
};

struct Judged {
    std::vector<Say> says;                                    // the most important first
    std::vector<Known> choices;                               // behind those of the table
    std::map<std::string, std::string> off;                   // choices of the table that cannot be chosen now, and why
    std::optional<double> low, high;                          // narrower bounds than those of the table
    bool absent = false;                                      // there is nothing to set on this computer: no row
    std::optional<bool> good;                                 // Kind::State: it is there and can be used
    std::string state;                                        // and what it is: "FFmpeg 7.1 found."
    Json standard;                                            // what Auto is now
    std::string standard_text, standard_why;                  // in words, where the value does not say it; "because reasoning is off"

    const Say* first(Say::Kind k) const {
        for (const Say& s : says) if (s.kind == k) return &s;
        return nullptr;
    }
};

using Values = std::map<std::string, Json>;                   // by key; Null or absent: Auto

// `v`: the values in force. The answer has an entry for every setting of the table that this model has.
std::map<std::string, Judged> judge(Family f, const Values& v, const Facts& facts);

// The sampling values that Auto stands for: what the makers of the model recommend, with reasoning and without it, or what a generation_config.json of the user says.
struct Recommended { double temp = 1, top_p = 0.95; int top_k = 20; double presence = 0; std::string why; };
Recommended recommended(Family f, bool reasons, const Json& generation_config);

double kv_bytes_per_token(Family f, const std::string& kv);   // of a conversation, on the card
int gpus_chosen(const Json& gpu, const Facts& facts);         // how many cards a value of "gpu" names; Auto: those there are, two at most

// A value of Auto as the engine tells it (true, 32768, "dflash2"), as a value of the setting. False: it is none.
bool auto_value(const std::string& key, Family f, const Json& told, Json& value);

// value_text() with the names that only this computer knows: "RTX 5090 and RTX 3090", "Qwen 4 35B BFuzed6.59 with Coding".
std::string value_text(const Option& o, Family f, const Json& v, const Facts& facts);

}  // namespace bfuzed::config
