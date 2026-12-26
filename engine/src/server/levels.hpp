#pragma once
// What the keeper and the programs' API want to know of the levels on this computer. The library knows their files, the settings how each is started, the catalogue what they are called; server/level_book.* puts
// it together. Tests have a list of their own.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "util/json_out.hpp"

namespace bfuzed {
struct Level {
    std::string id;                                           // "qwen4-35b/BFuzed6.59": its name in every call and every topic
    std::string family, level;                                // "qwen4-35b", "BFuzed6.59"
    std::string name, number;                                 // "Qwen 4 35B", "6.59"
    bool lossless = false;
    bool ready = false;                                       // everything it needs is here
    std::string problem;                                      // else: why not, in a sentence: "The PLE is missing (41.0 GB)."
    bool by_request = true;                                   // requests may load it
    std::string api;                                          // its official name in the API: "qwen4-35b:6.59"
    std::string nick;                                         // a name that the user has given to this level: "fast"; empty: none
    std::string api_name;                                     // one that the user has given to its model (--alias); empty: none
    int context = 0;                                          // that it has when it is loaded; 0: not known before
    bool vision = false;
    double last = 0.0;                                        // when it was loaded last, seconds since 1970; 0: never

    std::string title() const { return name + " " + level; }                                               // "Qwen 4 35B BFuzed6.59"
    std::string brief() const { return name + " " + number; }                                              // "Qwen 4 35B 6.59"
    std::string model_api() const { return api.substr(0, api.rfind(':')); }                                // "qwen4-35b"
    std::string in_api() const { return api_name.empty() ? api : api_name; }                               // what a reply of it says in `model`
    bool operator==(const Level& o) const { return id == o.id; }
};
// {"id", "family", "level", "name", "number", "lossless", "api", "api_family", "nick"}: as `model` stands in the topics
JsonObject to_json(const Level& l);

// Any thread may ask, and every answer comes at once, without a look at a drive (but looked(), start()).
class Levels {
public:
    virtual ~Levels() = default;
    virtual std::vector<Level> all() const = 0;               // those that are here, complete or not; the one loaded last first
    virtual std::optional<Level> find(const std::string& id) const = 0;
    // What a name means, whoever writes it: a level ("qwen4-35b:6.59", "Qwen 4 35B BFuzed6.59", "6.59", an id, the name of a file, a nickname), or a model ("qwen4-35b", "Qwen 4 35B": its level used last, else the
    // recommended one, that is ready). Upper and lower case, blanks, '-', '_', '/' and a ":latest" behind it make no difference. A preset may stand behind one more colon: "qwen4-35b:6.59:Coding".
    struct Meaning {
        std::optional<Level> level;                           // that it names, ready or not; or the one that its model stands for now
        std::string family;                                   // "qwen4-35b", when it says a model and not which level of it
        std::string preset;                                   // "Coding"
        std::string no;                                       // it names something that cannot be had: why, in a sentence. Nothing else may answer in its place, but the loaded one when that is what it names
    };
    // All of it empty: nobody knows the name (many programs send "gpt-4o"). `by_request`: a request says it. The name of a model then means one of those levels that requests may load.
    virtual Meaning meaning(const std::string& name, bool by_request = false) const = 0;
    std::optional<Level> named(const std::string& name, bool by_request = false) const { return meaning(name, by_request).level; }
    // The folders have been looked through once since the start. False: not yet, and more may come. It is waited for so many seconds at the most.
    virtual bool looked(double patience = 0.0) const { (void)patience; return true; }
    // Where nothing is named: the one loaded last that is ready, else the recommended one, else any that is ready; empty: none is. `by_request`: of those that requests may load.
    virtual std::optional<Level> usual(bool by_request = false) const = 0;
    struct Coming { std::string text; int seconds = 0; };     // seconds: until it may be here; 0: nobody knows; -1: not without the user
    virtual Coming coming() const = 0;                        // none is ready, and one is on its way: "Qwen 4 35B BFuzed6.59 is being downloaded: 42.1 of 71.7 GB. Try again in 4 minutes."; else empty
    // Goes up with its files and with the settings that it needs a load for: one that did not load may be tried again.
    virtual uint64_t version(const std::string& id) const = 0;

    struct Start {
        std::vector<std::string> words;                       // the command line of its engine: its files and its settings, as they are now
        std::string preset;                                   // "Coding"; empty: Auto
        bool modified = false;                                // not quite as the preset has it
        std::string err;                                      // it cannot be started: why, for the user,
        std::string keys;                                     // and what would help: a JSON array of keys as a note has them; empty: nothing
    };
    virtual Start start(const std::string& id) = 0;           // its engine is about to be started; may look at the files
    virtual Start check(const std::string& id) const { (void)id; return {}; }                              // what stands in the way of a start, before anything is done for it
    virtual void loaded(const std::string& id, double seconds) = 0;                                        // it is ready, and that took so long: it is the one used last now
    virtual double usual_seconds(const std::string& id) const = 0;                                         // how long it takes to load on this computer; 0: it was never loaded
};

}  // namespace bfuzed
