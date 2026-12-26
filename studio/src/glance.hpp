#pragma once
// What the server says about itself, as plain data for the tray, the menu and the mini window: the topics `glance`, `work`, `pulse`, `memory` and `readings` of its stream. Sentences come finished from the server
// and are shown as they are, so that tray, page and terminal never say two different things.
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "grammar/json_value.hpp"

namespace bfuzed::studio {
using Json = grammar::JsonValue;

// Reading JSON that may lack anything.
const Json* at(const Json* j, std::string_view key);
std::string text_at(const Json* j, std::string_view key);
double number_at(const Json* j, std::string_view key, double otherwise = 0);
std::optional<double> maybe_at(const Json* j, std::string_view key);
bool yes_at(const Json* j, std::string_view key, bool otherwise = false);

// `Ended`: there is no server; the others are the engine's own words.
enum class State { Ended, Starting, None, Unloaded, Loading, Ready, Working, Unloading, Paused, Failed, Updating };

struct Level {
    std::string id, name, number;                             // "qwen4-35b/BFuzed6.59", "Qwen 4 35B", "6.59"
    bool loaded = false;
    std::optional<double> seconds;                            // it usually takes to load
};

struct Notice {                                               // worth a notification of Windows
    std::string id, text, to;                                 // to: a place of the interface
    struct Key { std::string what, text, to, path, body; };
    std::vector<Key> keys;
    bool silent = false;
};

struct Glance {
    State state = State::Starting;
    std::string name, number, why, then;                      // "Qwen 4 35B", "6.59", and the two sentences
    bool lossless = false;
    int running = 0, queued = 0;
    std::optional<double> percent, left;                      // while it loads
    std::string change, change_to;                            // what waits for running requests, as a sentence; load, unload, reload, pause
    std::string holds;                                        // paused by whom: "game", "you", "shortcut"; several with a blank between them
    std::string game;                                         // the name of the program it is paused for
    double until = 0;                                         // when the pause ends by itself; 0: it does not
    std::vector<std::string> can;                             // load, unload, pause, resume ...
    std::optional<double> free_vram;                          // bytes
    std::vector<Level> levels;                                // that can be loaded now, the one used last first
    std::vector<std::string> presets;
    std::string preset;
    bool modified = false;
    struct { int count = 0; std::optional<double> percent, left; std::string text; } downloads;
    std::string update;                                       // "BFuzed 1.3 is available"
    int errors = 0;
    std::vector<Notice> notices;
    std::string theme;                                        // "dark", "light", "system"; empty: nothing chosen, dark

    bool able(std::string_view what) const;
    std::string model() const { return name.empty() ? "" : number.empty() ? name : name + " " + number; }
};
Glance read_glance(const Json& j);

struct Parts {                                                // of a memory, in bytes: ours, and what other programs hold
    double weights = 0, kv = 0, buffers = 0, cache = 0, others = 0;
    double ours() const { return weights + kv + buffers + cache; }
};
struct Card : Parts {
    std::string index, name;                                  // index: as the driver counts them
    double total = 0, used = 0, free = 0;                     // bytes
    std::optional<double> load, temperature, power, limit;    // %, degrees, W, and the most it may take
    std::optional<double> clock, in, out;                     // MHz; bytes a second to the card and from it
    bool slowed = false;                                      // by its heat
};
struct Request {
    std::string id, client, phase, reason;                    // phase: prefill, reasoning, generating, tool, queued; reason: why it waits, "8 are running"
    bool test = false;                                        // a question of the page itself
    std::optional<double> speed, read, prompt, output;        // tokens a second, tokens; read: of the prompt, what came from the cache too
    double started = 0;
};

struct Figures {                                              // live, only while somebody looks at them
    std::optional<double> output, prefill, last_output, last_prefill;                                  // tokens a second
    std::vector<Request> running;                             // and behind them those that wait
    std::vector<Card> cards;                                  // the main one first
    std::vector<float> light;                                 // output of the last seconds of work, oldest first
    std::vector<float> flash;                                 // prefill of the same seconds
    int queued = 0, parallel = 0;                             // parallel: so many may run at the same time
    struct { bool known = false; double requests = 0, output = 0, refused = 0; } today;
    struct : Parts { double total = 0, free = 0; } ram;       // total 0: not known
    struct { double weights = 0; std::optional<double> cache; } disk;                                  // weights that are read from it while it answers; the prompt cache on it
    std::optional<double> cpu;                                // %
    struct { bool known = false, on = false, begun = false; int passes = 0, repaired = 0, damaged = 0; } verified;
    struct { double at = 0, context = 0; std::string draft; bool vision = false; } loaded;             // the model: since when, with what; at 0: none is
    std::vector<std::string> unused;                          // cards that the engine leaves alone
    std::string next;                                         // what comes: "idle_at", "stays", ...
    double next_after = 0;                                    // seconds without a request, then it unloads
    double next_at = 0, failed_at = 0;                        // seconds since 1970; 0: not known
    struct Ended { std::string id, client, end, reason; bool test = false; double at = 0; std::optional<double> prompt, output, speed, first; };
    std::vector<Ended> recent;                                // the last requests, the newest first
    std::map<std::string, std::string> names;                 // that the user has given to clients
    struct { std::string name; double speed = 0, done = 0, bytes = 0; } download;                      // the one that comes in now; bytes a second, bytes
    struct Coming { std::string name, state; double done = 0, bytes = 0; std::optional<double> left; };
    std::vector<Coming> coming;                               // all that are not finished
    void work(const Json& j);
    void engine(const Json& j);
    void ended(const Json& j);                                // topic `recent`
    void downloads(const Json& j);
    void clients(const Json& j);
    void memory(const Json& j);
    void readings(const Json& j);
    void pulse(const Json& message);                          // {"all": ...} or {"add": ...}

    // What the page makes out of the topics by itself, by the same rules (web/base/known.js, web/places/activity/request.js).
    std::string who(const std::string& client, bool test) const;                                       // the name the user has given, "Unnamed", "Try it"
    std::optional<double> speed_of(const Request& r) const;   // while a prompt is read the speed belongs to it only when it is read alone
    std::optional<double> free_vram() const;                  // of all cards the engine uses

private:
    void read_cards();
    Json read_;                                               // the last word of `readings`
};

// Figures, sizes and times as the interface writes them (web/base/format.js), so that it and what this program draws never differ.
std::string int_text(double v);                               // "11,005"
std::string speed_text(double tokens_a_second);               // "391", "11,400", "9.4"
std::string gb_text(double bytes);                            // VRAM and RAM, in GB of 2^30: "28.4", "32", "0.05"
std::string size_text(double bytes);                          // files, drives, PCIe, in GB of 10^9: "2.1 GB", "530 MB"
std::string span_text(double seconds);                        // "0.31 s", "8.1 s", "42 s", "12 min", "1 h 2 min"
std::string about_text(double seconds);                       // what is only guessed, in whole steps: "9 s"
std::string tokens_text(double n);                            // "64K", "1M", never more than there is
std::string percent_text(double part);                        // "42 %"; what is not finished is never 100 %
std::string clock_text(double seconds_since_1970);            // "15:48"
std::string when_text(double seconds_since_1970);             // today the clock alone, "yesterday 22:10", "23 December 09:12"
std::string left_text(double seconds);                        // "5 s", "12 min", "2 h"

}  // namespace bfuzed::studio
