#pragma once
// Every option and every setting of BFuzed, once: its name, the values it takes, what Auto is, where it stands, when it counts, and the words for it.
//
// A key is the option without its dashes, unless the entry says otherwise. Settings that no engine reads are options of the server, which takes them from the command line as well.
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed::config {
enum Family : unsigned { Qwen = 1, Muse = 2, Both = 3 };      // Qwen 4 35B, Muse Glimmer 1.5 30B
Family family_of(uint32_t arch);                              // kArch... (bfuzed_format.hpp)
Family family_of(std::string_view id);                        // "qwen4-35b", "muse-30b"; Both: neither
const char* family_id(Family f);
const char* family_name(Family f);                            // "Qwen 4 35B"

// Whose value it is. A model's settings are shared by its levels and go into presets; the computer's exist once; Server: kept by the server beside the settings (port, network, keys, folders);
// Terminal: a way to use the program, or a second name for something above.
enum class Scope { Model, Computer, Program, Studio, Server, Terminal };
enum class Depth { Front, More, Rare };                       // seen at once; in the fold; in the second fold
enum class Kind {
    Switch,                                                   // true, false
    Choice, List,                                             // one of the choices; a List shows a figure or a few words beside each
    Level,                                                    // one of the choices, or a level of a model, with a preset behind it or not: "qwen4-35b/BFuzed6.59:Coding"
    Number,                                                   // with a fraction
    Count,                                                    // whole
    Steps,                                                    // whole; the choices are the usual ones, any other within the bounds is as good
    Size,                                                     // in `unit`, or "75%"
    Text, Long,                                               // one line, several
    Folder, File,                                             // a path
    Files,                                                    // [{"path", "scale", "on"}]
    Keys,                                                     // a shortcut
    Pairs,                                                    // {"<token id>": value}
    Lines,                                                    // a list of texts
    State,                                                    // a folder whose content is what one wants to know (FFmpeg, PDFium)
    Apart,                                                    // another view of the setting `of`, without a value of its own
    Programs,                                                 // {"<path>": "pause" or "nothing"}; a change names only those it is about, null takes one out
    Secret };

template <class T>
struct Per {                                                  // one for both models, or one for each
    T qwen, muse;
    constexpr Per(T both) : qwen(both), muse(both) {}
    constexpr Per(T q, T m) : qwen(q), muse(m) {}
    constexpr T of(Family f) const { return f == Muse ? muse : qwen; }
};
inline constexpr double kNoBound = 1e300;

const char* word(Scope s);                                   // "model"
const char* word(Depth d);                                   // "front"
const char* word(Kind k);                                    // "switch"

struct Choice {
    const char* value;                                        // as on the command line; null: Auto, said as one of the choices
    const char* title;
    const char* text = nullptr;                               // a few words
    const char* figure = nullptr;                             // "78 %"
    unsigned families = Both;
};

struct Option {
    const char* key;
    Scope scope;
    const char* subject = nullptr;                            // the page of Settings it stands on; null: it has no row
    Depth depth = Depth::Front;
    Kind kind;
    const char* named = nullptr;                              // the option, where it is not called like the key
    const char* brief = nullptr;                              // "-c"
    const char* also = nullptr;                               // the other names it is known by, as they are typed: "--max-seq, --context-length" (usual_words)
    const char* part = nullptr;                               // a heading of its own inside the subject
    unsigned families = Both;
    bool reload = false;                                      // a running engine cannot take it over: it waits until the model is loaded again
    bool restart = false;                                     // read when the server starts
    bool by_server = false;                                   // an option that no engine reads
    Per<double> low = -kNoBound, high = kNoBound;
    double step = 0;
    const char* unit = nullptr;                               // tokens, GB, MB, MB/s, s
    bool slider = false;
    const char* zero = nullptr;                               // the word for 0, where 0 is a value beside the bounds: "Off"
    std::span<const Choice> choices = {};
    const char* foot = nullptr;                               // under the list of the choices
    Per<const char*> standard = nullptr;                      // Auto, as a word of the command line; null: worked out when it is asked for, or there is none
    Per<const char*> standard_text = nullptr;                 // what Auto is in words, where the value does not say it: "no limit"
    const char* of = nullptr;                                 // Kind::Apart

    // the command line
    const char* section = nullptr;                            // of --help; null: no option, or one that --help does not name
    const char* arg = nullptr;                                // "<N>"; null: no value
    const char *yes = "on", *no = "off";                      // of a Switch: its word; "": the option alone; null: nothing is said
    const char* terminal = nullptr;                           // the line in --help, where `help` does not make sense there

    const char* title;
    const char* full = nullptr;                               // the title where its heading is not seen: "Prompt cache in RAM"
    const char* help = nullptr;                               // one line
    const char* more = nullptr;                               // behind the question mark
    const char* find = nullptr;                               // what others call it, for the search: "n_ctx, num_ctx"

    std::string flag() const { return std::string("--") + (named ? named : key); }
    bool has(Family f) const { return (families & f) != 0; }
    bool setting() const { return scope <= Scope::Studio && kind != Kind::Apart; }             // has a value that somebody can set
};

std::span<const Option> options();
const Option* option(std::string_view key);                   // null: there is none
const Option* option_named(std::string_view flag);            // "--top-p"
std::vector<const Choice*> choices_of(const Option& o, Family f);

// ---- values ----
// A value is JSON: true, 0.7, "high", 24 or "75%" for a size, a list. Null is Auto everywhere.

Json json_of(bool v);
Json json_of(double v);
Json json_of(const std::string& v);

// The value as it is kept: "24 GB" is 24, 0.7000001 is 0.7. False with `err`, a sentence for the user that says what is a value here ("1 to 8 with this model.").
bool take_value(const Option& o, Family f, const Json& given, Json& kept, std::string& err);
// "qwen4-35b/BFuzed6.59:Coding" in its two parts. The colon of a drive is none.
struct AskedLevel { std::string level, preset; };
AskedLevel asked_level(const std::string& value);
// Auto as a value, where the table knows it; else Null.
Json standard_value(const Option& o, Family f);
// "64K", "24 GB", "High", "Off": the value in words. Null: "Auto".
std::string value_text(const Option& o, Family f, const Json& v);

// ---- the command line ----
// The words of a command line as this program has them: every name that an option is known by becomes its own, `--name=value` two words, `--no-<option>` its word off, an on/off option alone its word on, and
// `serve <model>`, `run <model> "<prompt>"`, `help` and their like the options they stand for. What is not known stays as it is. Doing it twice changes nothing.
std::vector<std::string> usual_words(const std::vector<std::string>& words);
const Option* option_called(std::string_view name);           // by any of its names: "-c", "--max-seq", "--no-ui"; null: there is none
// What a wrong option or word was meant to be, as it is typed: what does here what that one does in another program ("--vram <GB>" for "-ngl", "bfuzed status" for "ps"), or the one whose name, by whatever name it is
// known, is written almost like it. Empty: none is really near.
std::string nearest_option(const std::string& given);
// The option and its words for a value; nothing for Auto. And the value that such words mean; false: they are none for this option.
std::vector<std::string> words_for(const Option& o, const Json& v);
bool value_from(const Option& o, const std::vector<std::string>& words, Json& v);

// Whether a word of the command line is a number that this option takes, with one of the models at least; else `bounds`: "1 to 64". True for options that are no numbers.
bool number_fits(const Option& o, const std::string& word, std::string& bounds);
// What a command line says of one option: each value behind it, in their order; "" where it stands alone. Empty: it is not there.
std::vector<std::string> values_given(const std::vector<std::string>& words, std::string_view flag);

// Whether only the server reads this option of the command line.
inline bool of_the_server(const Option& o) { return o.by_server && o.section; }

std::string help_text(const std::string& word);               // --help; `word`: "all", every option, or what somebody looks for
std::string help_json();                                      // --help-json: the whole table

}  // namespace bfuzed::config
