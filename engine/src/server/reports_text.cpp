#include "server/reports_text.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <regex>

#include "serve/utf8.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr const char* kFirst = "BFuzed report 1";
constexpr size_t kLine = 2000;                                // bytes of one line
constexpr size_t kFaultMost = 512 * 1024, kLogWhole = 8 * 1024 * 1024;
constexpr uint64_t kWorthIt = uint64_t{100} << 20;            // bytes of memory that are worth a word
constexpr size_t kLevels = 12, kCards = 8, kSettings = 60, kSaid = 60;

// Names of models as the API has them, where they differ from the names that files and settings have.
constexpr struct { const char *id, *name; } kNames[] = {{"muse-30b", "muse1.5-30b"}};

// ---------------------------------------------------------------------------------------------------------------- the table

#define BFUZED_LEVEL "none|other|[a-z][a-z0-9.]{1,15}(-[a-z0-9.]{1,12}){0,3}:[0-9]{1,2}(\\.[0-9]{1,2})?"

const std::vector<ReportForm> kForms = {
    {"kind", "summary|log|fault", "slf", 1, 1, "what kind of report it is"},
    {"number", "[0-9a-f]{12}", "slf", 1, 1, "a number by chance, another one every month"},
    {"version", "[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3} (windows|windows-studio|linux)", "slf", 1, 1, "version and edition of BFuzed"},
    {"system", "Windows [0-9]{1,2} [0-9]{4,6}|Linux [0-9]{1,2}\\.[0-9]{1,3}, glibc [0-9]\\.[0-9]{1,3}|other", "slf", 1, 1, "the operating system"},
    {"gpu", "none|(other|(NVIDIA )?((GeForce|Quadro|Tesla|TITAN|RTX|GTX|DGX)( [A-Za-z0-9+-]{1,14}){1,7}|[A-Z]{1,3}[0-9]{1,4}[A-Za-z0-9-]{0,16}( [A-Za-z0-9]{1,12}){0,3})), [0-9]{1,3} GB, "
            "driver ([3-9][0-9]{2}\\.[0-9]{2,3}(\\.[0-9]{2})?|not known), PCIe ([1-9] x(1|2|4|8|16|32)|not known)", "slf", 1, static_cast<int>(kCards), "a GPU, the fastest first"},
    {"cpu", "[0-9]{1,3} cores, (AVX2|AVX-512|not known)|not known", "slf", 1, 1, "the processor"},
    {"ram", "[0-9]{1,4} GB|not known", "slf", 1, 1, "the memory of the computer"},
    {"drive", "[0-9]{1,3}(\\.[0-9])? GB/s|not measured", "slf", 1, 1, "how fast the drive with the models is read"},
    {"day", "20[2-9][0-9]-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])", "slf", 1, 1, "the day it tells of"},
    {"fault", "load failed|engine ended|out of VRAM|out of RAM|drive error|damaged file|request failed|server error|page error|Studio error", "f", 1, 1, "what has gone wrong"},
    {"level", BFUZED_LEVEL, "slf", 0, static_cast<int>(kLevels), "a level that ran, the one with the most requests first"},
    {"state", "loading|working|ready|unloading|server", "f", 1, 1, "what the program was doing"}};

// The lines of the body that are figures. {n}: a number with commas, {d}: one with a fraction, {t}: seconds, {r}: tokens a second.
#define N_ "[0-9]{1,3}(,[0-9]{3}){0,4}"
#define T_ "[0-9]{1,6}(\\.[0-9]{1,2})? s"
#define R_ "[0-9]{1,3}(,[0-9]{3}){0,2}(\\.[0-9])? tokens/s"
#define P_ "(100|[0-9]{1,2}) %"
#define RATES_ "(" R_ "|middle " R_ ", one in ten below " R_ ", one in ten above " R_ ")"
const std::vector<ReportForm> kLines = {
    {"", "Worked for (a few minutes|[0-9]{1,2}\\.[0-9] hours)", "s", 1, 1, "hours in which at least one request was worked on"},
    {"", BFUZED_LEVEL, "s", 0, static_cast<int>(kLevels), "a level; the lines below it are about it"},
    {"", "  Loads: (1(, " T_ ")?|" N_ "(, quickest " T_ ", middle " T_ ", slowest " T_ ")?)", "s", 0, 1, "how often it was loaded, and how long that took"},
    {"", "  Loads that failed: " N_, "s", 0, 1, ""},
    {"", "  Context: " N_ " tokens", "s", 0, 1, "the longest conversation it was ready for"},
    {"", "  Requests at once: up to " N_, "s", 0, 1, ""},
    {"", "  Memory taken: [0-9]{1,4}\\.[0-9] GB (VRAM(, [0-9]{1,4}\\.[0-9] GB RAM)?|RAM)", "s", 0, 1, ""},
    {"", "  Setting: [A-Za-z0-9 ,.()/+-]{2,60} = (set|[A-Za-z0-9][A-Za-z0-9 .,%/+()-]{0,47}|-[0-9.,]{1,12})", "sf", 0, static_cast<int>(kSettings), "a setting that is not Auto"},
    {"", "  Requests: " N_, "s", 0, 1, ""},
    {"", "    (finished|tool calls|length limit|context full|cancelled|client left|failed|refused): " N_, "s", 0, 8, "how they ended"},
    {"", "  Prompt: (" N_ " tokens|middle " N_ " tokens, one in ten above " N_ " tokens, largest " N_ " tokens)", "s", 0, 1, ""},
    {"", "  From the prompt cache: " P_ " of the prompt tokens", "s", 0, 1, ""},
    {"", "  Prefill: " RATES_, "s", 0, 1, "how fast long prompts were read"},
    {"", "  First token: (" T_ "|middle " T_ ", one in ten above " T_ ", slowest " T_ ")", "s", 0, 1, "from the coming of a request"},
    {"", "  Output of a reply (alone|with (2 to 4|5 to 8|more) at once): " RATES_ ", " N_ " (reply|replies)", "s", 0, 4, ""},
    {"", "  Drafted tokens that were kept: " P_, "s", 0, 1, ""},
    {"", "Warnings and errors", "s", 0, 1, ""},
    {"", "  (once|" N_ " times): (WARNING|ERROR)  .+", "s", 0, static_cast<int>(kSaid), "a sentence of the clean log and how often it was said"}};

const std::regex& compiled(const char* form) {
    static std::map<const char*, std::regex> all;             // made once each; the tables above are the only forms there are
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    const auto at = all.find(form);
    return at != all.end() ? at->second : all.emplace(form, std::regex(form, std::regex::ECMAScript | std::regex::optimize)).first->second;
}
bool fits(const char* form, std::string_view value) { return value.size() <= kLine && std::regex_match(value.begin(), value.end(), compiled(form)); }

const ReportForm& form_of(std::string_view key) {
    for (const ReportForm& f : kForms)
        if (key == f.key) return f;
    return kForms.front();
}

// ---------------------------------------------------------------------------------------------------------------- figures

std::string fixed(double v, int digits) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.*f", digits, v);
    return b;
}
std::string whole(double v) { return console::grouped(std::llround(std::clamp(std::isfinite(v) ? v : 0.0, 0.0, 9e14))); }
std::string seconds(double v) { v = std::clamp(std::isfinite(v) ? v : 0.0, 0.0, 999999.0); return fixed(v, v < 10.0 ? 2 : v < 100.0 ? 1 : 0) + " s"; }
std::string rate(double v) { v = std::clamp(std::isfinite(v) ? v : 0.0, 0.0, 9e8); return (v < 99.95 ? fixed(v, 1) : whole(v)) + " tokens/s"; }
std::string percent(double share) { return std::to_string(static_cast<int>(std::lround(std::clamp(share, 0.0, 1.0) * 100.0))) + " %"; }
std::string gigabytes(uint64_t bytes) { return fixed(std::min(static_cast<double>(bytes) / static_cast<double>(1ull << 30), 9999.0), 1) + " GB"; }
std::string round_gigabytes(uint64_t bytes) { return std::to_string((bytes + (1ull << 29)) >> 30) + " GB"; }
std::string times(uint64_t n) { return n == 1 ? "once" : whole(static_cast<double>(n)) + " times"; }

// A sentence as it may stand in a report: one line, valid UTF-8, not longer than a line may be.
std::string one_line(std::string s) {
    s = sanitize_utf8(s);
    for (char& c : s)
        if (static_cast<unsigned char>(c) < 32 || c == 127) c = ' ';
    if (s.size() > 1900) {
        size_t end = 1890;
        while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) --end;
        s = s.substr(0, end) + " ...";
    }
    const size_t from = s.find_first_not_of(' ');
    if (from == std::string::npos) return {};
    s = s.substr(from, s.find_last_not_of(' ') + 1 - from);
    return report_leaks(s) ? "<line left out>" : s;
}

// ---------------------------------------------------------------------------------------------------------------- the last net

bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool digit(char c) { return c >= '0' && c <= '9'; }
bool either(char c) { return letter(c) || digit(c); }

// Whether four groups of figures with points between them begin here: an address in a network. This computer's own ones are none.
bool address_at(std::string_view l, size_t i) {
    if (i > 0 && (digit(l[i - 1]) || l[i - 1] == '.')) return false;
    size_t at = i;
    for (int group = 0; group < 4; ++group) {
        size_t n = 0;
        while (at < l.size() && digit(l[at])) ++at, ++n;
        if (n < 1 || n > 3) return false;
        if (group < 3 && (at >= l.size() || l[at++] != '.')) return false;
    }
    if (at < l.size() && (digit(l[at]) || l[at] == '.')) return false;
    const std::string_view a = l.substr(i, at - i);
    return a != "127.0.0.1" && a != "0.0.0.0";
}
bool clock_at(std::string_view l, size_t i) {                 // 14:07:31
    if (l.size() - i < 8 || (i > 0 && (digit(l[i - 1]) || l[i - 1] == ':')) || (l.size() - i > 8 && (digit(l[i + 8]) || l[i + 8] == ':'))) return false;
    return l[i] <= '2' && digit(l[i + 1]) && l[i + 2] == ':' && l[i + 3] >= '0' && l[i + 3] <= '5' && digit(l[i + 4]) && l[i + 5] == ':' && l[i + 6] >= '0' && l[i + 6] <= '5' && digit(l[i + 7]);
}

}  // namespace

bool report_leaks(std::string_view l) {
    constexpr std::string_view kFolders[] = {"home", "root", "mnt", "media", "tmp", "var", "usr", "opt", "etc", "run", "srv", "data", "Users"}, kKeys[] = {"sk-bf-", "sk-", "hf_"};
    const auto next = [l](size_t i) { return i < l.size() ? l[i] : '\0'; };
    for (size_t i = 0; i < l.size(); ++i) {
        const char c = l[i], before = i > 0 ? l[i - 1] : '\0';
        if (digit(c)) {
            if (address_at(l, i) || clock_at(l, i)) return true;
        } else if (c == ':') {                                // C:\...
            if (letter(before) && (i < 2 || !letter(l[i - 2])) && (next(i + 1) == '\\' || next(i + 1) == '/')) return true;
        } else if (c == '\\') {                               // \\computer
            if (next(i + 1) == '\\' && either(next(i + 2))) return true;
        } else if (c == '/') {                                // /home/...
            if (either(before) || (before != '\0' && std::string_view("._<>-").find(before) != std::string_view::npos)) continue;
            for (const std::string_view f : kFolders)
                if (l.substr(i + 1, f.size()) == f && next(i + 1 + f.size()) == '/') return true;
        } else if (c == '@') {                                // name@place.org
            if (!either(before) && (before == '\0' || std::string_view("._%+-").find(before) == std::string_view::npos)) continue;
            size_t at = i + 1;
            while (either(next(at)) || next(at) == '-') ++at;
            if (at > i + 1 && next(at) == '.' && letter(next(at + 1)) && letter(next(at + 2))) return true;
        } else if ((c == 's' || c == 'h') && !either(before)) {
            for (const std::string_view k : kKeys) {
                size_t n = 0;
                while (l.substr(i, k.size()) == k && n < 16 && either(next(i + k.size() + n))) ++n;
                if (n == 16) return true;
            }
        }
    }
    return false;
}

namespace {
// ---------------------------------------------------------------------------------------------------------------- the head

class Text {
public:
    Text() { s_ = std::string(kFirst) + "\n"; }
    // A value that does not have its form is said as `otherwise`.
    void head(const char* key, const std::string& value, const char* otherwise) { s_ += std::string(key) + ": " + (fits(form_of(key).form, value) ? value : otherwise) + "\n"; }
    void line(const std::string& s = {}) { s_ += s + "\n"; }
    size_t size() const { return s_.size(); }
    std::string take() { return std::move(s_); }

private:
    std::string s_;
};

std::string card_text(const ReportCard& c) {
    std::string link = "not known";                           // "PCIe 5.0 x16" -> "5 x16"
    int generation = 0, lanes = 0;
    if (const size_t at = c.link.find_first_of("0123456789"); at != std::string::npos && c.link.find('x') != std::string::npos) {
        generation = std::atoi(c.link.c_str() + at), lanes = std::atoi(c.link.c_str() + c.link.find('x') + 1);
        link = std::to_string(generation) + " x" + std::to_string(lanes);
    }
    const auto text = [&](const std::string& name, const std::string& driver, const std::string& l) { return name + ", " + round_gigabytes(c.vram) + ", driver " + driver + ", PCIe " + l; };
    const char* const form = form_of("gpu").form;
    // What does not have its form is left out by itself: a new kind of driver number does not cost the name of the card.
    const std::string name = fits(form, text(c.name, "not known", "not known")) ? c.name : "other";
    const std::string driver = fits(form, text(name, c.driver, "not known")) ? c.driver : "not known";
    return text(name, driver, fits(form, text(name, driver, link)) ? link : "not known");
}

void head_of(Text& t, const char* kind, const ReportHead& h) {
    t.head("kind", kind, "summary");
    t.head("number", h.number, "000000000000");
    t.head("version", h.version + " " + h.edition, "0.0.0 linux");
    t.head("system", h.system, "other");
    for (size_t i = 0; i < std::min(h.cards.size(), kCards); ++i) t.head("gpu", card_text(h.cards[i]), "none");
    if (h.cards.empty()) t.head("gpu", "none", "none");
    t.head("cpu", h.cores > 0 ? std::to_string(h.cores) + " cores, " + (h.vectors.empty() ? "not known" : h.vectors) : "not known", "not known");
    t.head("ram", h.ram > 0 ? round_gigabytes(h.ram) : "not known", "not known");
    const double drive = h.drive / 1e9;
    t.head("drive", drive >= 0.05 ? fixed(drive, drive < 9.95 ? 1 : 0) + " GB/s" : "not measured", "not measured");
    t.head("day", h.day, "2020-01-01");
}

void levels_of(Text& t, const std::vector<std::string>& levels) {
    for (size_t i = 0; i < std::min(levels.size(), kLevels); ++i) t.head("level", levels[i], "other");
}

void settings_of(Text& t, const std::vector<ReportSetting>& settings) {
    size_t n = 0;
    for (const ReportSetting& s : settings) {
        if (s.name.empty() || n == kSettings) continue;
        const std::string line = "  Setting: " + s.name + " = " + s.value;
        for (const ReportForm& f : kLines)
            if (std::string_view(f.kinds) == "sf") t.line(fits(f.form, line) && !report_leaks(line) ? line : "  Setting: " + s.name + " = set"), ++n;
    }
}

std::string rates(const ReportRange& r) { return r.n == 1 ? rate(r.middle) : "middle " + rate(r.middle) + ", one in ten below " + rate(r.low) + ", one in ten above " + rate(r.high); }

void level_of(Text& t, const ReportLevel& l) {
    t.line();
    t.line(fits(form_of("level").form, l.level) ? l.level : "other");
    if (l.loads) t.line("  Loads: " + whole(static_cast<double>(l.loads)) + (l.load_slowest <= 0.0 ? "" : l.loads == 1 ? ", " + seconds(l.load_middle) : ", quickest " + seconds(l.load_quickest) + ", middle " + seconds(l.load_middle) + ", slowest " + seconds(l.load_slowest)));
    if (l.failed_loads) t.line("  Loads that failed: " + whole(static_cast<double>(l.failed_loads)));
    if (l.context > 0) t.line("  Context: " + whole(static_cast<double>(l.context)) + " tokens");
    if (l.parallel > 0) t.line("  Requests at once: up to " + whole(l.parallel));
    const bool vram = l.vram >= kWorthIt, ram = l.ram >= kWorthIt;
    if (vram || ram) t.line("  Memory taken: " + (vram ? gigabytes(l.vram) + " VRAM" : "") + (vram && ram ? ", " : "") + (ram ? gigabytes(l.ram) + " RAM" : ""));
    settings_of(t, l.settings);
    const struct { const char* what; uint64_t n; } ends[] = {{"finished", l.done}, {"tool calls", l.tool}, {"length limit", l.length}, {"context full", l.context_full}, {"cancelled", l.cancelled}, {"client left", l.gone}, {"failed", l.failed}, {"refused", l.refused}};
    uint64_t all = 0;
    for (const auto& e : ends) all += e.n;
    t.line("  Requests: " + whole(static_cast<double>(all)));
    for (const auto& e : ends)
        if (e.n) t.line("    " + std::string(e.what) + ": " + whole(static_cast<double>(e.n)));
    if (l.prompt.n) t.line("  Prompt: " + (l.prompt.n == 1 ? whole(l.prompt.middle) + " tokens" : "middle " + whole(l.prompt.middle) + " tokens, one in ten above " + whole(l.prompt.high) + " tokens, largest " + whole(l.prompt.most) + " tokens"));
    if (l.cached >= 0.0) t.line("  From the prompt cache: " + percent(l.cached) + " of the prompt tokens");
    if (l.prefill.n) t.line("  Prefill: " + rates(l.prefill));
    if (l.first.n) t.line("  First token: " + (l.first.n == 1 ? seconds(l.first.middle) : "middle " + seconds(l.first.middle) + ", one in ten above " + seconds(l.first.high) + ", slowest " + seconds(l.first.most)));
    constexpr const char* kCrowd[4] = {"alone", "with 2 to 4 at once", "with 5 to 8 at once", "with more at once"};
    for (size_t i = 0; i < l.output.size(); ++i)
        if (const ReportRange& r = l.output[i]; r.n) t.line("  Output of a reply " + std::string(kCrowd[i]) + ": " + rates(r) + ", " + whole(static_cast<double>(r.n)) + (r.n == 1 ? " reply" : " replies"));
    if (l.accepted >= 0.0) t.line("  Drafted tokens that were kept: " + percent(l.accepted));
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Settings and levels
// ---------------------------------------------------------------------------------------------------------------------

ReportSetting report_setting(std::string_view key, config::Family f, const Json& value) {
    const config::Option* const o = config::option(key);
    if (!o || value.type == Json::Null || (o->scope != config::Scope::Model && o->scope != config::Scope::Computer)) return {};                                             // a port, a language, a shortcut tell nothing here
    ReportSetting r{o->full ? o->full : o->title, "set"};
    Json kept;
    std::string err;
    if (!config::take_value(*o, f, value, kept, err)) return r;
    switch (o->kind) {
        case config::Kind::Switch: case config::Kind::Choice: case config::Kind::List: case config::Kind::Number: case config::Kind::Count: case config::Kind::Steps: case config::Kind::Size:
            r.value = config::value_text(*o, f, kept);
            break;
        case config::Kind::Files:                             // adapters: how many, not which
            if (kept.type == Json::Arr) r.value = config::value_text(*o, f, kept);
            break;
        default: break;
    }
    return r;
}

std::vector<ReportSetting> report_settings(config::Family f, const Json& values) {
    std::vector<ReportSetting> all;
    for (const auto& [key, v] : values.o)
        if (ReportSetting s = report_setting(key, f, v); !s.name.empty()) all.push_back(std::move(s));
    return all;
}

std::string report_level(const std::string& id) {
    const size_t cut = id.find('/');
    if (cut == std::string::npos) return "other";
    std::string family = id.substr(0, cut), level = id.substr(cut + 1);
    for (const auto& n : kNames)
        if (family == n.id) family = n.name;
    if (level.rfind("BFuzed", 0) == 0) level.erase(0, 6);
    const std::string name = family + ":" + level;
    return fits(form_of("level").form, name) ? name : "other";
}

std::vector<ReportSaid> report_said(std::string_view lines) {
    std::map<std::string, size_t> known;                      // by the sentence without its figures
    std::vector<ReportSaid> all;
    while (!lines.empty()) {
        const size_t end = std::min(lines.find('\n'), lines.size());
        const std::string_view line = lines.substr(0, end);
        lines.remove_prefix(std::min(end + 1, lines.size()));
        // "+426.3 s  WARNING  The drive is slow."
        const size_t at = line.find(" s  ");
        if (line.empty() || line[0] != '+' || at == std::string_view::npos || at > 16) continue;
        const std::string_view said = line.substr(at + 4);
        const bool error = said.rfind("ERROR ", 0) == 0;
        if (!error && said.rfind("WARNING ", 0) != 0) continue;
        std::string sentence = one_line(std::string(said.substr(error ? 6 : 8)));
        if (sentence.rfind("Error: ", 0) == 0) sentence.erase(0, 7);
        if (sentence.empty() || sentence.rfind("Options: ", 0) == 0) continue;                    // what somebody could do about it: the sentence in front of it is the one that counts
        std::string shape(1, error ? 'e' : 'w');
        for (const char c : sentence)
            if (c < '0' || c > '9') shape += c;
        if (known.size() >= 300 && !known.contains(shape)) continue;                              // more kinds than that are no summary
        const auto [k, fresh] = known.emplace(std::move(shape), all.size());
        if (fresh) all.push_back({error, sentence, 1});
        else ++all[k->second].times, all[k->second].sentence = sentence;
    }
    // The engine says why, and the server says it once more with the name of the model in front: the longer one tells both.
    std::vector<ReportSaid> one;
    for (size_t i = 0; i < all.size(); ++i) {
        const auto holds = std::find_if(all.begin(), all.end(), [&](const ReportSaid& b) { return b.error == all[i].error && b.sentence.size() > all[i].sentence.size() && b.sentence.find(all[i].sentence) != std::string::npos; });
        if (holds != all.end()) holds->times = std::max(holds->times, all[i].times);
        else one.push_back(all[i]);
    }
    for (ReportSaid& s : one)                                 // (one may have been counted up after it was taken over)
        for (const ReportSaid& a : all)
            if (a.sentence == s.sentence) s.times = std::max(s.times, a.times);
    std::stable_sort(one.begin(), one.end(), [](const ReportSaid& a, const ReportSaid& b) { return a.error != b.error ? a.error : a.times > b.times; });
    return one;
}

// ---------------------------------------------------------------------------------------------------------------------
// The three texts
// ---------------------------------------------------------------------------------------------------------------------

std::string summary_text(const ReportHead& head, const ReportDay& day) {
    Text t;
    head_of(t, "summary", head);
    std::vector<std::string> levels;
    for (const ReportLevel& l : day.levels) levels.push_back(l.level);
    levels_of(t, levels);
    t.line();
    t.line("Worked for " + (day.hours < 0.05 ? "a few minutes" : fixed(std::min(day.hours, 25.0), 1) + " hours"));
    for (size_t i = 0; i < std::min(day.levels.size(), kLevels); ++i) level_of(t, day.levels[i]);
    std::vector<std::string> said;
    for (const ReportSaid& s : day.said)
        if (const std::string sentence = one_line(s.sentence); !sentence.empty() && said.size() < kSaid) said.push_back("  " + times(s.times) + ": " + (s.error ? "ERROR  " : "WARNING  ") + sentence);
    if (!said.empty()) {
        t.line();
        t.line("Warnings and errors");
        for (const std::string& s : said) {
            if (t.size() + s.size() + 1 > kSummaryMost) break;
            t.line(s);
        }
    }
    return t.take();
}

std::string log_text(const ReportHead& head, const std::vector<std::string>& levels, std::string_view lines, size_t most) {
    Text t;
    head_of(t, "log", head);
    levels_of(t, levels);
    t.line();
    most = std::min(most, kLogMost);
    const auto put = [&t](std::string_view part) {            // line by line through the last net; an empty one stands between two runs
        while (!part.empty()) {
            const size_t end = std::min(part.find('\n'), part.size());
            const std::string l = one_line(std::string(part.substr(0, end)));
            t.line(l);
            part.remove_prefix(std::min(end + 1, part.size()));
        }
    };
    if (lines.size() <= most) return put(lines), t.take();
    // The beginning tells how it was started and loaded, the end how it went on: both whole lines, the end the larger part.
    size_t from = lines.rfind('\n', most / 3), to = lines.find('\n', lines.size() - (most - most / 3));
    from = from == std::string_view::npos ? 0 : from + 1, to = to == std::string_view::npos ? lines.size() : to + 1;
    const std::string_view gap = lines.substr(from, to - from);
    put(lines.substr(0, from));
    t.line("... " + whole(static_cast<double>(std::count(gap.begin(), gap.end(), '\n'))) + " lines are left out here ...");
    put(lines.substr(to));
    return t.take();
}

const char* report_fault_name(ReportFaultKind k) {
    constexpr const char* kFaults[] = {"load failed", "engine ended", "out of VRAM", "out of RAM", "drive error", "damaged file", "request failed", "server error", "page error", "Studio error"};
    return kFaults[static_cast<size_t>(k)];
}

std::string fault_text(const ReportHead& head, const ReportFault& f) {
    Text t;
    head_of(t, "fault", head);
    t.head("fault", report_fault_name(f.kind), "server error");
    t.head("level", f.level.empty() ? "none" : f.level, "other");
    t.head("state", f.state, "server");
    t.line();
    if (!f.settings.empty()) settings_of(t, f.settings), t.line();
    t.line("Error: " + one_line(f.sentence));
    if (f.before.empty()) return t.take();
    t.line();
    t.line("The last lines before it");
    for (size_t i = f.before.size() > kFaultLines ? f.before.size() - kFaultLines : 0; i < f.before.size(); ++i)
        if (const std::string l = one_line(f.before[i]); !l.empty() && t.size() + l.size() < kFaultMost) t.line(l);
    return t.take();
}

// ---------------------------------------------------------------------------------------------------------------------
// Whether a text is a report
// ---------------------------------------------------------------------------------------------------------------------

const std::vector<ReportForm>& report_forms() { return kForms; }
const std::vector<ReportForm>& report_lines() { return kLines; }

bool is_report(std::string_view text, std::string& why) {
    const auto no = [&](const std::string& s) { why = s; return false; };
    if (text.empty() || text.back() != '\n') return no("It does not end with a line.");
    if (sanitize_utf8(std::string(text)) != text) return no("It is not UTF-8.");
    std::vector<std::string_view> lines;
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at);
        lines.push_back(text.substr(at, end - at));
        if (lines.back().size() > kLine) return no("Line " + std::to_string(lines.size()) + " is too long.");
        for (const char c : lines.back())
            if (static_cast<unsigned char>(c) < 32 || c == 127) return no("Line " + std::to_string(lines.size()) + " holds a sign that is none of a text.");
        if (report_leaks(lines.back())) return no("Line " + std::to_string(lines.size()) + " looks as if it held a folder, an address, a key or a time of the clock.");
        at = end + 1;
    }
    if (lines[0] != kFirst) return no("The first line is another one.");
    // the head
    char kind = 0;
    size_t i = 1, place = 0;
    std::vector<int> seen(kForms.size());
    for (; i < lines.size() && !lines[i].empty(); ++i) {
        const size_t colon = lines[i].find(": ");
        if (colon == std::string_view::npos) return no("Line " + std::to_string(i + 1) + " has no value.");
        const std::string_view key = lines[i].substr(0, colon), value = lines[i].substr(colon + 2);
        const auto f = std::find_if(kForms.begin(), kForms.end(), [&](const ReportForm& x) { return key == x.key; });
        if (f == kForms.end()) return no("The key in line " + std::to_string(i + 1) + " is not known.");
        const size_t at = static_cast<size_t>(f - kForms.begin());
        if (at < place) return no("\"" + std::string(key) + "\" stands in the wrong place.");
        place = at;
        if (!fits(f->form, value)) return no("The value of \"" + std::string(key) + "\" does not have its form.");
        if (at == 0) kind = value[0];
        if (std::string_view(f->kinds).find(kind) == std::string_view::npos) return no("\"" + std::string(key) + "\" is none of this kind.");
        if (++seen[at] > (kind == 'f' && key == "level" ? 1 : f->most)) return no("\"" + std::string(key) + "\" stands there too often.");
    }
    if (!kind) return no("\"kind\" is missing.");
    for (size_t k = 0; k < kForms.size(); ++k) {
        const ReportForm& f = kForms[k];
        if (std::string_view(f.kinds).find(kind) != std::string_view::npos && seen[k] < (kind == 'f' && std::string_view(f.key) == "level" ? 1 : f.least)) return no("\"" + std::string(f.key) + "\" is missing.");
    }
    if (i >= lines.size()) return no("There is no empty line behind the head.");
    // the body
    if (text.size() > (kind == 's' ? kSummaryMost : kind == 'f' ? kFaultMost + kLine : kLogWhole)) return no("It is too long.");
    if (kind == 's')
        for (size_t k = i + 1; k < lines.size(); ++k) {
            const std::string_view l = lines[k].substr(0, 300);                                    // only sentences are longer, and of those the beginning tells
            if (!l.empty() && std::none_of(kLines.begin(), kLines.end(), [&](const ReportForm& f) { return fits(f.form, l); })) return no("Line " + std::to_string(k + 1) + " is none of a summary.");
        }
    if (kind == 'f') {
        const size_t said = static_cast<size_t>(std::count_if(lines.begin() + static_cast<std::ptrdiff_t>(i), lines.end(), [](std::string_view l) { return l.rfind("Error: ", 0) == 0; }));
        if (!said) return no("There is no error in it.");
    }
    return true;
}

}  // namespace bfuzed
