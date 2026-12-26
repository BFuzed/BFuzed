#include "util/clean_text.hpp"

#include <algorithm>
#include <cctype>
#include <vector>

namespace bfuzed {
namespace {
using View = std::string_view;
constexpr size_t kNone = View::npos;

bool letter(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; }
bool digit(char c) { return c >= '0' && c <= '9'; }
bool word(char c) { return letter(c) || digit(c) || static_cast<unsigned char>(c) >= 0x80; }

// Four numbers with dots between them; `from` is where it begins, if there is one.
bool four_numbers(View s, size_t* from = nullptr) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (!digit(s[i]) || (i > 0 && (word(s[i - 1]) || s[i - 1] == '.'))) continue;
        size_t at = i, n = 0;
        while (at < s.size() && digit(s[at])) {
            while (at < s.size() && digit(s[at])) ++at;
            ++n;
            if (at + 1 >= s.size() || s[at] != '.' || !digit(s[at + 1])) break;
            ++at;
        }
        if (n == 4) {
            if (from) *from = i;
            return true;
        }
    }
    return false;
}

// The names of a model's tensors as every file of its kind has them: "blk.3.attn_norm.weight", "output.weight", "model.language_model.layers.3.mlp.down_proj.weight".
bool tensor_name(View s) {
    if (s.empty() || s.size() > 100 || !std::all_of(s.begin(), s.end(), [](char c) { return (c >= 'a' && c <= 'z') || digit(c) || c == '_' || c == '.'; })) return false;
    for (const View one : {"token_embd.weight", "output.weight", "output_norm.weight", "per_layer_token_embd.weight", "lm_head.weight"})
        if (s == one) return true;
    for (const View first : {"blk.", "mtp."})
        if (s.substr(0, first.size()) == first && s.size() > first.size() && digit(s[first.size()])) return true;
    const auto ends = [&](View with) { return s.size() > with.size() && s.substr(s.size() - with.size()) == with; };
    for (const View first : {"model.language_model.", "model.visual.", "model.vision_tower.", "model.vision_adapter.", "model.vision_projection."}) {
        if (s.substr(0, first.size()) != first) continue;
        const View rest = s.substr(first.size());
        for (const View part : {"layers.", "blocks."})
            if (rest.substr(0, part.size()) == part && rest.size() > part.size() && digit(rest[part.size()])) return true;
        return ends(".weight") || ends(".bias");
    }
    return false;
}

// Where something begins that looks like a path, an address or another language; kNone: nowhere.
size_t foreign_from(View s) {
    size_t at = kNone;
    const auto found = [&](size_t i) { at = std::min(at, i); };
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i], next = i + 1 < s.size() ? s[i + 1] : '\0', before = i > 0 ? s[i - 1] : ' ';
        if (static_cast<unsigned char>(c) >= 0x80 || c == '\\') found(i);
        if (c == ':' && (next == '/' || next == '\\')) found(i);
        if (c == '/' && !word(before) && before != '>' && next != ' ' && next != '\0') found(i);      // "/home/x", not "tokens/s" and not "a / b"
        if (c == '~' && next == '/') found(i);
        if (c == '@' && before != ' ' && next != ' ' && next != '\0') found(i);
    }
    size_t number = kNone;
    if (four_numbers(s, &number)) found(number);
    while (at != kNone && at > 0 && s[at - 1] != ' ') --at;     // with the word it stands in
    return at;
}

struct Quote {
    size_t from, to;                                          // of the two signs
};

// What stands in quotes. The signs inside of a word ("the card's memory") are none. Where they do not come in clean pairs (a name with signs of its own), everything from the first to the last one is one piece.
std::vector<Quote> quotes(View s) {
    std::vector<Quote> out;
    size_t open = kNone, first = kNone, last = kNone;
    char sign = 0;
    bool pairs = true;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c != '\'' && c != '"') continue;
        const bool left = i > 0 && word(s[i - 1]), right = i + 1 < s.size() && word(s[i + 1]);
        if (left && right) continue;
        if (first == kNone && left) continue;                 // "the cards' memory": nothing was opened
        if (first == kNone) first = i;
        last = i;
        if (open == kNone) {
            if (left) pairs = false;
            open = i, sign = c;
        } else if (c == sign && !right) {
            out.push_back({open, i});
            open = kNone;
        } else {
            pairs = false;
        }
    }
    if (first == kNone) return {};
    if (open != kNone || !pairs) return {{first, last > first ? last : s.size()}};
    return out;
}

// "error 5: Access is denied" -> "error 5": the words may come in the language of the system.
void drop_system_words(std::string& s) {
    constexpr View kNumber = "error ";
    for (size_t at = s.find(kNumber); at != kNone; at = s.find(kNumber, at)) {
        at += kNumber.size();
        if (at < s.size() && s[at] == '-') ++at;
        if (at >= s.size() || !digit(s[at])) continue;
        while (at < s.size() && digit(s[at])) ++at;
        if (s.compare(at, 2, ": ") != 0 && s.compare(at, 2, " (") != 0) continue;
        const size_t end = s.rfind(')');
        s.erase(at, end == kNone || end < at ? kNone : end - at + (s[at] == ' ' ? 1 : 0));
    }
}

}  // namespace

const char* kind_of_text(View s) {
    const auto edge = [](char c) { return c == ' ' || c == '"' || c == '\''; };
    while (!s.empty() && edge(s.back())) s.remove_suffix(1);
    while (!s.empty() && edge(s.front())) s.remove_prefix(1);
    if (s.find("://") != kNone || four_numbers(s)) return "<address>";
    const size_t at = s.find('@');
    if (at != kNone && at > 0 && s.find('.', at) != kNone && s.find(' ') == kNone) return "<address>";
    const size_t slash = s.find_last_of("/\\");
    const View name = slash == kNone ? s : s.substr(slash + 1);
    const size_t dot = name.rfind('.');
    const View end = dot == kNone || dot == 0 ? View() : name.substr(dot + 1);
    const bool ending = !end.empty() && end.size() <= 10 && std::all_of(end.begin(), end.end(), [](char c) { return letter(c) || digit(c); }) && std::any_of(end.begin(), end.end(), letter);
    if (ending) return "<file>";
    return slash != kNone || (s.size() == 2 && letter(s[0]) && s[1] == ':') ? "<folder>" : "<text>";
}

std::string clean_reason(View why) {
    std::string s;
    size_t at = 0;
    for (const Quote& q : quotes(why)) {
        const View inside = why.substr(q.from + 1, q.to - q.from - 1);
        s.append(why.substr(at, q.from + 1 - at));
        s.append(tensor_name(inside) ? inside : inside.empty() ? View() : View(kind_of_text(inside)));
        at = q.to;
    }
    s.append(why.substr(std::min(at, why.size())));
    drop_system_words(s);
    if (const size_t from = foreign_from(s); from != kNone) s.replace(from, kNone, "<text>");
    return s;
}

bool is_internal(View s) {
    for (size_t at = s.find("::"); at != kNone; at = s.find("::", at + 2)) {                      // the name of a class; an address such as ::1 has none in front
        size_t from = at;
        while (from > 0 && (letter(s[from - 1]) || digit(s[from - 1]) || s[from - 1] == '_')) --from;
        if (at - from > 2 && s[from] >= 'A' && s[from] <= 'Z') return true;
    }
    for (const View piece : {"window engine", "cudaMemcpy", "cublas", "device status", "internal error", "engine: "})
        if (s.find(piece) != kNone) return true;
    return clean_unmarked(s) != "<line of another program>" && !s.empty();
}

std::string clean_unmarked(View line) {
    const auto begins = [&](View with) { return line.substr(0, with.size()) == with; };
    bool ours = false;
    for (const View one : {"window op: ", "window: ", "gdn window: ", "launch_gemv_mma: ", "dense4_gemv: ", "ExpertPool::plan_window: ", "[prefill] ", "[hc-comp] ", "FATAL: "}) ours = ours || begins(one);
    if (begins("win_")) {                                     // the name of a kernel, and a colon
        const size_t end = line.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_");
        ours = end != kNone && line.substr(end, 2) == ": ";
    }
    return ours ? clean_reason(line) : "<line of another program>";
}

}  // namespace bfuzed
