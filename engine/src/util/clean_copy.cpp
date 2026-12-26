#include "util/clean_copy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "util/clean_text.hpp"
#include "util/console.hpp"
#ifdef _WIN32
#include "platform/os.hpp"
extern "C" IMAGE_DOS_HEADER __ImageBase;                      // where the linker has put this program (or the test it is part of)
#else
#include <link.h>
#endif

namespace bfuzed::console {
namespace clean {
namespace {
// ---------------------------------------------------------------------------------------------------------------------
// The constants of this program
// ---------------------------------------------------------------------------------------------------------------------
struct Constants {
    struct { uintptr_t from, to; } part[16];
    int parts = 0;
    void add(uintptr_t from, size_t bytes) {
        if (parts < static_cast<int>(std::size(part)) && bytes) part[parts++] = {from, from + bytes};
    }
};

const Constants& constants() {
    static const Constants all = [] {
        Constants c;
#ifdef _WIN32
        const char* const base = reinterpret_cast<const char*>(&__ImageBase);
        const auto* const head = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + __ImageBase.e_lfanew);
        const IMAGE_SECTION_HEADER* s = IMAGE_FIRST_SECTION(head);
        for (WORD i = 0; i < head->FileHeader.NumberOfSections; ++i, ++s)
            if (std::memcmp(s->Name, ".rdata", 6) == 0 && !(s->Characteristics & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE))) c.add(reinterpret_cast<uintptr_t>(base + s->VirtualAddress), s->Misc.VirtualSize);
#else
        dl_iterate_phdr([](dl_phdr_info* program, size_t, void* to) {
            for (int i = 0; i < program->dlpi_phnum; ++i)
                if (const ElfW(Phdr)& p = program->dlpi_phdr[i]; p.p_type == PT_LOAD && !(p.p_flags & PF_W)) static_cast<Constants*>(to)->add(program->dlpi_addr + p.p_vaddr, p.p_memsz);
            return 1;                                         // the first one is the program itself, those behind it are its libraries
        }, &c);
#endif
        return c;
    }();
    return all;
}

// ---------------------------------------------------------------------------------------------------------------------
// Texts that were marked for the line that this thread is about to say
// ---------------------------------------------------------------------------------------------------------------------
struct Mark {
    const char* at;
    size_t length;
    uint64_t sum;                                             // a mark that was left over must not let another text pass that has come to lie in the same place
    enum As { Ours, Reason, Instead } as;
    std::string_view instead;                                 // what stands in its place
};
constexpr int kMostMarks = 24;                                // of one line; more than that: the first ones are forgotten
thread_local Mark t_marks[kMostMarks];
thread_local int t_marked = 0;

uint64_t sum_of(const char* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15u ^ n, w = 0;
    const auto mix = [&h](uint64_t word) { h = (h ^ word) * 0xFF51AFD7ED558CCDu, h ^= h >> 32; };
    for (; n >= 8; p += 8, n -= 8) std::memcpy(&w, p, 8), mix(w);
    w = 0;
    if (n) std::memcpy(&w, p, n);
    mix(w);
    return h;
}

void mark(const char* text, size_t length, Mark::As as, std::string_view instead = {}) { t_marks[t_marked++ % kMostMarks] = {text, length, sum_of(text, length), as, instead}; }

// The mark of the text at `p`, of which `shown` letters stand in the line; `cut`: a precision has ended it there, it may go on.
const Mark* marked(const char* p, size_t shown, bool cut) {
    for (int i = std::min(t_marked, kMostMarks) - 1; i >= 0; --i) {
        const Mark& m = t_marks[i];
        if (m.at != p || shown > m.length) continue;
        const size_t length = cut ? strnlen(p, m.length) : shown;
        if (length == m.length && sum_of(p, length) == m.sum) return &m;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// A walk through a format, place by place
// ---------------------------------------------------------------------------------------------------------------------
struct Args {                                                 // (a va_list itself cannot be handed on in the same way on every system)
    va_list list;
    explicit Args(va_list from) { va_copy(list, from); }
    ~Args() { va_end(list); }
    Args(const Args&) = delete;
    Args& operator=(const Args&) = delete;
};

struct Place {                                                // "%-8.3f" and what was given for it
    enum class Kind { Signed, Unsigned, Real, LongReal, Letter, Pointer, Text, Unknown } kind = Kind::Unknown;
    char flags[6] = {};
    int width = 0, precision = -1;                            // -1: none
    char letter = 0;
    long long whole = 0;
    double real = 0;
    long double long_real = 0;
    const void* at = nullptr;
};

int digits(const char*& f) {
    int n = 0;
    for (; *f >= '0' && *f <= '9'; ++f) n = std::min(n * 10 + (*f - '0'), 100000);
    return n;
}

// Reads the place behind a '%' and takes its argument. A place that this does not know has the kind Unknown: what was given behind it cannot be read any more.
Place next_place(const char*& f, Args& args) {
    Place p;
    size_t flags = 0;
    const auto flag = [&](char c) { if (flags + 1 < sizeof(p.flags) && !std::strchr(p.flags, c)) p.flags[flags++] = c; };
    for (; *f && std::strchr("-+ #0", *f); ++f) flag(*f);
    if (*f == '*') {
        ++f, p.width = va_arg(args.list, int);
        if (p.width < 0) p.width = p.width == INT32_MIN ? 0 : -p.width, flag('-');
    } else {
        p.width = digits(f);
    }
    if (*f == '.') {
        if (*++f == '*') ++f, p.precision = std::max(va_arg(args.list, int), -1);
        else p.precision = digits(f);
    }
    enum { kInt, kChar, kShort, kLong, kLongLong, kSize, kDiff, kMax, kLongReal } size = kInt;
    switch (*f) {
        case 'h': size = *++f == 'h' ? (++f, kChar) : kShort; break;
        case 'l': size = *++f == 'l' ? (++f, kLongLong) : kLong; break;
        case 'z': ++f, size = kSize; break;
        case 't': ++f, size = kDiff; break;
        case 'j': ++f, size = kMax; break;
        case 'L': ++f, size = kLongReal; break;
        case 'I':
            if (std::strncmp(f, "I64", 3) != 0) return p;
            f += 3, size = kLongLong;
            break;
        default: break;
    }
    p.letter = *f;
    if (*f) ++f;
    switch (p.letter) {
        case 'd': case 'i':
            p.kind = Place::Kind::Signed;
            p.whole = size == kLong ? va_arg(args.list, long) : size == kLongLong ? va_arg(args.list, long long) : size == kSize || size == kDiff ? va_arg(args.list, ptrdiff_t) : size == kMax ? va_arg(args.list, intmax_t) : va_arg(args.list, int);
            if (size == kShort) p.whole = static_cast<short>(p.whole);
            if (size == kChar) p.whole = static_cast<signed char>(p.whole);
            break;
        case 'u': case 'o': case 'x': case 'X':
            p.kind = Place::Kind::Unsigned;
            p.whole = static_cast<long long>(size == kLong ? va_arg(args.list, unsigned long) : size == kLongLong ? va_arg(args.list, unsigned long long) : size == kSize || size == kDiff ? va_arg(args.list, size_t) :
                                             size == kMax ? va_arg(args.list, uintmax_t) : va_arg(args.list, unsigned));
            if (size == kShort) p.whole = static_cast<unsigned short>(p.whole);
            if (size == kChar) p.whole = static_cast<unsigned char>(p.whole);
            break;
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A':
            p.kind = size == kLongReal ? Place::Kind::LongReal : Place::Kind::Real;
            if (size == kLongReal) p.long_real = va_arg(args.list, long double);
            else p.real = va_arg(args.list, double);
            break;
        case 'c':
            if (size != kInt) return p;                       // a wide one
            p.kind = Place::Kind::Letter, p.whole = va_arg(args.list, int);
            break;
        case 'p':
            p.kind = Place::Kind::Pointer, p.at = va_arg(args.list, const void*);
            break;
        case 's':
            if (size != kInt && size != kShort) return p;     // wide ones
            p.kind = Place::Kind::Text, p.at = va_arg(args.list, const char*);
            break;
        default: break;
    }
    return p;
}

// What of a text stands in the line, and as what it passes.
struct Given {
    std::string_view text;                                    // as far as it is shown
    enum { Passes, Cleaned, Instead, Hidden } as = Hidden;
    std::string_view instead = {};
};
Given look_at(const Place& p) {
    const char* const s = static_cast<const char*>(p.at);
    if (!s) return {"(null)", Given::Passes};
    const bool cut = p.precision >= 0;
    const size_t n = cut ? strnlen(s, static_cast<size_t>(p.precision)) : std::strlen(s);
    if (n == 0) return {{s, n}, Given::Passes};
    if (const Mark* const m = t_marked ? marked(s, n, cut) : nullptr) return {{s, n}, m->as == Mark::Ours ? Given::Passes : m->as == Mark::Reason ? Given::Cleaned : Given::Instead, m->instead};
    return {{s, n}, is_literal(s) ? Given::Passes : Given::Hidden};
}

void put_number(std::string& to, const Place& p) {
    char spec[48], made_of[480];
    int n = std::snprintf(spec, sizeof(spec), "%%%s", p.flags);
    if (p.width > 0) n += std::snprintf(spec + n, sizeof(spec) - static_cast<size_t>(n), "%d", std::min(p.width, 400));
    if (p.precision >= 0) n += std::snprintf(spec + n, sizeof(spec) - static_cast<size_t>(n), ".%d", std::min(p.precision, 100));
    const char* const size = p.kind == Place::Kind::Signed || p.kind == Place::Kind::Unsigned ? "ll" : p.kind == Place::Kind::LongReal ? "L" : "";
    std::snprintf(spec + n, sizeof(spec) - static_cast<size_t>(n), "%s%c", size, p.letter);
    int made = 0;
    switch (p.kind) {
        case Place::Kind::Signed: case Place::Kind::Unsigned: made = std::snprintf(made_of, sizeof(made_of), spec, p.whole); break;
        case Place::Kind::Real: made = std::snprintf(made_of, sizeof(made_of), spec, p.real); break;
        case Place::Kind::LongReal: made = std::snprintf(made_of, sizeof(made_of), spec, p.long_real); break;
        case Place::Kind::Letter: made = std::snprintf(made_of, sizeof(made_of), spec, static_cast<int>(p.whole)); break;
        case Place::Kind::Pointer: made = std::snprintf(made_of, sizeof(made_of), spec, p.at); break;
        default: break;
    }
    to.append(made_of, static_cast<size_t>(std::clamp(made, 0, static_cast<int>(sizeof(made_of)) - 1)));
}

void put_text(std::string& to, const Place& p, std::string_view text) {
    const size_t blanks = static_cast<size_t>(std::min(p.width, 400)) > text.size() ? static_cast<size_t>(std::min(p.width, 400)) - text.size() : 0;
    const bool left = std::strchr(p.flags, '-') != nullptr;
    if (!left) to.append(blanks, ' ');
    to += text;
    if (left) to.append(blanks, ' ');
}

// Something else for every line of a text that has something in it.
template <class F>
void put_lines(std::string& to, std::string_view text, const F& instead_of) {
    for (size_t at = 0;;) {
        const size_t end = std::min(text.find('\n', at), text.size());
        if (end > at) to += instead_of(text.substr(at, end - at));
        if (end == text.size()) return;
        to += '\n', at = end + 1;
    }
}

bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool is_address(std::string_view t) {
    if (t.find("://") != std::string_view::npos || t.substr(0, 9) == "localhost") return true;
    if (t.empty() || t.size() > 260 || !std::all_of(t.begin(), t.end(), [](char c) { return is_letter(c) || is_digit(c) || std::strchr(".:-_[]%*", c); })) return false;
    const auto count = [&t](char c) { return std::count(t.begin(), t.end(), c); };
    if (count(':') >= 2 && t.find_first_not_of("0123456789abcdefABCDEF:.%[]") == std::string_view::npos) return true;                         // ::1, [fe80::1]:8080
    std::string_view host = t;
    if (const size_t colon = t.rfind(':'); colon != std::string_view::npos && colon > 1) {                                                    // with a port ("C:" is a drive)
        if (colon + 1 < t.size() && t.find_first_not_of("0123456789", colon + 1) == std::string_view::npos) return true;
        host = t.substr(0, colon);
    }
    if (count('.') == 3 && host.find_first_not_of("0123456789.") == std::string_view::npos) return true;                                      // 192.168.1.20
    const size_t dot = host.rfind('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    std::string end(host.substr(dot + 1));
    for (char& c : end) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    for (const char* const known : {"com", "org", "net", "io", "ai", "dev", "app", "local", "lan", "home", "internal", "localdomain", "edu", "gov", "info", "cloud"})
        if (end == known) return true;
    return end.size() == 2 && !(is_digit(end[0]) || is_digit(end[1])) && count('.') >= 2;                                                     // www.example.de
}

}  // namespace

bool is_literal(const void* text) {
    const Constants& c = constants();
    const uintptr_t p = reinterpret_cast<uintptr_t>(text);
    for (int i = 0; i < c.parts; ++i)
        if (p >= c.part[i].from && p < c.part[i].to) return true;
    return false;
}

const char* word_for(std::string_view t) {
    return t.empty() ? "" : is_address(t) ? "<address>" : kind_of_text(t);
}

void forget_marks() { t_marked = 0; }

bool copy(std::string_view line, const char* format, va_list given, std::string& to) {
    if (!is_literal(format)) {                                // no sentence of ours with places in it: a finished text
        if (marked(format, std::strlen(format), false)) return false;
        put_lines(to, line, [](std::string_view) { return kForeign; });
        return true;
    }
    {                                                         // nearly always everything passes, and nothing has to be written twice
        Args args(given);
        bool same = true;
        for (const char* f = format; same && (f = std::strchr(f, '%'));) {
            if (*++f == '%') { ++f; continue; }
            const Place p = next_place(f, args);
            same = p.kind != Place::Kind::Unknown && (p.kind != Place::Kind::Text || look_at(p).as == Given::Passes);
        }
        if (same) return false;
    }
    Args args(given);
    for (const char* f = format;;) {
        const char* const place = std::strchr(f, '%');
        to.append(f, place ? static_cast<size_t>(place - f) : std::strlen(f));
        if (!place) return true;
        f = place + 1;
        if (*f == '%') { to += '%', ++f; continue; }
        const Place p = next_place(f, args);
        if (p.kind == Place::Kind::Text) {
            const Given g = look_at(p);
            if (g.as == Given::Passes) put_text(to, p, g.text);
            else if (g.as == Given::Instead) to += g.instead;
            else if (g.as == Given::Cleaned) to += clean_reason(g.text);                                // (whole: a name in it may have a line's end)
            else if (g.as == Given::Hidden) put_lines(to, g.text, [word = std::string_view(word_for(g.text))](std::string_view) { return word; });
        } else if (p.kind == Place::Kind::Unknown) {          // what stands behind it is not known: all of the rest of the line
            to += "<text>";
            const size_t lines = static_cast<size_t>(std::count(line.begin(), line.end(), '\n')), have = static_cast<size_t>(std::count(to.begin(), to.end(), '\n'));
            to.append(lines > have ? lines - have : 0, '\n');
            return true;
        } else {
            put_number(to, p);
        }
    }
}

}  // namespace clean

const char* ours(const char* text) {
    if (text && !clean::is_literal(text)) clean::mark(text, std::strlen(text), clean::Mark::Ours);
    return text;
}
const char* ours(const std::string& text) { return clean::mark(text.c_str(), text.size(), clean::Mark::Ours), text.c_str(); }
const char* ours(std::string_view text) { return clean::mark(text.data(), text.size(), clean::Mark::Ours), text.data(); }
const char* reason(const char* text) {
    if (text && !clean::is_literal(text)) clean::mark(text, std::strlen(text), clean::Mark::Reason);
    return text;
}
const char* reason(const std::string& text) { return clean::mark(text.c_str(), text.size(), clean::Mark::Reason), text.c_str(); }
const char* left_out(const char* text) {
    if (text) clean::mark(text, std::strlen(text), clean::Mark::Instead);
    return text;
}
const char* left_out(const std::string& text) { return clean::mark(text.c_str(), text.size(), clean::Mark::Instead), text.c_str(); }
const char* instead(const std::string& text, const std::string& clean) { return clean::mark(text.c_str(), text.size(), clean::Mark::Instead, clean), text.c_str(); }

}  // namespace bfuzed::console
