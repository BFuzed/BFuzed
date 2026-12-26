#pragma once
// Text rules shared by every document format: white space, cleaning, quoting of client-given names, file names of URLs, strict UTF-8.
// All functions work on UTF-8 held in std::string and never throw.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace bfuzed::doctext {
// True for the code points Python's str.strip() trims: U+0009..U+000D, U+001C..U+001F, U+0020, U+0085, U+00A0, U+1680,
// U+2000..U+200A, U+2028, U+2029, U+202F, U+205F, U+3000.
bool is_space(uint32_t codepoint);

// Copies of `s` without white space at both ends / at the end only.
std::string strip(std::string_view s);
std::string rstrip(std::string_view s);

// Line ends -> LF, NUL removed, every line right-stripped, 3 or more LF -> 2 LF, whole text stripped.
std::string clean(std::string_view s);

// A name as one quoted line: "..." with control-character runs turned into one space and '"' turned into '\''.
std::string quoted(std::string_view name);

// A name inside an error message, quoted the way Python repr() quotes a str (control bytes as \n \r \t \xNN).
std::string repr(std::string_view s);

// The file name a URL or a path ends in ("document" when there is none).
std::string url_name(std::string_view source);

// Strict UTF-8 validity (no overlongs, no surrogates, nothing above U+10FFFF).
bool valid_utf8(std::string_view s);

// Removes one leading UTF-8 byte order mark.
std::string strip_bom(std::string_view s);

// "%XX" -> byte; anything else (a lone '%', '+') stays as written.
std::string percent_decode(std::string_view s);

// Number of code points of valid UTF-8 text (= bytes that are not continuation bytes).
size_t count_codepoints(std::string_view s);

// Trimming of the ASCII white space set of the C locale (space, \t \n \v \f \r).
std::string_view trim_ascii(std::string_view s);

// Appends `cp` to `out` as UTF-8 (the caller guarantees cp <= 0x10FFFF).
void append_utf8(std::string& out, uint32_t cp);

}  // namespace bfuzed::doctext
