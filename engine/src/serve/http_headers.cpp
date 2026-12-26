#include "serve/http_headers.hpp"

#include <cctype>

namespace bfuzed {
namespace {
std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

bool bad_name(const std::string& n) {
    if (n.empty()) return true;
    for (unsigned char c : n)
        if (c <= 0x20 || c == 0x7f || c == ':') return true;
    return false;
}

// Names of programs come from here into the log and onto the terminal: a line of their own, or a sign that moves the cursor, is not among what they may send.
bool bad_value(const std::string& v) {
    for (unsigned char c : v)
        if ((c < 0x20 && c != '\t') || c == 0x7f) return true;
    return false;
}

}  // namespace

int parse_header_block(const std::string& block, std::map<std::string, std::string>& out, std::string& why) {
    out.clear();
    size_t at = 0;
    while (at < block.size()) {
        size_t end = block.find("\r\n", at);
        const std::string line = block.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? block.size() : end + 2;
        if (line.empty()) continue;
        if (line[0] == ' ' || line[0] == '\t') { why = "a header line starts with white space (obsolete line folding)"; return 400; }
        const size_t colon = line.find(':');
        if (colon == std::string::npos) { why = "a header line without a colon"; return 400; }
        const std::string raw_name = line.substr(0, colon);
        if (bad_name(raw_name)) { why = "a malformed header name"; return 400; }
        const std::string name = lower(raw_name);
        const std::string value = trim(line.substr(colon + 1));
        if (bad_value(value)) { why = "a header with a control character"; return 400; }
        auto it = out.find(name);
        if (it == out.end()) { out.emplace(name, value); continue; }
        if (name == "host" || name == "origin") { why = "the " + name + " header is repeated"; return 400; }
        if (name == "content-length") {
            if (it->second != value) { why = "the content-length header is repeated with different values"; return 400; }
            continue;
        }
        it->second += ", " + value;
    }
    return 0;
}

std::string percent_decode_path(const std::string& s) {
    auto hex = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        int hi = -1, lo = -1;
        if (s[i] == '%' && i + 2 < s.size()) {
            hi = hex(s[i + 1]);
            lo = hex(s[i + 2]);
        }
        if (hi >= 0 && lo >= 0) {
            out += static_cast<char>(hi * 16 + lo);
            i += 2;
        } else {
            out += s[i];
        }
    }
    return out;
}

}  // namespace bfuzed
