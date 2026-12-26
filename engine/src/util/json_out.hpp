#pragma once
// JSON text, put together piece by piece. Whoever makes an answer writes down names and values; quotes, commas, escapes and numbers without needless digits come from here.
//   JsonObject o;
//   o("state", "ready")("since", since)("left", std::optional<double>())("model", model.empty() ? Raw{"null"} : Raw{model});
#include <cmath>
#include <concepts>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chat_format.hpp"
#include "serve/utf8.hpp"

namespace bfuzed {
struct Raw { std::string text; };                             // JSON already

inline std::string json_text(double v, int digits = 3) {      // at most so many digits behind the point; what is no number is null
    if (!std::isfinite(v)) return "null";
    char b[400];
    std::string s(b, static_cast<size_t>(std::snprintf(b, sizeof(b), "%.*f", digits, v)));
    if (s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    return s == "-0" ? "0" : s;
}
inline std::string json_text(bool v) { return v ? "true" : "false"; }
template <std::integral T> std::string json_text(T v) { return std::to_string(v); }
inline std::string json_text(const std::string& v) { return json_quote(sanitize_utf8(v)); }
inline std::string json_text(std::string_view v) { return json_text(std::string(v)); }
inline std::string json_text(const char* v) { return v ? json_text(std::string(v)) : "null"; }
inline std::string json_text(std::nullptr_t) { return "null"; }
inline std::string json_text(const Raw& v) { return v.text; }
inline std::string json_text(const Json& v) { return json_dumps(v); }
template <class T> std::string json_text(const std::optional<T>& v) { return v ? json_text(*v) : "null"; }
template <class T> std::string json_text(const std::vector<T>& v);

class JsonArray {
public:
    template <class T> JsonArray& operator()(const T& v) {
        text_ += text_.size() > 1 ? "," : "";
        text_ += json_text(v);
        return *this;
    }
    bool empty() const { return text_.size() == 1; }
    std::string str() const { return text_ + "]"; }

private:
    std::string text_ = "[";
};

class JsonObject {
public:
    template <class T> JsonObject& operator()(std::string_view key, const T& v) { return put(key, json_text(v)); }
    JsonObject& operator()(std::string_view key, double v, int digits) { return put(key, json_text(v, digits)); }
    JsonObject& members(const JsonObject& of) {               // those of another one
        if (!of.empty()) text_ += (empty() ? "" : ",") + of.text_.substr(1);
        return *this;
    }
    bool empty() const { return text_.size() == 1; }
    std::string str() const { return text_ + "}"; }

private:
    JsonObject& put(std::string_view key, const std::string& json) {
        text_ += (empty() ? "" : ",") + json_quote(std::string(key)) + ":";
        text_ += json;
        return *this;
    }
    std::string text_ = "{";
};
inline std::string json_text(const JsonObject& v) { return v.str(); }
inline std::string json_text(const JsonArray& v) { return v.str(); }
template <class T> std::string json_text(const std::vector<T>& v) {
    JsonArray a;
    for (const T& x : v) a(x);
    return a.str();
}

// A text, or null when there is none.
inline Raw text_or_null(const std::string& s) { return {s.empty() ? "null" : json_text(s)}; }

}  // namespace bfuzed
