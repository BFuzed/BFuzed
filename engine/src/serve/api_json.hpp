#pragma once
// Small JSON helpers for the API layer (on top of the Json DOM of chat_format.hpp).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "chat_format.hpp"
#include "serve/api.hpp"
#include "serve/utf8.hpp"

namespace bfuzed {
inline std::string sanitize_utf8_str(const std::string& s) { return sanitize_utf8(s); }

// A Num value as double; false for anything else (including null).
inline bool json_number(const Json* j, double& v) {
    if (!j || j->type != Json::Num) return false;
    char* end = nullptr;
    v = std::strtod(j->s.c_str(), &end);
    return end != j->s.c_str();
}
inline bool json_bool(const Json* j, bool& v) {
    if (!j || j->type != Json::Bool) return false;
    v = j->b;
    return true;
}
inline bool json_present(const Json* j) { return j && j->type != Json::Null; }

inline std::string fmt_float(float f) {
    if (!std::isfinite(f)) return "-9999.0";
    char b[40];
    std::snprintf(b, sizeof(b), "%.9g", static_cast<double>(f));
    return b;
}

inline std::string error_json(const ApiError& e) {
    std::string s = "{\"error\":{\"message\":" + json_quote(e.message) + ",\"type\":" + json_quote(e.type) + ",\"param\":";
    s += e.param.empty() ? "null" : json_quote(e.param);
    s += ",\"code\":";
    s += e.code.empty() ? "null" : json_quote(e.code);
    if (!e.state.empty()) s += ",\"state\":" + json_quote(e.state);
    s += "}}";
    return s;
}

// The same as the Messages API has it: its kinds follow from the status, and there is nothing but a message besides.
inline std::string messages_error_json(int status, const std::string& message) {
    const char* const type = status == 401 ? "authentication_error" : status == 403 ? "permission_error" : status == 404 ? "not_found_error" : status == 413 ? "request_too_large" : status == 429 ? "rate_limit_error"
                           : status == 503 ? "overloaded_error" : status >= 500 ? "api_error" : "invalid_request_error";
    return std::string("{\"type\":\"error\",\"error\":{\"type\":\"") + type + "\",\"message\":" + json_quote(message) + "}}";
}

}  // namespace bfuzed
