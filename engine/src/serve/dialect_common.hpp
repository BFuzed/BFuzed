#pragma once
// Helpers shared by the two request translations (not part of the public interface of dialects.hpp).
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "serve/api.hpp"

namespace bfuzed {
namespace dialect {
// ---- building JSON values
inline Json j_null() { return Json(); }
inline Json j_bool(bool v) { Json j; j.type = Json::Bool; j.b = v; return j; }
inline Json j_str(std::string s) { Json j; j.type = Json::Str; j.s = std::move(s); return j; }
inline Json j_int(long long v) { Json j; j.type = Json::Num; j.s = std::to_string(v); return j; }
inline Json j_arr() { Json j; j.type = Json::Arr; return j; }
inline Json j_obj() { Json j; j.type = Json::Obj; return j; }

// Sets a key of an object: an existing key keeps its place and gets the new value, a new key goes last.
void put(Json& obj, const std::string& key, Json value);

// ---- reading JSON values
// The value of `key` when it is there and not null, else null.
inline const Json* present(const Json& obj, const std::string& key) {
    const Json* j = obj.get(key);
    return (j && j->type != Json::Null) ? j : nullptr;
}
inline bool is_obj(const Json* j) { return j && j->type == Json::Obj; }
inline bool is_arr(const Json* j) { return j && j->type == Json::Arr; }
inline bool is_str(const Json* j) { return j && j->type == Json::Str; }
// The string value of `key` of an object, or "" when it is not a string.
inline std::string str_of(const Json* obj, const std::string& key) {
    const Json* j = obj ? obj->get(key) : nullptr;
    return (j && j->type == Json::Str) ? j->s : std::string();
}
// A number whose value is a whole number >= min.
bool whole_number_min(const Json* j, double min, double* value = nullptr);

// ---- errors
// Fills `err` (HTTP 400, invalid_request_error) and returns false.
bool fail(ApiError& err, std::string message, std::string param = {}, std::string code = {});
inline std::string at(const std::string& base, size_t i) { return base + "[" + std::to_string(i) + "]"; }

// ---- chat content
Json text_part(const std::string& text);
// One text part -> its string; anything else stays an array of parts.
Json collapse(std::vector<Json> parts);
// Kinds of media blocks (see media_block_to_chat_part).
bool is_image_kind(const std::string& type);
bool is_video_kind(const std::string& type);

// Copies the sampling / control keys both APIs pass through unchanged.
void copy_common(const Json& req, Json& chat);

// ---- thinking effort
struct Effort {
    enum Kind { Invalid, Off, Level } kind = Invalid;
    std::string level;       // Level: one of the model's (ChatDialect::effort_level)
};
Effort map_effort(const std::string& name, const ChatDialect& lang);
// Off: enable_thinking = false; a level: reasoning_effort = level.
void apply_effort(Json& chat, const Effort& e);

// ---- messages
// Merges the leading plain-string system messages into one, and turns every later system message into a user message (for a model whose prompt has no place for them).
void normalize_system_turns(std::vector<Json>& messages, const ChatDialect& lang);
// Pins the changing parts of a coding client's billing line at the start of a system prompt so the prompt prefix is the same between requests.
void pin_billing_stamp(std::string& text);

}  // namespace dialect
}  // namespace bfuzed
