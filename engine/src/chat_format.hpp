#pragma once
// Qwen4 chat protocol encoder (port of the reference semantics in encoding_qwen4.py, text + tools only)
// plus a minimal JSON DOM used by the server for messages / tools.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace bfuzed {
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    std::string s;                                   // Str: decoded UTF-8 text; Num: raw token text
    std::vector<Json> a;                             // Arr
    std::vector<std::pair<std::string, Json>> o;     // Obj (insertion order kept, like Python dicts)

    const Json* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool is_str() const { return type == Str; }
};

// Parses a whole JSON document (RFC 8259, \uXXXX incl. surrogate pairs -> UTF-8).
bool json_parse(const std::string& text, Json& out, std::string& err);
// json_parse takes any run of digits, signs, points and e's for a number. True when every number in `v` is one by JSON's rules: what goes out must be JSON.
bool json_numbers_ok(const Json& v);
// Equivalent of Python json.dumps(v, ensure_ascii=False) (separators ", " and ": ").
std::string json_dumps(const Json& v);
// JSON string literal with quotes, ensure_ascii=False style escaping.
std::string json_quote(const std::string& s);

struct ChatToolCall {
    std::string id;
    std::string name;
    Json arguments;    // object / JSON-string-parsed object / null
    bool has_arguments_string = false;
    std::string arguments_string;
};

// An image or a video a message names (an internal content part: every API maps its own image / video part onto it).
struct MediaRef {
    enum Kind { Image, Video } kind = Image;
    std::string source;       // a data: URL, an http(s) URL, a file: URL or a local path
    double fps = 0;           // video: frames sampled per second of the source (0: the model's default)
    int max_frames = 0;       // video: most frames sampled (0: the model's default)
    size_t after = 0;         // the number of the message's text parts that come before it
};

// What the encoder made of a picture or video, for the prompt: its groups (an image is one, a video has one per two frames).
struct MediaGroup {
    int rows = 0;             // merged tokens, nx * ny
    int nx = 0, ny = 0;
    double time = 0;          // video: the group's time in seconds
    uint64_t hash = 0;        // identifies what the encoder read
};
struct MediaLayout {
    bool video = false;
    std::vector<MediaGroup> groups;
};
// Where a group's pad run sits in the prompt ids.
struct MediaRun {
    int start = 0;
    MediaGroup group;
};

struct ChatMsg {
    std::string role;                       // system|user|assistant|tool
    bool developer = false;                 // a system message the client sent in the role "developer"
    std::string name;                       // the client's name of the message (a tool result: of its tool)
    std::vector<std::string> content_parts; // each text part is tokenized as its own data segment
    std::vector<MediaRef> media;            // pictures and videos, each placed by MediaRef::after among the text parts
    bool has_content = false;
    bool has_reasoning = false;
    std::string reasoning;
    std::vector<ChatToolCall> tool_calls;
    bool has_tool_call_id = false;
    std::string tool_call_id;
};

struct ChatOptions {
    int enable_thinking = -1;          // -1 = None, 0 = False, 1 = True
    std::string reasoning_effort;      // "" = None, else the client's word (this model: xhigh|high|low|off)
    bool preserve_thinking = true;
    std::string current_date;          // the date a model's prompt names, YYYY-MM-DD ("": today)
    const Json* answer_schema = nullptr;   // the JSON schema the answer must follow (models whose prompt states it)
};

// Reference THINKING_MAPPING. Returns false (+err) on unsupported value / conflicting settings.
bool normalize_thinking(const ChatOptions& o, std::string& effective, std::string& err);

// Builds the prompt token ids for `msgs` (+ optional OpenAI-style `tools` JSON array), with the
// generation prompt appended ("<|im_start|>assistant\n<think>" [+ "</think>" if effort == off]).
// `layout`: one entry per MediaRef in prompt order (chat_prompt_media): the picture's pad run is written in place of it, a video's groups
// each behind their "<t seconds>" text. `runs` (optional) receives the start of every group's run. A prompt with media and no layout fails.
bool build_chat_prompt_ids(const BpeTokenizer& tok, const std::vector<ChatMsg>& msgs, const Json* tools,
                           const ChatOptions& opts, std::vector<int32_t>& ids, std::string& err,
                           const std::vector<MediaLayout>* layout = nullptr, std::vector<MediaRun>* runs = nullptr);
// The pictures and videos of the prompt in the order the prompt holds them (the order `layout` follows).
bool chat_prompt_media(const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& opts, std::vector<MediaRef>& order,
                       std::string& err);
// One image or video content part of any API shape (OpenAI image_url / video_url, llama.cpp input_image / input_video, the Responses
// API's input_image / input_video, Anthropic's image / video with a base64 or url source). false with `err` for a part that names no source.
bool media_ref_from_part(const Json& part, MediaRef& out, std::string& err);

// Convert one OpenAI-style message object into ChatMsg.
bool chat_msg_from_json(const Json& m, ChatMsg& out, std::string& err);

// Extracts messages / tools / thinking controls from an OpenAI-style request object.
// Controls are read from top-level keys (enable_thinking, reasoning_effort, preserve_thinking or its alias
// preserve_reasoning, reasoning.effort) and from chat_template_kwargs (which wins, like vLLM/SGLang).
bool chat_request_from_json(const Json& req, std::vector<ChatMsg>& msgs, const Json*& tools, ChatOptions& opts,
                            std::string& err);

struct ParsedToolCall { std::string name; std::string arguments_json; };
struct ParsedAssistant {
    bool has_reasoning = false;
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    bool incomplete_tool_call = false;
};
// Parses the text of a generated assistant body (<|im_end|> excluded). `think_prefilled`: the prompt already
// ended with "<think>" (so the body starts inside the think block).
ParsedAssistant parse_assistant_text(const std::string& body, bool think_prefilled);

}  // namespace bfuzed
