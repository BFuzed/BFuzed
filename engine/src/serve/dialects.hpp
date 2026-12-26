#pragma once
// The OpenAI Responses API and the Anthropic Messages API on top of the chat-completions request / reply the rest of the server works with:
//   * requests: `responses_to_chat`, `messages_to_chat` turn them into a chat request (a Json object);
//   * replies: a DialectWriter shapes the engine's events into that API's stream frames and final object;
//   * the log-probability objects shared with the chat path.
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "serve/api.hpp"
#include "serve/events.hpp"

namespace bfuzed {
// ------------------------------------------------------------------------------------------------------------------------- requests

// An image or video block of any API shape (Messages `image` / `video` with a source, OpenAI `image_url`, Responses `input_image` ...) as the chat part
// `{"type":"image_url", ...}` / `{"type":"video_url", ...}`. False with `err` for another kind of block or one without a usable source.
bool media_block_to_chat_part(const Json& block, Json& part, std::string& err);

// What the Responses writer needs of the request to echo it in its response object, and how the chat names of tools map back.
struct ResponsesMeta {
    struct ToolName {
        std::string ns;          // the namespace the tool was declared in (empty: none)
        std::string name;        // its own name
        bool custom = false;     // a custom (free-text input) tool
    };
    std::map<std::string, ToolName> names;   // chat tool name -> original
    bool encrypted_reasoning = false;        // include: reasoning.encrypted_content
    Json instructions, tools, tool_choice, text, reasoning, metadata, temperature, top_p, top_logprobs, max_output_tokens, parallel_tool_calls;
};

// Responses request -> chat request. False with `err` (HTTP 400) for anything this server cannot or will not translate.
bool responses_to_chat(const Json& req, Json& chat, ResponsesMeta& meta, ApiError& err, const ChatDialect& lang = qwen4_dialect());
// Messages request -> chat request. `need_max_tokens` false for count_tokens.
bool messages_to_chat(const Json& req, Json& chat, bool need_max_tokens, ApiError& err, const ChatDialect& lang = qwen4_dialect());

// ------------------------------------------------------------------------------------------------------------------------- log probabilities

// Rendered entries (JSON object text) in arrival order, by where the token's text went.
struct LogprobBuf {
    std::vector<std::string> content;
    std::vector<std::string> reasoning;
    std::map<int, std::vector<std::string>> tools;      // tool call index -> entries
    void add(LogprobEntry::Channel channel, int call, std::string entry);
    bool empty() const;
};
std::string json_list(const std::vector<std::string>& items);                  // "[a,b,c]"
// {"content":[...] [,"reasoning_content":[...]] [,"tool_calls":[{"index":i,"content":[...]}...]] [,"refusal":null]}
std::string logprobs_object(const LogprobBuf& buf, bool refusal);

// ------------------------------------------------------------------------------------------------------------------------- reply writers

// A fresh unique id for a prefix such as "msg_" (the text after the prefix is up to the maker).
using IdMaker = std::function<std::string(const char* prefix)>;

class DialectWriter {
public:
    virtual ~DialectWriter() = default;
    virtual std::string stream_head() = 0;                                   // the frames that open a stream
    virtual std::string text(bool reasoning, const std::string& t) = 0;      // thinking / answer text
    virtual std::string new_text() = 0;                                      // the next text is another message's: it does not go on with the open one
    virtual std::string tool_start(int index, const std::string& name, const std::string& id) = 0;
    virtual std::string tool_args(int index, const std::string& piece) = 0;  // a piece of the call's arguments JSON
    virtual void logprob(LogprobEntry::Channel channel, int call, const std::string& entry) = 0;
    virtual void set_logprobs(bool on) = 0;
    // `call_ids`: one id per completed call (the ids of the calls that were started come first).
    virtual std::string end(const EndInfo& u, const std::vector<std::string>& call_ids) = 0;
    virtual std::string body() = 0;                                          // the final object of a non-streamed reply
    virtual std::string stream_error(const std::string& message, const std::string& code = {}) = 0;          // `code`: a word for programs, where the API has a place for it
    virtual std::string keep_alive() = 0;
};

// `created_at` < 0: the clock at creation.
std::unique_ptr<DialectWriter> make_responses_writer(const std::string& id, const std::string& model, int prompt_tokens, const ResponsesMeta& meta, IdMaker ids,
                                                     long long created_at = -1);
std::unique_ptr<DialectWriter> make_messages_writer(const std::string& id, const std::string& model, int prompt_tokens, IdMaker ids);

}  // namespace bfuzed
