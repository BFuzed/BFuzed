#pragma once
// A model's chat language behind one interface: how a conversation becomes prompt ids, how the tokens of a reply become thinking, answer and tool calls, and the tokens and texts
// in between. One object per model, chosen once at the start from the architecture the model file names (ServerOptions::dialect); nothing else in the server asks which model runs.
//   qwen4_dialect()        serve/qwen4_dialect.cpp (the prompt: chat_format.cpp)
//   muse::chat_dialect()   models/muse/dialect.cpp
// The objects have no state and may be used from any thread. The tokenizer is passed in: it must be the model's own.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "grammar/tool_form.hpp"
#include "sampler.hpp"
#include "serve/events.hpp"
#include "serve/tool_stream.hpp"
#include "tokenizer.hpp"

namespace bfuzed {
// ------------------------------------------------------------------------------------------------------------------------- reading a reply

// Where a reader puts what it finds (the ResponseAssembler: it cuts text at whole characters, matches the client's stop strings in the answer and makes the events of every API).
class ReplyOut {
public:
    virtual ~ReplyOut() = default;
    virtual void text(bool reasoning, const std::string& bytes) = 0;                      // text of the thinking or of the answer
    virtual void end_text() = 0;                                                          // the running text ends here: what a cut character held back goes out
    virtual bool end_answer() = 0;                                                        // a call follows the answer: text held as the start of a stop string goes out as well. False: it was one, the reply is over
    virtual void new_message(bool reasoning) = 0;                                         // the next text of this kind belongs to another message than the text before it
    virtual void call(std::vector<ToolStreamEvent>& events) = 0;                          // a call's start (its name) and the pieces of its arguments; empties the list
    // Where the text of the oldest `tokens` tokens without a place went, for their log probabilities; `skip`: into none of them (control tokens).
    virtual void place(int tokens, LogprobEntry::Channel channel, int call) = 0;
    virtual void skip(int tokens) = 0;
};

struct ReplyOptions {
    bool thinks = false;                     // ChatDialect::thinks of the request
    bool parse_tools = true;
    bool stream_calls = true;                // calls are reported while they are written; false: whole, when they end
    ToolParamKinds kinds;                    // the declared parameter types of the request's tools
};

// Reads one reply token by token. Structure is decided by control token ids only: the same characters written with ordinary tokens are plain text.
class ReplyReader {
public:
    virtual ~ReplyReader() = default;
    virtual void token(int32_t id, const std::string& bytes, ReplyOut& out) = 0;
    virtual void settle(ReplyOut& out) = 0;                                               // the reply ended: text that waited for what follows it is decided
    virtual void finish(ReplyOut& out) = 0;                                               // then: a call that was cut off is closed (it is not among calls())
    virtual bool thinking() const = 0;                                                    // the next token belongs to the thinking
    virtual const std::vector<ToolCallResult>& calls() const = 0;                         // the whole calls so far
};

// Where a reply is, as far as its committed tokens tell. A value: the guard of the thinking budget copies it to look ahead in a window.
struct ReplyPhase {
    bool thinking = true;                    // the next token belongs to the thinking
    bool header = false;                     // a message's header is arriving (models whose replies are messages): the thinking may be about to begin
    std::string head;                        // its text so far
};

// ------------------------------------------------------------------------------------------------------------------------- the language

class ChatDialect {
public:
    virtual ~ChatDialect() = default;

    // ---- the model
    virtual const char* name() const = 0;                                                 // of the chat format, in /props
    virtual const char* model_name() const = 0;                                           // the model's name in the API when --alias gives none
    virtual int vocab_size() const = 0;                                                   // token ids are below it
    virtual const std::vector<int32_t>& stop_ids() const = 0;                             // the tokens that end the model's turn
    virtual const char* end_text() const = 0;                                             // the usual one, as text
    virtual const char* begin_text() const = 0;                                           // the token every text starts with; "" for a model without one
    virtual SamplingParams sampling(bool thinking) const = 0;                             // the creators' settings

    // ---- thinking effort
    // An API's name of an effort (none, minimal, low, medium, high, xhigh, max ...) as this model's level, "off" for no thinking, "" for a name nobody uses.
    virtual std::string effort_level(const std::string& api_name) const = 0;
    virtual std::string effort_of_budget(double thinking_tokens) const = 0;               // the level that suits a budget a client names instead of an effort
    // The level a request runs at (its default when it names none), "off" when it turned the thinking off. False with `err` for a value or a combination the model does not have.
    virtual bool resolve_effort(const ChatOptions& options, std::string& level, std::string& err) const = 0;
    virtual bool thinks(const std::string& level) const = 0;                              // a reply at this level may hold thinking; at "off" the client does not get to see it

    // ---- the prompt (the contracts of chat_format.hpp: build_chat_prompt_ids, chat_prompt_media)
    virtual bool build_prompt(const BpeTokenizer& tok, const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<int32_t>& ids, std::string& err,
                              const std::vector<MediaLayout>* layout = nullptr, std::vector<MediaRun>* runs = nullptr) const = 0;
    virtual bool prompt_media(const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<MediaRef>& order, std::string& err) const = 0;
    virtual const std::vector<int32_t>& media_pads() const = 0;                           // the tokens that stand for rows of a picture or video
    virtual std::vector<int32_t> raw_prompt(const BpeTokenizer& tok, const std::string& text) const = 0;   // a prompt without a chat (/v1/completions)
    // The prompt that asks for the text between `prefix` and `suffix`. False: the model was not made for it.
    virtual bool infill_prompt(const BpeTokenizer& tok, const std::vector<int32_t>& prefix, const std::string& suffix, std::vector<int32_t>& ids) const = 0;
    virtual bool system_anywhere() const = 0;                                             // system messages may stand between the others (else an API's later ones become user messages)
    // The prompt presents tools in groups with a description of their own (the Responses API's namespaces): a tool then carries "group": {name, description} beside its function,
    // whose name stays GROUP.NAME. Otherwise the group's description stands in front of the function's.
    virtual bool tool_groups() const = 0;

    // ---- the reply
    virtual std::unique_ptr<ReplyReader> reader(const BpeTokenizer& tok, const ReplyOptions& options) const = 0;
    virtual ReplyPhase phase() const = 0;                                                 // at the start of a reply that may think
    virtual void follow(ReplyPhase& phase, const BpeTokenizer& tok, int32_t token) const = 0;
    virtual bool thinks_again() const = 0;                                                // the thinking may open once more after it was closed
    // The tokens that close the thinking from outside. `again`: it was closed that way before and opened once more; what follows then is the answer.
    virtual std::vector<int32_t> close_thinking(const BpeTokenizer& tok, bool again) const = 0;
    virtual std::vector<int32_t> wrap_up(const BpeTokenizer& tok) const = 0;              // what a thinking that has used up its budget is ended with: a sentence, then close_thinking
    virtual int32_t think_close(const BpeTokenizer& tok) const = 0;                       // the first of them: the sampler changes from `thinking_temperature` to `temperature` behind it

    // ---- constrained replies: what a call looks like and what stands in front of a JSON answer (set once at the start: grammar::set_tool_form)
    virtual grammar::ToolForm tool_form() const = 0;
};

const ChatDialect& qwen4_dialect();

}  // namespace bfuzed
