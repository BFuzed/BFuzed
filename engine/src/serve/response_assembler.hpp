#pragma once
// Turns the committed tokens of one reply into the events the API layer works with: thinking text, answer text, tool calls, log probabilities, the end.
// What the tokens mean is the reader's (serve/chat_dialect.hpp: ReplyReader, one per model); this class does what every model shares: it cuts text at whole characters, matches the client's
// stop strings in the answer, keeps the log probabilities beside their text, and counts.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "serve/chat_dialect.hpp"
#include "serve/engine_port.hpp"
#include "serve/events.hpp"
#include "serve/request_book.hpp"
#include "serve/stop_matcher.hpp"
#include "serve/tool_stream.hpp"
#include "tokenizer.hpp"

namespace bfuzed {
struct AssemblerOptions {
    const BpeTokenizer* tok = nullptr;       // required
    const ChatDialect* dialect = nullptr;    // the model's chat language (null: qwen4_dialect())
    bool think_prefilled = false;            // the reply may hold thinking (ChatDialect::thinks; for a model whose prompt ends inside a think block: it does)
    bool parse_tools = true;                 // the model's tool calls become calls
    bool split_reasoning = true;             // false: everything is answer text (raw completions)
    bool stream_calls = true;                // the client sees calls while they are written
    bool hide_thinking = false;              // the client turned the thinking off, and the model may think all the same: nothing of it is reported but the number of its tokens
    std::vector<std::string> stops;          // client stop strings (the answer text only)
    bool one_call = false;                   // the reply ends behind its first whole call, as it does at a stop string
    ToolParamKinds tool_kinds;               // declared parameter types of the request's tools
    const std::atomic<bool>* cancel = nullptr;
    std::shared_ptr<RequestBook::Card> card;  // where the reply is told about (null: nowhere)
};

class ResponseAssembler : public TokenSink, private ReplyOut {
public:
    using Emit = std::function<void(Event&&)>;
    ResponseAssembler(const AssemblerOptions& opts, Emit emit);

    // False when the request must end here: a stop string completed, the only call it may have is whole, or the cancel flag is set.
    bool on_tokens(const int32_t* tok, int n, const LogprobRow* lp) override;
    // The engine thread is about to take the request: the speed figures count from here.
    void mark_start();
    void mark_waiting();                                      // the engine did not take the request after all
    // The engine is done with the request: flushes what is held and emits the End (or Error) event.
    void finish(const JobEnd& end);
    // How far its prompt has been read: `known` tokens were there already, `reached` are there now (-1: nobody knows).
    void read(int known, int reached) {
        if (!o_.card || (known == known_ && reached == reached_ && got_first_ == told_)) return;
        known_ = known, reached_ = reached, told_ = got_first_;
        o_.card->read(known, reached);
    }

    int completion_tokens() const { return consumed_; }
    double prompt_ms() const { return prompt_ms_; }           // of the finished reply
    double predicted_ms() const { return predicted_ms_; }

private:
    using Clock = std::chrono::steady_clock;

    // ---- what the reader reports
    void text(bool reasoning, const std::string& bytes) override;
    void end_text() override { flush_channel(true); }
    bool end_answer() override;
    void new_message(bool reasoning) override;
    void call(std::vector<ToolStreamEvent>& events) override;
    void place(int tokens, LogprobEntry::Channel channel, int call) override;
    void skip(int tokens) override;

    void flush_channel(bool final);                   // releases the byte buffer to the current channel
    void emit_text(bool reasoning, std::string text);
    void emit_pending_logprobs();

    AssemblerOptions o_;
    Emit emit_;
    std::unique_ptr<ReplyReader> reader_;   // null: every token is answer text

    std::string buf_;                      // bytes of the current channel not released yet
    bool reasoning_ = false;               // the current channel
    bool calling_ = false;                 // what was written last belongs to a tool call
    int known_ = -1, reached_ = -1;        // as told last,
    bool told_ = false;                    // and whether the first token was there by then
    StopMatcher stop_;

    std::deque<LogprobEntry> waiting_;     // entries of tokens the reader has not placed yet
    std::vector<LogprobEntry> pending_;    // entries placed during the current on_tokens

    int consumed_ = 0;
    double prompt_ms_ = 0.0, predicted_ms_ = 0.0;
    int reasoning_consumed_ = 0;
    bool stopped_ = false;

    Clock::time_point t_start_, t_first_;
    bool got_first_ = false;
};

}  // namespace bfuzed
