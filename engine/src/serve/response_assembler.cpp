#include "serve/response_assembler.hpp"

#include <utility>

#include "serve/utf8.hpp"

namespace bfuzed {
namespace {
double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

LogprobEntry make_entry(int32_t id, const LogprobRow& row) {
    LogprobEntry e;
    e.id = id;
    e.logprob = row.logprob;
    const int n = row.n_top < kMaxTopLogprobs ? row.n_top : kMaxTopLogprobs;
    for (int k = 0; k < n; ++k) e.top.emplace_back(row.top_id[k], row.top_logprob[k]);
    return e;
}

}  // namespace

ResponseAssembler::ResponseAssembler(const AssemblerOptions& opts, Emit emit) : o_(opts), emit_(std::move(emit)), stop_(opts.stops) {
    if (!o_.dialect) o_.dialect = &qwen4_dialect();
    if (o_.split_reasoning && o_.tok) {
        ReplyOptions r;
        r.thinks = o_.think_prefilled;
        r.parse_tools = o_.parse_tools;
        r.stream_calls = o_.stream_calls;
        r.kinds = o_.tool_kinds;
        reader_ = o_.dialect->reader(*o_.tok, r);
    }
    t_start_ = t_first_ = Clock::now();
}

void ResponseAssembler::mark_start() {
    t_start_ = Clock::now();
    if (o_.card) o_.card->started();
}

void ResponseAssembler::mark_waiting() {
    if (o_.card) o_.card->waits();
}

// ---------------------------------------------------------------------------------------------------------------- emitting

void ResponseAssembler::emit_text(bool reasoning, std::string text) {
    if (text.empty()) return;
    Event e;
    e.type = Event::Text;
    e.reasoning = reasoning;
    e.text = std::move(text);
    emit_(std::move(e));
}

void ResponseAssembler::new_message(bool reasoning) {
    if (reasoning && o_.hide_thinking) return;
    Event e;
    e.type = Event::Break;
    e.reasoning = reasoning;
    emit_(std::move(e));
}

void ResponseAssembler::call(std::vector<ToolStreamEvent>& events) {
    calling_ = true;
    for (ToolStreamEvent& t : events) {
        if (o_.one_call && t.index > 0) continue;             // a message with two calls that is read when it ends
        Event e;
        e.type = t.kind == ToolStreamEvent::Start ? Event::ToolStart : Event::ToolArgs;
        e.index = t.index;
        e.text = std::move(t.text);
        emit_(std::move(e));
    }
    events.clear();
}

void ResponseAssembler::emit_pending_logprobs() {
    if (pending_.empty()) return;
    Event e;
    e.type = Event::Logprobs;
    e.logprobs = std::move(pending_);
    pending_.clear();
    emit_(std::move(e));
}

// ---------------------------------------------------------------------------------------------------------------- text

void ResponseAssembler::text(bool reasoning, const std::string& bytes) {
    if (reasoning != reasoning_) flush_channel(true);
    reasoning_ = reasoning;
    calling_ = false;
    buf_ += bytes;
    flush_channel(false);
}

void ResponseAssembler::flush_channel(bool final) {
    const size_t k = final ? buf_.size() : utf8_complete_prefix(buf_);
    if (k == 0) return;
    const std::string piece = sanitize_utf8(buf_.substr(0, k));
    buf_.erase(0, k);
    if (!reasoning_ || !o_.hide_thinking) emit_text(reasoning_, reasoning_ ? piece : stop_.push(piece));
}

bool ResponseAssembler::end_answer() {
    if (!stop_.hit()) emit_text(false, stop_.flush());
    return !stop_.hit();
}

// ---------------------------------------------------------------------------------------------------------------- log probabilities

void ResponseAssembler::place(int tokens, LogprobEntry::Channel channel, int call) {
    if (channel == LogprobEntry::Reasoning && o_.hide_thinking) return skip(tokens);
    for (; tokens > 0 && !waiting_.empty(); --tokens) {
        waiting_.front().channel = channel;
        waiting_.front().call = call;
        pending_.push_back(std::move(waiting_.front()));
        waiting_.pop_front();
    }
}

void ResponseAssembler::skip(int tokens) {
    for (; tokens > 0 && !waiting_.empty(); --tokens) waiting_.pop_front();
}

// ---------------------------------------------------------------------------------------------------------------- the tokens, the end

bool ResponseAssembler::on_tokens(const int32_t* tok, int n, const LogprobRow* lp) {
    if (n > 0 && !got_first_) {
        t_first_ = Clock::now();
        got_first_ = true;
    }
    const int before = consumed_, thought = reasoning_consumed_;
    for (int i = 0; i < n; ++i) {
        ++consumed_;
        if (reader_ && reader_->thinking()) ++reasoning_consumed_;
        if (lp) waiting_.push_back(make_entry(tok[i], lp[i]));
        const std::string bytes = o_.tok->decode_token(tok[i]);
        if (reader_) {
            reader_->token(tok[i], bytes, *this);
        } else {
            place(1, LogprobEntry::Content, 0);
            text(false, bytes);
        }
        if (stop_.hit() || (o_.one_call && reader_ && !reader_->calls().empty())) {
            stopped_ = true;
            break;
        }
    }
    emit_pending_logprobs();
    if (o_.card)
        o_.card->tokens(consumed_ - before, reasoning_consumed_ - thought, reader_ && reader_->thinking() ? RequestPhase::Reasoning : calling_ ? RequestPhase::Tool : RequestPhase::Generating);
    const bool cancelled = o_.cancel && o_.cancel->load();
    return !stopped_ && !cancelled;
}

void ResponseAssembler::finish(const JobEnd& end) {
    if (end.failed) {
        Event e;
        e.type = Event::Error;
        e.text = end.err.empty() ? std::string("generation failed") : end.err;
        e.again = end.again && !got_first_;
        if (o_.card) e.again ? o_.card->given_back() : o_.card->ended("failed", e.text, end.cached_tokens, end.drafted, end.kept);
        emit_(std::move(e));
        return;
    }
    if (reader_) reader_->settle(*this);
    emit_pending_logprobs();
    flush_channel(true);
    if (reader_) reader_->finish(*this);
    if (!reader_ || !reader_->thinking()) end_answer();

    const auto now = Clock::now();
    if (end.cancelled && !end.hit_stop && !stop_.hit()) {
        prompt_ms_ = ms_between(t_start_, got_first_ ? t_first_ : now), predicted_ms_ = got_first_ ? ms_between(t_first_, now) : 0.0;
        if (o_.card) o_.card->ended("cancelled", {}, end.cached_tokens, end.drafted, end.kept);
        return emit_(cancelled_here());
    }
    Event e;
    e.type = Event::End;
    EndInfo& u = e.end;
    u.prompt_tokens = end.prompt_tokens;
    u.cached_tokens = end.cached_tokens;
    u.completion_tokens = consumed_;
    u.reasoning_tokens = reasoning_consumed_;
    if (reader_)
        for (const ToolCallResult& c : reader_->calls())
            if (u.tool_calls.empty() || !o_.one_call) u.tool_calls.push_back(ParsedToolCall{c.name, c.arguments_json});
    if (stop_.hit()) u.stop_string = stop_.matched();
    if (!u.tool_calls.empty()) u.finish_reason = "tool_calls";
    else if (end.hit_stop || stop_.hit()) u.finish_reason = "stop";
    else u.finish_reason = "length";
    if (o_.card) o_.card->ended(!u.tool_calls.empty() ? "tool" : u.finish_reason == "stop" ? "done" : "length", {}, end.cached_tokens, end.drafted, end.kept);
    u.prompt_ms = prompt_ms_ = ms_between(t_start_, got_first_ ? t_first_ : now);
    u.predicted_ms = predicted_ms_ = got_first_ ? ms_between(t_first_, now) : 0.0;
    emit_(std::move(e));
}

}  // namespace bfuzed
