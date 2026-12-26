// The chat language of Qwen4-35B-A3B: the prompt is chat_format.cpp's; a reply starts inside a <think> block (or behind a closed one), </think> ends it, <tool_call> ... </tool_call> are its calls.
#include "prefill/media_prompt.hpp"
#include "product.hpp"
#include "serve/chat_dialect.hpp"
#include "serve/code_tracker.hpp"
#include "serve/thinking_budget.hpp"

namespace bfuzed {
namespace {
const char kCallOpenText[] = "<tool_call>";
const char kFunctionTag[] = "<function=";

std::string without_leading_space(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || (s[i] >= '\t' && s[i] <= '\r'))) ++i;
    return s.substr(i);
}

class Qwen4Reader : public ReplyReader {
public:
    Qwen4Reader(const BpeTokenizer& tok, const ReplyOptions& o) : tools_(o.kinds), thinking_(o.thinks) {
        think_close_ = tok.special_id("</think>");
        if (!o.parse_tools) return;
        call_open_ = tok.special_id(kCallOpenText);
        call_close_ = tok.special_id("</tool_call>");
    }

    void token(int32_t t, const std::string& text, ReplyOut& out) override {
        if (in_call_) {                              // inside a tool call everything belongs to the call
            out.place(1, LogprobEntry::Tool, call_index_);
            std::vector<ToolStreamEvent> evs;
            if (t == call_close_) {
                tools_.end_call(evs);
                in_call_ = false;
            } else {
                tools_.feed(text, evs);
            }
            out.call(evs);
            return;
        }
        if (probing_) {                              // a call-open token in the thinking is still undecided
            if (t != think_close_ && t != call_open_) {
                ++probe_tokens_;
                probe_text_ += text;
                probe_step(out);
                return;
            }
            probe_settle_as_text(out);
        }
        if (thinking_ && t == think_close_) {        // the close of the thinking has no text of its own
            out.end_text();
            out.skip(1);
            thinking_ = false;
            return;
        }
        if (t == call_open_) {
            out.end_text();
            if (thinking_) {
                if (!code_.in_code() && code_.at_line_start()) {
                    probing_ = true;
                    probe_tokens_ = 1;
                    probe_text_.clear();
                } else {
                    out.place(1, LogprobEntry::Reasoning, call_index_);
                    say(kCallOpenText, out);
                }
            } else if (!out.end_answer()) {
                out.place(1, LogprobEntry::Content, call_index_);
            } else {
                out.place(1, LogprobEntry::Tool, tools_.started());
                start_call_with(kCallOpenText, out);
            }
            return;
        }
        out.place(1, thinking_ ? LogprobEntry::Reasoning : LogprobEntry::Content, call_index_);
        say(text, out);
    }

    void settle(ReplyOut& out) override { if (probing_) probe_settle_as_text(out); }
    void finish(ReplyOut& out) override {
        if (!in_call_) return;
        std::vector<ToolStreamEvent> evs;
        tools_.finish(evs);
        out.call(evs);
        in_call_ = false;
    }
    bool thinking() const override { return thinking_; }
    const std::vector<ToolCallResult>& calls() const override { return tools_.calls(); }

private:
    void say(const std::string& text, ReplyOut& out) {
        if (thinking_) code_.feed(text);
        out.text(thinking_, text);
    }
    void start_call_with(const std::string& text, ReplyOut& out) {
        call_index_ = tools_.started();
        in_call_ = true;
        std::vector<ToolStreamEvent> evs;
        tools_.feed(text, evs);
        out.call(evs);
    }

    // A call-open token in the thinking waits: it is a call only when it stands at the start of a line outside code and `<function=` follows it.
    void probe_step(ReplyOut& out) {
        const std::string head = without_leading_space(probe_text_);
        const size_t tag_len = sizeof(kFunctionTag) - 1;
        if (head.size() < tag_len) {
            if (head.compare(0, head.size(), kFunctionTag, head.size()) == 0) return;   // still a possible start: wait
            probe_settle_as_text(out);
        } else if (head.compare(0, tag_len, kFunctionTag) == 0) {
            probe_become_call(out);
        } else {
            probe_settle_as_text(out);
        }
    }
    void probe_become_call(ReplyOut& out) {
        probing_ = false;
        out.place(probe_tokens_, LogprobEntry::Tool, tools_.started());
        code_.reset();   // the thinking after the call starts afresh
        const std::string text = kCallOpenText + probe_text_;
        probe_text_.clear();
        start_call_with(text, out);
    }
    void probe_settle_as_text(ReplyOut& out) {
        probing_ = false;
        out.place(probe_tokens_, LogprobEntry::Reasoning, call_index_);
        const std::string text = kCallOpenText + probe_text_;
        probe_text_.clear();
        say(text, out);
    }

    ToolStream tools_;
    CodeTracker code_;
    int32_t think_close_ = -1, call_open_ = -1, call_close_ = -1;
    bool thinking_ = false;
    bool in_call_ = false;
    int call_index_ = 0;
    bool probing_ = false;
    int probe_tokens_ = 0;
    std::string probe_text_;
};

class Qwen4Dialect : public ChatDialect {
public:
    const char* name() const override { return "qwen4"; }
    const char* model_name() const override { return kModelAlias; }
    int vocab_size() const override { return 248320; }
    const std::vector<int32_t>& stop_ids() const override { static const std::vector<int32_t> v = {248044, 248046}; return v; }
    const char* end_text() const override { return "<|im_end|>"; }
    const char* begin_text() const override { return ""; }
    SamplingParams sampling(bool thinking) const override { return thinking ? SamplingParams::thinking() : SamplingParams::non_thinking(); }

    std::string effort_level(const std::string& n) const override {
        if (n == "none" || n == "off" || n == "minimal" || n == "disabled" || n == "false" || n == "no_think") return "off";
        if (n == "low") return "low";
        if (n == "medium" || n == "high") return "high";
        return n == "xhigh" || n == "max" || n == "maximum" ? "xhigh" : "";
    }
    std::string effort_of_budget(double tokens) const override { return tokens <= 2048 ? "low" : "high"; }
    bool resolve_effort(const ChatOptions& o, std::string& level, std::string& err) const override { return normalize_thinking(o, level, err); }
    bool thinks(const std::string& level) const override { return level != "off"; }

    bool build_prompt(const BpeTokenizer& tok, const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<int32_t>& ids, std::string& err,
                      const std::vector<MediaLayout>* layout, std::vector<MediaRun>* runs) const override {
        return build_chat_prompt_ids(tok, msgs, tools, options, ids, err, layout, runs);
    }
    bool prompt_media(const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<MediaRef>& order, std::string& err) const override {
        return chat_prompt_media(msgs, tools, options, order, err);
    }
    const std::vector<int32_t>& media_pads() const override { static const std::vector<int32_t> v = {kImagePadId, kVideoPadId}; return v; }
    std::vector<int32_t> raw_prompt(const BpeTokenizer& tok, const std::string& text) const override { return tok.encode(text, true); }
    bool infill_prompt(const BpeTokenizer& tok, const std::vector<int32_t>& prefix, const std::string& suffix, std::vector<int32_t>& ids) const override {
        ids.assign(1, tok.special_id("<|fim_prefix|>"));
        ids.insert(ids.end(), prefix.begin(), prefix.end());
        ids.push_back(tok.special_id("<|fim_suffix|>"));
        const std::vector<int32_t> sfx = tok.encode(suffix, true);
        ids.insert(ids.end(), sfx.begin(), sfx.end());
        ids.push_back(tok.special_id("<|fim_middle|>"));
        return true;
    }
    bool system_anywhere() const override { return false; }
    bool tool_groups() const override { return false; }

    std::unique_ptr<ReplyReader> reader(const BpeTokenizer& tok, const ReplyOptions& o) const override { return std::make_unique<Qwen4Reader>(tok, o); }
    ReplyPhase phase() const override { return {}; }
    void follow(ReplyPhase& phase, const BpeTokenizer& tok, int32_t token) const override { if (token == think_close(tok)) phase.thinking = false; }
    bool thinks_again() const override { return false; }
    std::vector<int32_t> close_thinking(const BpeTokenizer& tok, bool) const override { return {think_close(tok)}; }
    std::vector<int32_t> wrap_up(const BpeTokenizer& tok) const override { return tok.encode(kWrapUpText, true); }
    int32_t think_close(const BpeTokenizer& tok) const override { return tok.special_id("</think>"); }

    grammar::ToolForm tool_form() const override { return grammar::qwen_tool_form(); }
};

}  // namespace

const ChatDialect& qwen4_dialect() {
    static const Qwen4Dialect d;
    return d;
}

}  // namespace bfuzed
