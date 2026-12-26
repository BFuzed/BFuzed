#include "models/muse/dialect.hpp"

#include <filesystem>

#include "models/muse/chat_prompt.hpp"
#include "models/muse/chat_reply.hpp"
#include "models/muse/tokenizer_split.hpp"
#include "product.hpp"
#include "serve/thinking_budget.hpp"

namespace bfuzed::muse {
namespace {
class MuseDialect : public ChatDialect {
public:
    const char* name() const override { return "muse_glimmer"; }
    const char* model_name() const override { return kMuseModelAlias; }
    int vocab_size() const override { return kVocab; }
    const std::vector<int32_t>& stop_ids() const override { static const std::vector<int32_t> v = {kEndOfTurn, kEndOfText}; return v; }
    const char* end_text() const override { return "<|eot|>"; }
    const char* begin_text() const override { return "<|begin_of_text|>"; }
    SamplingParams sampling(bool) const override {                   // the creators' generation_config.json
        SamplingParams p;
        p.temp = 1.0f;
        p.top_p = 0.95f;
        p.top_k = 64;
        return p;
    }

    // ---- effort: a reasoning strength in the system message. No switch turns the reasoning off: off runs at the lowest strength.
    std::string effort_level(const std::string& n) const override {
        if (n == "none" || n == "off" || n == "minimal" || n == "disabled" || n == "false" || n == "no_think") return "off";
        if (n == "low" || n == "medium" || n == "high" || n == "xhigh") return n;
        return n == "max" || n == "maximum" ? "xhigh" : "";
    }
    std::string effort_of_budget(double tokens) const override { return tokens <= 2048 ? "low" : tokens <= 8192 ? "medium" : "high"; }
    bool resolve_effort(const ChatOptions& o, std::string& level, std::string& err) const override {
        level = o.enable_thinking == 0 ? "off" : o.reasoning_effort.empty() ? "xhigh" : effort_level(o.reasoning_effort);
        if (level.empty()) err = "unsupported reasoning_effort value: '" + o.reasoning_effort + "', expected one of low, medium, high, xhigh";
        return !level.empty();
    }
    bool thinks(const std::string&) const override { return true; }

    // ---- the prompt
    bool build_prompt(const BpeTokenizer& tok, const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<int32_t>& ids, std::string& err,
                      const std::vector<MediaLayout>* layout, std::vector<MediaRun>* runs) const override {
        static const std::vector<MediaLayout> none;
        int strength = 0;
        return strength_of(options, strength, err) && write_prompt(&tok, msgs, tools, options, strength, ids, err, nullptr, layout ? layout : &none, runs);
    }
    bool prompt_media(const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& options, std::vector<MediaRef>& order, std::string& err) const override {
        std::vector<int32_t> ids;
        return write_prompt(nullptr, msgs, tools, options, 0, ids, err, &order, nullptr, nullptr);
    }
    const std::vector<int32_t>& media_pads() const override { static const std::vector<int32_t> v = {kPatch, kVideoPatch}; return v; }
    std::vector<int32_t> raw_prompt(const BpeTokenizer& tok, const std::string& text) const override {   // every text the model has seen starts with the begin token
        std::vector<int32_t> ids = tok.encode(text, true);
        if (ids.empty() || ids[0] != kBeginOfText) ids.insert(ids.begin(), kBeginOfText);
        return ids;
    }
    bool infill_prompt(const BpeTokenizer&, const std::vector<int32_t>&, const std::string&, std::vector<int32_t>&) const override { return false; }
    bool system_anywhere() const override { return true; }
    bool tool_groups() const override { return true; }

    // ---- the reply
    std::unique_ptr<ReplyReader> reader(const BpeTokenizer&, const ReplyOptions& o) const override { return std::make_unique<MessageReader>(o); }
    ReplyPhase phase() const override { return {false, true, {}}; }
    void follow(ReplyPhase& p, const BpeTokenizer& tok, int32_t id) const override {
        if (id == kEndOfTurn) {
            p = {false, false, {}};
        } else if (id == kStart || id == kEndOfMessage) {
            p = phase();
        } else if (p.header && id == kMessage) {
            p = {recipient_of(p.head) == "self", false, {}};
        } else if (p.header) {
            p.head += tok.decode_token(id);
            if (p.head.size() > 512) p = {false, false, {}};
        }
    }
    bool thinks_again() const override { return true; }
    std::vector<int32_t> close_thinking(const BpeTokenizer& tok, bool again) const override {
        std::vector<int32_t> ids = {kEndOfMessage, kStart};
        const std::vector<int32_t> header = tok.encode(again ? "assistant to=user" : "assistant", false);
        ids.insert(ids.end(), header.begin(), header.end());
        if (again) ids.push_back(kMessage);
        return ids;
    }
    std::vector<int32_t> wrap_up(const BpeTokenizer& tok) const override {
        std::vector<int32_t> ids = tok.encode(kWrapUpSentence, false);
        const std::vector<int32_t> close = close_thinking(tok, false);
        ids.insert(ids.end(), close.begin(), close.end());
        return ids;
    }
    int32_t think_close(const BpeTokenizer&) const override { return kEndOfMessage; }

    // ---- a constrained reply: one message of reasoning at most, then the messages to the tools or the one to the user
    grammar::ToolForm tool_form() const override {
        grammar::ToolForm f;
        f.control = {{"<|message|>", kMessage}, {"<|eom|>", kEndOfMessage}, {"<|start|>", kStart}};
        f.lead = "(\" to=self\" <[" + std::to_string(kMessage) + "]> !<[" + std::to_string(kEndOfMessage) + "]>* <[" + std::to_string(kEndOfMessage) + "]> <[" + std::to_string(kStart) + "]> \"assistant\")?";
        f.answer_open = " to=user<|message|>";
        f.call_open = " to=";
        f.fn_mid = "<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n";
        f.fn_close = "</atem:invoke>\n</atem:function_calls>";
        f.call_between = "<|eom|><|start|>assistant";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.attribute = attribute_text;
        return f;
    }

private:
    bool strength_of(const ChatOptions& o, int& strength, std::string& err) const {
        std::string level;
        if (!resolve_effort(o, level, err)) return false;
        strength = level == "off" || level == "low" ? 8 : level == "medium" ? 32 : level == "high" ? 256 : 512;
        return true;
    }
};

}  // namespace

const ChatDialect& chat_dialect() {
    static const MuseDialect d;
    return d;
}

bool load_tokenizer(const std::string& path, BpeTokenizer& tok, std::string& err) {
    if (!tok.load_json(path, kSplitPattern, split_text, {kEndOfTurn, kEndOfText}, err)) return false;
    static const std::pair<const char*, int32_t> kExpected[] = {
        {"<|begin_of_text|>", kBeginOfText}, {"<|end_of_text|>", kEndOfText}, {"<|eom|>", kEndOfMessage}, {"<|eot|>", kEndOfTurn}, {"<|start|>", kStart}, {"<|message|>", kMessage},
        {"<|image_start|>", kImageOpen}, {"<|image_end|>", kImageClose}, {"<|patch|>", kPatch}, {"<|vid_start|>", kVideoOpen}, {"<|vid_end|>", kVideoClose},
        {"<|vid_frame_separator|>", kVideoSeparator}, {"<|video|>", kVideoPatch}};
    for (const auto& [text, id] : kExpected)
        if (tok.special_id(text) != id) { err = "tokenizer '" + path + "': " + text + " is not token " + std::to_string(id) + ": this is not Muse Glimmer 1.5's tokenizer"; return false; }
    return true;
}

std::string tokenizer_beside(const std::string& model_file) {
    return (std::filesystem::path(model_file).parent_path() / "tokenizer.json").string();
}

}  // namespace bfuzed::muse
