// The Messages API reply: stream events (message_start, content_block_*, message_delta, message_stop) and the final message object.
#include <algorithm>
#include <string>
#include <vector>

#include "serve/dialects.hpp"
#include "serve/timings.hpp"

namespace bfuzed {
namespace {
std::string frame(const char* name, const std::string& json) { return std::string("event: ") + name + "\ndata: " + json + "\n\n"; }

class MessagesWriter : public DialectWriter {
public:
    MessagesWriter(std::string id, std::string model, int prompt_tokens) : id_(std::move(id)), model_(std::move(model)), prompt_(prompt_tokens) {}

    std::string stream_head() override {
        return frame("message_start", "{\"type\":\"message_start\",\"message\":{\"id\":" + json_quote(id_) + ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" +
                                          json_quote(model_) + ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                                          std::to_string(prompt_) + ",\"output_tokens\":0}}}");
    }

    std::string text(bool reasoning, const std::string& t) override {
        if (t.empty()) return {};
        const Kind want = reasoning ? Kind::Thinking : Kind::Text;
        std::string out;
        if (open_ < 0 || blocks_[idx()].kind != want) {
            out += close_open();
            Block b;
            b.kind = want;
            blocks_.push_back(std::move(b));
            open_ = static_cast<int>(blocks_.size()) - 1;
            out += frame("content_block_start", "{\"type\":\"content_block_start\",\"index\":" + std::to_string(open_) + ",\"content_block\":" +
                                                    (reasoning ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}" : "{\"type\":\"text\",\"text\":\"\"}") + "}");
        }
        blocks_[idx()].text += t;
        std::string d = "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(open_) + ",\"delta\":{\"type\":\"" + (reasoning ? "thinking_delta" : "text_delta") +
                        "\",\"" + (reasoning ? "thinking" : "text") + "\":" + json_quote(t) + "}";
        if (lp_on_) d += ",\"logprobs\":" + json_list(take(reasoning ? pend_.reasoning : pend_.content));
        d += "}";
        out += frame("content_block_delta", d);
        return out;
    }

    std::string new_text() override { return close_open(); }

    std::string tool_start(int, const std::string& name, const std::string& id) override {
        std::string out = close_open();
        Block b;
        b.kind = Kind::ToolUse;
        b.id = id;
        b.name = name;
        blocks_.push_back(std::move(b));
        open_ = static_cast<int>(blocks_.size()) - 1;
        ++tools_started_;
        out += tool_block_start(open_, id, name);
        return out;
    }

    std::string tool_args(int index, const std::string& piece) override {
        if (open_ < 0 || blocks_[idx()].kind != Kind::ToolUse) return {};
        blocks_[idx()].text += piece;
        return frame("content_block_delta", input_delta(open_, piece, index));
    }

    void logprob(LogprobEntry::Channel channel, int call, const std::string& entry) override {
        if (!lp_on_) return;
        pend_.add(channel, call, entry);
        all_.add(channel, call, entry);
    }

    void set_logprobs(bool on) override { lp_on_ = on; }

    std::string end(const EndInfo& u, const std::vector<std::string>& call_ids) override {
        std::string out = close_open();
        for (size_t k = static_cast<size_t>(tools_started_); k < u.tool_calls.size(); ++k) {
            Block b;
            b.kind = Kind::ToolUse;
            b.id = k < call_ids.size() ? call_ids[k] : std::string();
            b.name = u.tool_calls[k].name;
            b.text = u.tool_calls[k].arguments_json;
            const int at = static_cast<int>(blocks_.size());
            blocks_.push_back(b);
            out += tool_block_start(at, b.id, b.name);
            out += frame("content_block_delta", input_delta(at, b.text, static_cast<int>(k)));
            out += frame("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(at) + "}");
        }
        if (!u.stop_string.empty()) stop_reason_ = "stop_sequence";
        else if (!u.tool_calls.empty()) stop_reason_ = "tool_use";
        else if (u.finish_reason == "length") stop_reason_ = "max_tokens";
        else stop_reason_ = "end_turn";
        stop_sequence_ = u.stop_string;
        const int cached = std::max(0, std::min(u.cached_tokens, prompt_));
        usage_ = "{\"input_tokens\":" + std::to_string(prompt_ - cached) + ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":" + std::to_string(cached) +
                 ",\"output_tokens\":" + std::to_string(u.completion_tokens) + "}";
        timings_ = timings_json(u);
        ended_ = true;

        std::string md = "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json_quote(stop_reason_) + ",\"stop_sequence\":" + stop_sequence_json() + "},\"usage\":" + usage_ +
                         ",\"timings\":" + timings_;
        if (lp_on_) md += ",\"logprobs\":" + logprobs_object(pend_, false);
        md += "}";
        out += frame("message_delta", md);
        out += frame("message_stop", "{\"type\":\"message_stop\"}");
        return out;
    }

    std::string body() override {
        std::string b = "{\"id\":" + json_quote(id_) + ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_quote(model_) + ",\"content\":[";
        for (size_t i = 0; i < blocks_.size(); ++i) {
            if (i) b += ',';
            const Block& k = blocks_[i];
            switch (k.kind) {
                case Kind::Thinking: b += "{\"type\":\"thinking\",\"thinking\":" + json_quote(k.text) + ",\"signature\":\"\"}"; break;
                case Kind::Text: b += "{\"type\":\"text\",\"text\":" + json_quote(k.text) + "}"; break;
                case Kind::ToolUse:
                    b += "{\"type\":\"tool_use\",\"id\":" + json_quote(k.id) + ",\"name\":" + json_quote(k.name) + ",\"input\":" + (k.text.empty() ? std::string("{}") : k.text) + "}";
                    break;
            }
        }
        b += "],\"stop_reason\":" + json_quote(ended_ ? stop_reason_ : std::string("end_turn")) + ",\"stop_sequence\":" + stop_sequence_json() + ",\"usage\":" +
             (ended_ ? usage_ : "{\"input_tokens\":" + std::to_string(prompt_) + ",\"output_tokens\":0}");
        if (ended_) b += ",\"timings\":" + timings_;
        if (lp_on_) b += ",\"logprobs\":" + logprobs_object(all_, false);
        b += "}";
        return b;
    }

    std::string stream_error(const std::string& message, const std::string&) override {
        return frame("error", "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":" + json_quote(message) + "}}");
    }

    std::string keep_alive() override { return frame("ping", "{\"type\":\"ping\"}"); }

private:
    enum class Kind { Thinking, Text, ToolUse };
    struct Block {
        Kind kind = Kind::Text;
        std::string text, id, name;
    };

    size_t idx() const { return static_cast<size_t>(open_); }

    // The frame that ends the open block (nothing when none is open).
    std::string close_open() {
        if (open_ < 0) return {};
        const std::string f = frame("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(open_) + "}");
        open_ = -1;
        return f;
    }

    static std::string tool_block_start(int index, const std::string& id, const std::string& name) {
        return frame("content_block_start", "{\"type\":\"content_block_start\",\"index\":" + std::to_string(index) + ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + json_quote(id) +
                                                ",\"name\":" + json_quote(name) + ",\"input\":{}}}");
    }

    // The JSON of an input_json_delta event; carries the pending log probabilities of call `call` when they are on.
    std::string input_delta(int block, const std::string& piece, int call) {
        std::string d = "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(block) + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" + json_quote(piece) + "}";
        if (lp_on_) {
            std::vector<std::string> mine;
            auto it = pend_.tools.find(call);
            if (it != pend_.tools.end()) {
                mine = std::move(it->second);
                pend_.tools.erase(it);
            }
            d += ",\"logprobs\":" + json_list(mine);
        }
        return d + "}";
    }

    static std::vector<std::string> take(std::vector<std::string>& group) {
        std::vector<std::string> out = std::move(group);
        group.clear();
        return out;
    }

    std::string stop_sequence_json() const { return stop_sequence_.empty() ? std::string("null") : json_quote(stop_sequence_); }

    std::string id_, model_;
    int prompt_ = 0;
    bool lp_on_ = false;
    std::vector<Block> blocks_;
    int open_ = -1;
    int tools_started_ = 0;
    LogprobBuf pend_, all_;
    bool ended_ = false;
    std::string stop_reason_ = "end_turn", stop_sequence_, usage_, timings_;
};

}  // namespace

std::unique_ptr<DialectWriter> make_messages_writer(const std::string& id, const std::string& model, int prompt_tokens, IdMaker) {
    return std::make_unique<MessagesWriter>(id, model, prompt_tokens);
}

}  // namespace bfuzed
