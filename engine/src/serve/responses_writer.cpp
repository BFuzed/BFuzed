// The OpenAI Responses reply: stream events (response.created ... response.completed) and the final response object.
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "serve/base64.hpp"
#include "serve/dialects.hpp"
#include "serve/timings.hpp"

namespace bfuzed {
namespace {
long long now_seconds() { return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

std::string q(const std::string& s) { return json_quote(s); }

class ResponsesWriter : public DialectWriter {
public:
    ResponsesWriter(std::string id, std::string model, int prompt_tokens, const ResponsesMeta& meta, IdMaker ids, long long created)
        : id_(std::move(id)), model_(std::move(model)), prompt_(prompt_tokens), meta_(meta), ids_(std::move(ids)), created_(created >= 0 ? created : now_seconds()) {}

    std::string stream_head() override {
        std::string out = frame("response.created", "\"response\":" + response("in_progress"));
        out += frame("response.in_progress", "\"response\":" + response("in_progress"));
        return out;
    }

    std::string keep_alive() override { return frame("response.in_progress", "\"response\":" + response("in_progress")); }

    std::string text(bool reasoning, const std::string& t) override {
        if (t.empty()) return {};
        const Kind want = reasoning ? Kind::Reasoning : Kind::Message;
        std::string out;
        if (open_ >= 0 && items_[at()].kind != want) out += close("completed");
        if (open_ < 0) out += open(want, "", "", "", false);
        Item& it = items_[at()];
        it.text += t;
        if (reasoning) {
            std::string f = head(it) + ",\"content_index\":0,\"delta\":" + q(t);
            if (lp_on_) f += ",\"logprobs\":" + json_list(move_into(it.lps, pend_.reasoning));
            out += frame("response.reasoning_text.delta", f);
        } else {
            std::string f = head(it) + ",\"content_index\":0,\"delta\":" + q(t) + ",\"logprobs\":" + json_list(move_into(it.lps, pend_.content));
            out += frame("response.output_text.delta", f);
        }
        return out;
    }

    std::string new_text() override { return close("completed"); }

    std::string tool_start(int, const std::string& name, const std::string& id) override {
        std::string out = close("completed");
        const ResponsesMeta::ToolName* n = lookup(name);
        out += open(n && n->custom ? Kind::Custom : Kind::Function, id, n ? n->name : name, n ? n->ns : std::string(), true);
        ++started_;
        return out;
    }

    std::string tool_args(int, const std::string& piece) override {
        if (open_ < 0 || !is_call(items_[at()].kind)) return {};
        Item& it = items_[at()];
        it.text += piece;
        if (it.kind == Kind::Custom) return {};
        std::string f = head(it) + ",\"delta\":" + q(piece);
        if (lp_on_) f += ",\"logprobs\":" + json_list(move_into(it.lps, pend_calls_[it.call_pos]));
        return frame("response.function_call_arguments.delta", f);
    }

    void logprob(LogprobEntry::Channel channel, int call, const std::string& entry) override {
        if (!lp_on_) return;
        switch (channel) {
            case LogprobEntry::Content: pend_.content.push_back(entry); break;
            case LogprobEntry::Reasoning: pend_.reasoning.push_back(entry); break;
            case LogprobEntry::Tool: pend_calls_[call].push_back(entry); break;
        }
    }

    void set_logprobs(bool on) override { lp_on_ = on; }

    std::string end(const EndInfo& u, const std::vector<std::string>& call_ids) override {
        const bool length = u.finish_reason == "length";
        const bool unfinished = started_ > static_cast<int>(u.tool_calls.size());
        std::string out = close(length || unfinished ? "incomplete" : "completed");

        for (size_t k = static_cast<size_t>(started_); k < u.tool_calls.size(); ++k) {
            const ParsedToolCall& c = u.tool_calls[k];
            const ResponsesMeta::ToolName* n = lookup(c.name);
            const bool custom = n && n->custom;
            out += open(custom ? Kind::Custom : Kind::Function, k < call_ids.size() ? call_ids[k] : std::string(), n ? n->name : c.name, n ? n->ns : std::string(), false);
            Item& it = items_[at()];
            if (custom) {
                it.text = custom_input(c.arguments_json);
                out += frame("response.custom_tool_call_input.delta", head(it) + ",\"delta\":" + q(it.text));
            } else {
                it.text = c.arguments_json;
                out += frame("response.function_call_arguments.delta", head(it) + ",\"delta\":" + q(it.text));
            }
            out += close("completed");
        }
        settle_leftovers();

        const int cached = std::max(0, std::min(u.cached_tokens, prompt_));
        usage_ = "{\"input_tokens\":" + std::to_string(prompt_) + ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "},\"output_tokens\":" +
                 std::to_string(u.completion_tokens) + ",\"output_tokens_details\":{\"reasoning_tokens\":" + std::to_string(u.reasoning_tokens) + "},\"total_tokens\":" +
                 std::to_string(prompt_ + u.completion_tokens) + "}";
        timings_ = timings_json(u);
        ended_ = true;
        finish_length_ = length;
        if (length || unfinished) {
            status_ = "incomplete";
            out += frame("response.incomplete", "\"response\":" + response("incomplete"));
        } else {
            status_ = "completed";
            completed_at_ = now_seconds();
            out += frame("response.completed", "\"response\":" + response("completed"));
        }
        return out;
    }

    std::string body() override { return response(ended_ || failed_ ? status_ : "completed"); }

    std::string stream_error(const std::string& message, const std::string& code) override {
        if (open_ >= 0) {
            items_[at()].status = "incomplete";
            open_ = -1;
        }
        failed_ = true;
        error_message_ = message, error_code_ = code.empty() ? "server_error" : code;
        status_ = "failed";
        return frame("response.failed", "\"response\":" + response("failed"));
    }

private:
    enum class Kind { Reasoning, Message, Function, Custom };
    struct Item {
        Kind kind = Kind::Message;
        std::string id, status = "in_progress", text, call_id, name, ns;
        std::vector<std::string> lps;
        int call_pos = -1;
        bool streamed = false;   // started by tool_start (its arguments went out piece by piece)
    };

    static bool is_call(Kind k) { return k == Kind::Function || k == Kind::Custom; }
    size_t at() const { return static_cast<size_t>(open_); }

    const ResponsesMeta::ToolName* lookup(const std::string& chat_name) const {
        auto it = meta_.names.find(chat_name);
        return it == meta_.names.end() ? nullptr : &it->second;
    }

    // A custom tool's arguments object {"input": "..."} -> the text; anything else stays as it is.
    static std::string custom_input(const std::string& arguments) {
        Json j;
        std::string err;
        if (json_parse(arguments, j, err) && j.type == Json::Obj) {
            const Json* in = j.get("input");
            if (in && in->type == Json::Str) return in->s;
        }
        return arguments;
    }

    // Moves the strings of `from` to the end of `to`; returns the moved ones.
    static std::vector<std::string> move_into(std::vector<std::string>& to, std::vector<std::string>& from) {
        std::vector<std::string> moved = std::move(from);
        from.clear();
        to.insert(to.end(), moved.begin(), moved.end());
        return moved;
    }

    // ---- frames
    std::string frame(const char* type, const std::string& fields) {
        std::string f = std::string("event: ") + type + "\ndata: {\"type\":\"" + type + "\",\"sequence_number\":" + std::to_string(seq_++);
        if (!fields.empty()) f += "," + fields;
        f += "}\n\n";
        return f;
    }
    // "item_id":..,"output_index":..
    std::string head(const Item& it) const { return "\"item_id\":" + q(it.id) + ",\"output_index\":" + std::to_string(index_of(it)); }
    size_t index_of(const Item& it) const { return static_cast<size_t>(&it - items_.data()); }

    // ---- items
    std::string item_json(const Item& it, bool full) const {
        const std::string head = "{\"id\":" + q(it.id) + ",\"type\":\"";
        switch (it.kind) {
            case Kind::Reasoning: {
                std::string s = head + "reasoning\",\"status\":" + q(it.status) + ",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":" + q(full ? it.text : std::string()) + "}]";
                if (lp_on_) s += ",\"logprobs\":" + json_list(full ? it.lps : std::vector<std::string>());
                if (meta_.encrypted_reasoning && it.status != "in_progress") {
                    const std::string payload = "{\"text\":" + q(it.text) + "}";
                    s += ",\"encrypted_content\":" + q("reasoning:" + base64_encode(reinterpret_cast<const uint8_t*>(payload.data()), payload.size()));
                }
                return s + "}";
            }
            case Kind::Message: {
                std::string s = head + "message\",\"status\":" + q(it.status) + ",\"role\":\"assistant\",\"content\":[";
                if (full) s += "{\"type\":\"output_text\",\"text\":" + q(it.text) + ",\"annotations\":[],\"logprobs\":" + json_list(it.lps) + "}";
                return s + "]}";
            }
            case Kind::Function:
            case Kind::Custom: {
                const bool custom = it.kind == Kind::Custom;
                std::string s = head + (custom ? "custom_tool_call" : "function_call") + "\",\"status\":" + q(it.status) + ",\"call_id\":" + q(it.call_id) + ",\"name\":" + q(it.name);
                if (!it.ns.empty()) s += ",\"namespace\":" + q(it.ns);
                s += std::string(",\"") + (custom ? "input" : "arguments") + "\":" + q(full ? it.text : std::string());
                if (lp_on_) s += ",\"logprobs\":" + json_list(full ? it.lps : std::vector<std::string>());
                return s + "}";
            }
        }
        return {};
    }

    std::string open(Kind kind, const std::string& call_id, const std::string& name, const std::string& ns, bool streamed) {
        Item it;
        it.kind = kind;
        it.id = ids_(kind == Kind::Reasoning ? "rs_" : kind == Kind::Message ? "msg_" : kind == Kind::Function ? "fc_" : "ctc_");
        it.call_id = call_id;
        it.name = name;
        it.ns = ns;
        it.streamed = streamed;
        if (is_call(kind)) it.call_pos = calls_opened_++;
        items_.push_back(std::move(it));
        open_ = static_cast<int>(items_.size()) - 1;
        const Item& added = items_[at()];
        std::string out = frame("response.output_item.added", "\"output_index\":" + std::to_string(at()) + ",\"item\":" + item_json(added, false));
        if (kind == Kind::Message)
            out += frame("response.content_part.added", head(added) + ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[],\"logprobs\":[]}");
        return out;
    }

    // Ends the open item with `status`; the frames come in the order the API defines. Nothing when no item is open.
    std::string close(const char* status) {
        if (open_ < 0) return {};
        Item& it = items_[at()];
        std::string out;
        if (it.kind == Kind::Custom && it.streamed) {
            it.text = custom_input(it.text);
            out += frame("response.custom_tool_call_input.delta", head(it) + ",\"delta\":" + q(it.text));
        }
        it.status = status;
        if (is_call(it.kind) && lp_on_) move_into(it.lps, pend_calls_[it.call_pos]);

        switch (it.kind) {
            case Kind::Message:
                if (!pend_.content.empty()) {
                    out += frame("response.output_text.delta", head(it) + ",\"content_index\":0,\"delta\":\"\",\"logprobs\":" + json_list(move_into(it.lps, pend_.content)));
                }
                out += frame("response.output_text.done", head(it) + ",\"content_index\":0,\"text\":" + q(it.text) + ",\"logprobs\":" + json_list(it.lps));
                out += frame("response.content_part.done", head(it) + ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":" + q(it.text) + ",\"annotations\":[],\"logprobs\":" +
                                                               json_list(it.lps) + "}");
                break;
            case Kind::Reasoning:
                if (!pend_.reasoning.empty()) {
                    out += frame("response.reasoning_text.delta", head(it) + ",\"content_index\":0,\"delta\":\"\",\"logprobs\":" + json_list(move_into(it.lps, pend_.reasoning)));
                }
                out += frame("response.reasoning_text.done", head(it) + ",\"content_index\":0,\"text\":" + q(it.text));
                break;
            case Kind::Function:
                out += frame("response.function_call_arguments.done", head(it) + ",\"name\":" + q(it.name) + ",\"arguments\":" + q(it.text));
                break;
            case Kind::Custom:
                out += frame("response.custom_tool_call_input.done", head(it) + ",\"input\":" + q(it.text));
                break;
        }
        out += frame("response.output_item.done", "\"output_index\":" + std::to_string(at()) + ",\"item\":" + item_json(it, true));
        open_ = -1;
        return out;
    }

    // What is still pending after every item is closed goes into the final object only.
    void settle_leftovers() {
        if (!lp_on_) return;
        auto last_of = [&](Kind k) -> Item* {
            for (size_t i = items_.size(); i-- > 0;)
                if (items_[i].kind == k) return &items_[i];
            return nullptr;
        };
        if (Item* m = last_of(Kind::Message)) move_into(m->lps, pend_.content);
        if (Item* r = last_of(Kind::Reasoning)) move_into(r->lps, pend_.reasoning);
        for (auto& kv : pend_calls_) {
            for (Item& it : items_)
                if (is_call(it.kind) && it.call_pos == kv.first) move_into(it.lps, kv.second);
        }
        pend_.content.clear();
        pend_.reasoning.clear();
        pend_calls_.clear();
    }

    // ---- the response object
    static std::string dump_or(const Json& v, const std::string& fallback) { return v.type == Json::Null ? fallback : json_dumps(v); }

    std::string response(const std::string& status) const {
        std::string out_items;
        for (size_t i = 0; i < items_.size(); ++i) {
            if (i) out_items += ',';
            out_items += item_json(items_[i], true);
        }
        std::string effort = "null", summary = "null";
        if (meta_.reasoning.type == Json::Obj) {
            if (const Json* e = meta_.reasoning.get("effort")) effort = json_dumps(*e);
            if (const Json* s = meta_.reasoning.get("summary")) summary = json_dumps(*s);
        }
        std::string r = "{\"id\":" + q(id_) + ",\"object\":\"response\",\"created_at\":" + std::to_string(created_) + ",\"status\":" + q(status) + ",\"background\":false,\"error\":" +
                        (failed_ ? "{\"code\":" + q(error_code_) + ",\"message\":" + q(error_message_) + "}" : std::string("null")) + ",\"incomplete_details\":" +
                        (status == "incomplete" && finish_length_ ? "{\"reason\":\"max_output_tokens\"}" : std::string("null")) + ",\"instructions\":" + dump_or(meta_.instructions, "null") +
                        ",\"max_output_tokens\":" + dump_or(meta_.max_output_tokens, "null") + ",\"model\":" + q(model_) + ",\"output\":[" + out_items + "],\"parallel_tool_calls\":" +
                        (meta_.parallel_tool_calls.type == Json::Bool ? json_dumps(meta_.parallel_tool_calls) : std::string("true")) + ",\"previous_response_id\":null,\"reasoning\":{\"effort\":" +
                        effort + ",\"summary\":" + summary + "},\"store\":false,\"temperature\":" + dump_or(meta_.temperature, "null") + ",\"text\":" +
                        (meta_.text.type == Json::Obj ? json_dumps(meta_.text) : std::string("{\"format\":{\"type\":\"text\"}}")) + ",\"tool_choice\":" + dump_or(meta_.tool_choice, "\"auto\"") +
                        ",\"tools\":" + dump_or(meta_.tools, "[]") + ",\"top_p\":" + dump_or(meta_.top_p, "null") + ",\"top_logprobs\":" + dump_or(meta_.top_logprobs, "null") +
                        ",\"truncation\":\"disabled\",\"usage\":" + (usage_.empty() ? std::string("null") : usage_) + ",\"user\":null,\"metadata\":" +
                        (meta_.metadata.type == Json::Obj ? json_dumps(meta_.metadata) : std::string("{}"));
        if (status == "completed") r += ",\"completed_at\":" + std::to_string(ended_ ? completed_at_ : now_seconds());
        if (ended_) r += ",\"timings\":" + timings_;
        return r + "}";
    }

    std::string id_, model_;
    int prompt_ = 0;
    ResponsesMeta meta_;
    IdMaker ids_;
    long long created_ = 0, completed_at_ = 0;
    bool lp_on_ = false;

    std::vector<Item> items_;
    int open_ = -1;
    int calls_opened_ = 0;
    int started_ = 0;           // calls begun by tool_start
    long long seq_ = 0;

    LogprobBuf pend_;                                          // content / reasoning entries not yet given to an item
    std::map<int, std::vector<std::string>> pend_calls_;       // by call position

    bool ended_ = false, failed_ = false, finish_length_ = false;
    std::string status_ = "completed", error_message_, error_code_, usage_, timings_;
};

}  // namespace

std::unique_ptr<DialectWriter> make_responses_writer(const std::string& id, const std::string& model, int prompt_tokens, const ResponsesMeta& meta, IdMaker ids,
                                                     long long created_at) {
    return std::make_unique<ResponsesWriter>(id, model, prompt_tokens, meta, std::move(ids), created_at);
}

}  // namespace bfuzed
