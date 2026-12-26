// /v1/chat/completions and /v1/completions: request validation, job creation, stream and non-stream responses.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>

#include "chat_format.hpp"
#include "logit_bias.hpp"
#include "serve/api.hpp"
#include "serve/timings.hpp"
#include "serve/documents.hpp"
#include "serve/api_json.hpp"
#include "serve/dialects.hpp"
#include "serve/grammar_guard.hpp"
#include "serve/grammar_request.hpp"
#include "serve/thinking_budget.hpp"
#include "util/json_out.hpp"

namespace bfuzed {
namespace {
const std::string kBetweenMessages = "\n\n";   // between the texts of two messages where an API has one text for the whole reply
constexpr int kMoment = 100;                   // milliseconds: so long the head of a stream waits for its first event at the most

struct Parsed {
    bool stream = false, include_usage = false;
    SamplingParams sp;
    bool seed_given = false;
    int max_new = 0;
    std::vector<std::string> stops;
    int logprob_top = -1;
    bool want_logprobs = false;
    bool think_prefilled = false;
    int n = 1;                     // choices
    bool one_call = false;         // parallel_tool_calls false where the model is free to call or not: no grammar counts the calls
    std::vector<int32_t> prompt;
};

std::string lower_case(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

ApiError bad(const std::string& msg, const std::string& param = {}, const std::string& code = {}) {
    ApiError e;
    e.message = msg;
    e.param = param;
    e.code = code;
    return e;
}

// The list-scoped samplers, the penalty window and the fields this engine refuses.
bool parse_extra_samplers(const Json& req, SamplingParams& sp, ApiError& e) {
    auto number = [&](const char* key, double lo, double hi, const char* what, float& out) -> bool {
        const Json* j = req.get(key);
        if (!json_present(j)) return true;
        double v = 0;
        if (!json_number(j, v) || !std::isfinite(v) || v < lo || v > hi) { e = bad(std::string("'") + key + "' must be " + what, key); return false; }
        out = static_cast<float>(v);
        return true;
    };
    if (!number("top_a", 0.0, 1.0, "a number from 0 to 1 (0 is off)", sp.top_a)) return false;
    if (!number("tfs", 0.0, 1.0, "a number from 0 to 1 (0 or 1 is off)", sp.tfs)) return false;
    if (!number("typical", 0.0, 1.0, "a number from 0 to 1 (0 or 1 is off)", sp.typical)) return false;
    if (!number("xtc_probability", 0.0, 1.0, "a number from 0 to 1 (0 is off)", sp.xtc_probability)) return false;
    if (!number("xtc_threshold", 0.0, 0.5, "a number from 0 to 0.5", sp.xtc_threshold)) return false;
    if (!number("dynatemp_min", 0.0, 1.0e6, "a number >= 0", sp.dynatemp_min)) return false;
    if (!number("dynatemp_max", 0.0, 1.0e6, "a number >= 0", sp.dynatemp_max)) return false;
    if (!number("dynatemp_exponent", 0.0, 1.0e6, "a number >= 0", sp.dynatemp_exponent)) return false;
    if (!number("smoothing_factor", 0.0, 1.0e6, "a number >= 0 (0 is off)", sp.smoothing_factor)) return false;
    if (!number("smoothing_curve", -1.0e6, 1.0e6, "a number", sp.smoothing_curve)) return false;
    if (const Json* j = req.get("penalty_last_n"); json_present(j)) {
        double v = 0;
        if (!json_number(j, v) || v != std::floor(v) || v < 0.0 || v > 4096.0) { e = bad("'penalty_last_n' must be a whole number from 0 to 4096", "penalty_last_n"); return false; }
        sp.penalty_last_n = static_cast<int>(v);
    }
    if (const Json* j = req.get("mirostat"); json_present(j)) {
        double v = 0;
        if (!json_number(j, v) || v < 0.0 || v > 2.0) { e = bad("'mirostat' must be 0, 1 or 2", "mirostat"); return false; }
        if (v > 0.0) { e = bad("'mirostat' is not supported: its state spans the whole reply, which the speculative decode windows cannot follow", "mirostat", "unsupported_parameter"); return false; }
    }
    if (const Json* j = req.get("relaxed_drafting"); json_present(j)) {
        double v = 0;
        const bool is_false = j->type == Json::Bool && !j->b;
        const bool is_true = j->type == Json::Bool && j->b;
        const bool is_number = json_number(j, v) && v >= 0.0 && v <= 1.0;
        if (!is_false && !is_true && !is_number) { e = bad("'relaxed_drafting' must be false or a number from 0 to 1", "relaxed_drafting"); return false; }
        if (is_true || (is_number && v != 0.0)) {
            e = bad("'relaxed_drafting' is not supported: a drafted reply is always the one the model would have written alone (send false or 0)", "relaxed_drafting", "unsupported_parameter");
            return false;
        }
    }
    for (const char* key : {"samplers_order", "sampler_order"}) {
        const Json* j = req.get(key);
        if (!json_present(j)) continue;
        // the default chain, by name or as koboldcpp's numbers (top_k 0, top_a 1, top_p 2, tfs 3, typical 4, temp 5, rep_pen 6)
        static const char* kNames[] = {"rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"};
        static const int kNumbers[] = {6, 0, 1, 3, 4, 2, 5};
        bool ok = j->type == Json::Arr && j->a.size() == 7;
        if (ok) {
            bool by_name = true, by_number = true;
            for (size_t i = 0; i < 7; ++i) {
                double v = 0;
                by_name = by_name && j->a[i].is_str() && j->a[i].s == kNames[i];
                by_number = by_number && json_number(&j->a[i], v) && v == kNumbers[i];
            }
            ok = by_name || by_number;
        }
        if (!ok) {
            e = bad(std::string("'") + key + "': only the default order is supported (rep_pen, top_k, top_a, tfs, typical, top_p, temp, or koboldcpp's [6, 0, 1, 3, 4, 2, 5]); the engine's chain is fixed", key,
                    "unsupported_parameter");
            return false;
        }
    }
    return true;
}

// The sampling fields of a request, those that the user can take out of the clients' hands (ServerOptions::client_sampling). A seed and token biases are none of them: they are always meant.
constexpr const char* kSamplingFields[] = {"temperature", "thinking_temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty", "penalty_last_n", "top_a", "tfs",
                                           "typical", "xtc_probability", "xtc_threshold", "dynatemp_min", "dynatemp_max", "dynatemp_exponent", "smoothing_factor", "smoothing_curve"};
bool is_sampling_field(std::string_view key) { return std::any_of(std::begin(kSamplingFields), std::end(kSamplingFields), [&](const char* f) { return key == f; }); }

// Fields shared by chat and completions. `reasons`: the reply thinks before it answers. Returns false with `e` set.
bool parse_common(const ServerOptions& o, const Json& sent, bool chat, Parsed& p, ApiError& e, bool reasons, int32_t think_close) {
    Json used;                                                // the request without what is not used of it
    if (!o.client_sampling) {
        used = sent;
        std::erase_if(used.o, [](const auto& field) { return is_sampling_field(field.first); });
    }
    const Json& req = o.client_sampling ? sent : used;
    double v = 0;
    if (const Json* nj = req.get("n"); json_present(nj)) {
        if (!json_number(nj, v) || v != std::floor(v) || v < 1.0) { e = bad("'n' must be a positive integer", "n"); return false; }
        if (v > o.slots) {
            e = bad("n = " + std::to_string(static_cast<long long>(std::min(v, 1.0e9))) + " is above the number of sequence slots of this server (" + std::to_string(o.slots) +
                    "); each choice runs in its own slot (start the server with a larger --parallel)", "n", "unsupported_parameter");
            return false;
        }
        p.n = static_cast<int>(v);
    }
    if (const Json* s = req.get("stream"); json_present(s)) {
        if (s->type != Json::Bool) { e = bad("'stream' must be a boolean", "stream"); return false; }
        p.stream = s->b;
    }
    if (const Json* so = req.get("stream_options"); json_present(so)) {
        if (so->type != Json::Obj) { e = bad("'stream_options' must be an object", "stream_options"); return false; }
        json_bool(so->get("include_usage"), p.include_usage);
    }
    // sampling
    SamplingParams sp = o.sampling(reasons);
    auto num = [&](const char* key, double& out) -> int {   // 0 absent, 1 ok, -1 invalid
        const Json* j = req.get(key);
        if (!json_present(j)) return 0;
        return json_number(j, out) ? 1 : -1;
    };
    struct F { const char* key; };
    int r;
    int temp_r = 0;
    if ((temp_r = num("temperature", v)) < 0) { e = bad("'temperature' must be a number", "temperature"); return false; } else if (temp_r) sp.temp = static_cast<float>(v);
    // thinking_temperature: the temperature of the reply's thinking block; `temperature` applies from the closing tag on, and a request that sets
    // the first without the second answers greedily. Only a reply that may think has a thinking phase, and none where the request turned the thinking off.
    if ((r = num("thinking_temperature", v)) < 0 || (r > 0 && !(v >= 0.0))) { e = bad("'thinking_temperature' must be a number >= 0", "thinking_temperature"); return false; }
    else if (r) {
        if (!temp_r) sp.temp = 0.0f;
        if (chat && p.think_prefilled && reasons && think_close >= 0) { sp.think_temp = static_cast<float>(v); sp.think_close = think_close; }
    }
    if ((r = num("top_p", v)) < 0) { e = bad("'top_p' must be a number", "top_p"); return false; } else if (r) sp.top_p = static_cast<float>(v);
    if ((r = num("top_k", v)) < 0) { e = bad("'top_k' must be a number", "top_k"); return false; } else if (r) sp.top_k = static_cast<int>(v);
    if ((r = num("min_p", v)) < 0) { e = bad("'min_p' must be a number", "min_p"); return false; } else if (r) sp.min_p = static_cast<float>(v);
    if ((r = num("presence_penalty", v)) < 0 || (r > 0 && !(v >= -2.0 && v <= 2.0))) { e = bad("'presence_penalty' must be a number from -2 to 2", "presence_penalty"); return false; }
    else if (r) sp.presence_penalty = static_cast<float>(v);
    if ((r = num("repetition_penalty", v)) < 0 || (r == 0 && (r = num("repeat_penalty", v)) < 0) || (r > 0 && !(v >= 0.0 && std::isfinite(v)))) { e = bad("'repetition_penalty' must be a number above 0 (1 is off)", "repetition_penalty"); return false; }
    else if (r) sp.repetition_penalty = v == 0.0 ? 1.0f : static_cast<float>(v);              // 0 is how some programs say off
    if ((r = num("frequency_penalty", v)) < 0 || (r > 0 && !(v >= -2.0 && v <= 2.0))) { e = bad("'frequency_penalty' must be a number from -2 to 2", "frequency_penalty"); return false; }
    else if (r) sp.frequency_penalty = static_cast<float>(v);
    if (sp.temp < 0.0f) { e = bad("'temperature' must be >= 0", "temperature"); return false; }
    if (!parse_extra_samplers(req, sp, e)) return false;
    if (sp.list_scoped() && (sp.top_k < 1 || sp.top_k > 64)) sp.top_k = 64;                   // these samplers work on a list: the longest there is
    sp.min_p = std::clamp(sp.min_p, 0.0f, 1.0f);
    if (const Json* lb = req.get("logit_bias"); json_present(lb)) {
        if (lb->type != Json::Obj) { e = bad("'logit_bias' must be an object mapping token ids to biases", "logit_bias"); return false; }
        LogitBiasList list;
        for (const auto& kv : lb->o) {
            const std::string& key = kv.first;
            if (key.empty() || key.size() > 10 || key.find_first_not_of("0123456789") != std::string::npos) {
                e = bad("logit_bias: '" + key + "' is not a token id (a non-negative whole number)", "logit_bias");
                return false;
            }
            double b = 0;
            if (!json_number(&kv.second, b)) { e = bad("logit_bias: the bias of token " + key + " must be a number from -100 to 100", "logit_bias"); return false; }
            const long long id = std::strtoll(key.c_str(), nullptr, 10);
            list.emplace_back(static_cast<int32_t>(std::min<long long>(id, o.dialect->vocab_size())), b < -1.0e6 ? -1.0e6f : (b > 1.0e6 ? 1.0e6f : static_cast<float>(b)));
        }
        std::string lerr;
        if (!logit_bias_finish(list, o.dialect->vocab_size(), lerr)) { e = bad(lerr, "logit_bias"); return false; }
        if (!list.empty()) sp.logit_bias = std::make_shared<const LogitBiasList>(std::move(list));
    }
    if (const Json* sd = req.get("seed"); json_present(sd)) {
        if (sd->type != Json::Num) { e = bad("'seed' must be an integer", "seed"); return false; }
        char* end = nullptr;
        errno = 0;
        const long long sv = std::strtoll(sd->s.c_str(), &end, 10);
        if (end == sd->s.c_str() || *end != '\0' || errno == ERANGE) {   // not a plain integer: a float or a value outside int64
            errno = 0;
            const unsigned long long uv = std::strtoull(sd->s.c_str(), &end, 10);
            if (end == sd->s.c_str() || *end != '\0' || errno == ERANGE || sd->s[0] == '-') { e = bad("'seed' must be an integer in the 64-bit range", "seed"); return false; }
            sp.seed = uv;
        } else {
            sp.seed = static_cast<uint64_t>(sv);
        }
        p.seed_given = true;
    }
    p.sp = sp;
    // stop
    if (const Json* st = req.get("stop"); json_present(st)) {
        auto add = [&](const Json& x) -> bool {
            if (!x.is_str() || x.s.empty() || x.s.size() > 256) { e = bad("each stop sequence must be a non-empty string of at most 256 bytes", "stop"); return false; }
            p.stops.push_back(x.s);
            return true;
        };
        if (st->type == Json::Arr) {
            if (st->a.size() > 4) { e = bad("at most 4 stop sequences are allowed", "stop"); return false; }
            for (const Json& x : st->a) if (!add(x)) return false;
        } else if (!add(*st)) {
            return false;
        }
    }
    // logprobs
    if (chat) {
        bool lp = false;
        if (const Json* l = req.get("logprobs"); json_present(l)) {
            if (l->type != Json::Bool) { e = bad("'logprobs' must be a boolean", "logprobs"); return false; }
            lp = l->b;
        }
        if (const Json* t = req.get("top_logprobs"); json_present(t)) {
            if (!lp) { e = bad("'top_logprobs' requires 'logprobs' to be true", "top_logprobs"); return false; }
            if (!json_number(t, v) || v < 0 || v > kMaxTopLogprobs) { e = bad("'top_logprobs' must be an integer in [0, 20]", "top_logprobs"); return false; }
            p.logprob_top = static_cast<int>(v);
        } else if (lp) {
            p.logprob_top = 0;
        }
    } else if (const Json* l = req.get("logprobs"); json_present(l)) {
        if (!json_number(l, v) || v < 0 || v > kMaxTopLogprobs) { e = bad("'logprobs' must be an integer in [0, 20]", "logprobs"); return false; }
        p.logprob_top = static_cast<int>(v);
    }
    p.want_logprobs = p.logprob_top >= 0;
    if (p.want_logprobs && !o.logprobs) { e = bad("logprobs are not available on this server", chat ? "logprobs" : "logprobs", "unsupported_parameter"); return false; }
    return true;
}

std::string usage_json(const EndInfo& u) {
    return "{\"prompt_tokens\":" + std::to_string(u.prompt_tokens) + ",\"completion_tokens\":" + std::to_string(u.completion_tokens) +
           ",\"total_tokens\":" + std::to_string(u.prompt_tokens + u.completion_tokens) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(u.cached_tokens) +
           "},\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(u.reasoning_tokens) + "}}";
}

std::string token_json(const BpeTokenizer& tok, int32_t id, float lp) {
    const std::string raw = tok.decode_token(id);
    std::string s = "{\"token\":" + json_quote(sanitize_utf8(raw)) + ",\"logprob\":" + fmt_float(lp) + ",\"bytes\":[";
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(static_cast<unsigned>(static_cast<unsigned char>(raw[i])));
    }
    return s + "]";
}

std::string entry_json(const BpeTokenizer& tok, const LogprobEntry& en) {
    std::string s = token_json(tok, en.id, en.logprob) + ",\"top_logprobs\":[";
    for (size_t i = 0; i < en.top.size(); ++i) {
        if (i) s += ",";
        s += token_json(tok, en.top[i].first, en.top[i].second) + "}";
    }
    return s + "]}";
}

// OpenAI chat logprobs object from collected entries (the answer's tokens; the thinking's go to reasoning_content, each tool call's to tool_calls).
std::string chat_logprobs_json(const BpeTokenizer& tok, const std::vector<LogprobEntry>& lps) {
    LogprobBuf b;
    for (const auto& en : lps) b.add(en.channel, en.call, entry_json(tok, en));
    return logprobs_object(b, true);
}

// Legacy completions logprobs object.
std::string completion_logprobs_json(const BpeTokenizer& tok, const std::vector<LogprobEntry>& lps, size_t& text_offset) {
    std::string tokens, tlp, top, offs;
    for (size_t i = 0; i < lps.size(); ++i) {
        const auto& en = lps[i];
        const std::string t = sanitize_utf8(tok.decode_token(en.id));
        if (i) { tokens += ","; tlp += ","; top += ","; offs += ","; }
        tokens += json_quote(t);
        tlp += fmt_float(en.logprob);
        offs += std::to_string(text_offset);
        text_offset += tok.decode_token(en.id).size();
        top += "{";
        for (size_t k = 0; k < en.top.size(); ++k) {
            if (k) top += ",";
            top += json_quote(sanitize_utf8(tok.decode_token(en.top[k].first))) + ":" + fmt_float(en.top[k].second);
        }
        top += "}";
    }
    return "{\"tokens\":[" + tokens + "],\"token_logprobs\":[" + tlp + "],\"top_logprobs\":[" + top + "],\"text_offset\":[" + offs + "]}";
}

// The calls from `first` on (the earlier ones were streamed); `ids` is indexed like `calls`.
std::string tool_calls_json(const std::vector<ParsedToolCall>& calls, const std::vector<std::string>& ids, bool with_index, size_t first = 0) {
    std::string s = "[";
    for (size_t k = first; k < calls.size(); ++k) {
        if (k > first) s += ",";
        s += "{";
        if (with_index) s += "\"index\":" + std::to_string(k) + ",";
        s += "\"id\":" + json_quote(ids[k]) + ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(calls[k].name) + ",\"arguments\":" +
             json_quote(calls[k].arguments_json) + "}}";
    }
    return s + "]";
}

// What a request runs with, for whoever opens it in the list of requests: the values that shape a reply, by the names of the options, each with a word when the client brought it.
std::string ran_with(const Json& req, bool client_sampling, const Parsed& p, const std::string& effort, bool effort_sent, int budget, bool budget_sent, bool limited) {
    bool ignored = false;                                     // the last one asked for was sent, and is not used
    const auto sent = [&](std::initializer_list<const char*> fields) {
        const char* const* const f = std::find_if(fields.begin(), fields.end(), [&](const char* x) { return json_present(req.get(x)); });
        ignored = f != fields.end() && !client_sampling && is_sampling_field(*f);
        return f != fields.end();
    };
    JsonObject o;
    const auto add = [&](const char* option, const auto& value, bool client) {
        JsonObject v;
        v("value", value);
        if (client) v("by", ignored ? "ignored" : "client");
        o(option, v);
        ignored = false;
    };
    // those that are off are named only when the client has sent them
    const auto extra = [&](const char* option, const char* field, float value, float off) {
        const bool client = sent({field});
        if (value != off || client) add(option, value, client);
    };
    const SamplingParams &s = p.sp, off;
    if (!effort.empty()) add("reasoning-effort", effort, effort_sent);
    if (budget > 0) add("reasoning-budget-tokens", budget, budget_sent);
    add("temp", s.temp, sent({"temperature"}));
    if (s.think_temp >= 0.0f) add("thinking-temperature", s.think_temp, true);
    if (s.temp > 0.0f || s.think_temp > 0.0f) {
        add("top-p", s.top_p, sent({"top_p"}));
        add("top-k", s.top_k, sent({"top_k"}));
        extra("min-p", "min_p", s.min_p, off.min_p);
        extra("top-a", "top_a", s.top_a, off.top_a);
        extra("tfs", "tfs", s.tfs, off.tfs);
        extra("typical", "typical", s.typical, off.typical);
        extra("xtc-probability", "xtc_probability", s.xtc_probability, off.xtc_probability);
        extra("dynatemp-min", "dynatemp_min", s.dynatemp_min, off.dynatemp_min);
        extra("dynatemp-max", "dynatemp_max", s.dynatemp_max, off.dynatemp_max);
        extra("smoothing-factor", "smoothing_factor", s.smoothing_factor, off.smoothing_factor);
    }
    extra("presence-penalty", "presence_penalty", s.presence_penalty, off.presence_penalty);
    extra("frequency-penalty", "frequency_penalty", s.frequency_penalty, off.frequency_penalty);
    extra("repetition-penalty", "repetition_penalty", s.repetition_penalty, off.repetition_penalty);
    if (limited) add("max-tokens", p.max_new, sent({"max_completion_tokens", "max_tokens"}));
    if (p.seed_given) add("seed", s.seed, true);
    return o.str();
}

// The events of a request in runs that go out as one piece: the thinking, then the answer, then calls. A model that answers in several messages comes back to an earlier kind; a run then
// ends in front of it (`ordered`), so that a client gets everything in the order the model wrote it.
class EventRuns {
public:
    EventRuns(EventChannel& ch, int choices, bool ordered) : ch_(ch), kind_(static_cast<size_t>(choices), 0), ordered_(ordered) {}
    bool look(int timeout_ms) {                               // whether there is something, without taking it
        Event ev;
        if (!held_ && ch_.pop(ev, timeout_ms)) held_ = std::move(ev);
        return held_.has_value();
    }
    bool first(Event& ev, int timeout_ms) {
        std::fill(kind_.begin(), kind_.end(), 0);
        if (held_) { ev = std::move(*held_); held_.reset(); }
        else if (!ch_.pop(ev, timeout_ms)) return false;
        kind_of(ev) = kind(ev);
        return true;
    }
    bool more(Event& ev) {
        if (!ch_.pop(ev, 0)) return false;
        if (ordered_ && (ev.type == Event::Break || kind(ev) < kind_of(ev))) { held_ = std::move(ev); return false; }
        kind_of(ev) = kind(ev);
        return true;
    }

private:
    int& kind_of(const Event& ev) { return kind_[static_cast<size_t>(ev.choice)]; }
    int kind(const Event& ev) {
        if (ev.type == Event::Text || ev.type == Event::Break) return ev.reasoning ? 0 : 1;
        return ev.type == Event::ToolStart || ev.type == Event::ToolArgs ? 2 : kind_of(ev);
    }
    EventChannel& ch_;
    std::vector<int> kind_;
    std::optional<Event> held_;
    bool ordered_;
};

}  // namespace

void ApiHandler::handle_generation(const HttpRequest& req, Conn& c, Dialect dialect) {
    const uint64_t came = book_.calls();             // to be read before anything that takes time
    const ServerOptions opt = options_for(req);      // as they are now: they may change while this request runs
    const bool chat = dialect != Dialect::Completions;
    const std::string route = dialect == Dialect::Chat ? "/v1/chat/completions" : dialect == Dialect::Completions ? "/v1/completions" :
                              dialect == Dialect::Responses ? "/v1/responses" : dialect == Dialect::Messages ? "/v1/messages" : "/v1/messages/count_tokens";
    RequestBook::Arrival about;                      // for the book of requests
    about.number = number_of(req);
    about.api = dialect == Dialect::Chat ? "chat" : dialect == Dialect::Responses ? "responses" : dialect == Dialect::Completions ? "completions" : "messages";
    auto fail = [&](const ApiError& e, const std::string& extra = {}) {
        send_error(c, req, e, extra);
        metrics_.count_request(route, e.status);
        if (dialect != Dialect::CountTokens) book_.refused(about, e.status == 500 ? "failed" : "refused", e.code, e.message, e.status);
    };
    if (req.body.size() > opt.max_body) { fail(bad("Request body too large.", {}, "request_too_large")); return; }
    Json jreq;
    std::string perr;
    if (!json_parse(req.body, jreq, perr) || jreq.type != Json::Obj) {
        fail(bad("Request body must be a JSON object" + (perr.empty() ? std::string() : ": " + perr)));
        return;
    }
    Parsed p;
    ApiError e;
    // Responses and Messages requests become the chat request the rest of this function handles
    ResponsesMeta rmeta;
    if (dialect == Dialect::Responses || dialect == Dialect::Messages || dialect == Dialect::CountTokens) {
        Json translated;
        const bool ok = dialect == Dialect::Responses ? responses_to_chat(jreq, translated, rmeta, e, lang_) : messages_to_chat(jreq, translated, dialect == Dialect::Messages, e, lang_);
        if (!ok) { fail(e); return; }
        jreq = std::move(translated);
    }
    std::vector<ChatMsg> cmsgs;
    const Json* ctools = nullptr;
    ChatOptions copts;
    std::string effort;
    bool effort_sent = false;
    BudgetFields budget_fields;
    grammar::GrammarSpec gspec;
    if (chat) {
        const Json* msgs = jreq.get("messages");
        if (!msgs || msgs->type != Json::Arr || msgs->a.empty()) { fail(bad("'messages' must be a non-empty array", "messages")); return; }
        if (opt.documents) {   // documents become text and picture parts before the messages are read
            for (auto& kv : jreq.o)
                if (kv.first == "messages" && !opt.documents->expand(kv.second, media_origin(req.peer, req.headers, opt.documents->policy()), perr)) {
                    fail(bad(perr, "messages", "invalid_document"));
                    return;
                }
        }
        if (!chat_request_from_json(jreq, cmsgs, ctools, copts, perr)) { fail(bad(perr, "messages")); return; }
        if (!read_budget_fields(jreq, budget_fields, perr)) { fail(bad(perr, "reasoning_budget_tokens")); return; }
        if (const Json* rb = jreq.get("reasoning_budget"); rb && rb->type == Json::Num && std::strtod(rb->s.c_str(), nullptr) == 0.0) {   // llama.cpp: 0 turns thinking off, from any field
            copts.enable_thinking = 0;
            copts.reasoning_effort = "off";
        }
        effort_sent = copts.enable_thinking >= 0 || !copts.reasoning_effort.empty();
        if (!effort_sent) copts.reasoning_effort = opt.effort;
        // every client has its own words ("minimal", "medium", "max"): the nearest that this model knows
        if (const std::string level = lang_.effort_level(lower_case(copts.reasoning_effort)); !level.empty()) copts.reasoning_effort = level;
        if (copts.enable_thinking == 0 || copts.reasoning_effort == "off") copts.enable_thinking = 0, copts.reasoning_effort = "off";         // whoever turns it off means it, whatever stands beside it
        if (!lang_.resolve_effort(copts, effort, perr)) { fail(bad(perr, "reasoning_effort")); return; }
        p.think_prefilled = lang_.thinks(effort);
        if (!opt.system.empty() && std::none_of(cmsgs.begin(), cmsgs.end(), [](const ChatMsg& m) { return m.role == "system"; })) {
            ChatMsg m;
            m.role = "system", m.content_parts = {opt.system}, m.has_content = true;
            cmsgs.insert(cmsgs.begin(), std::move(m));
        }
        // structured output: response_format and tool_choice become a grammar the engine enforces
        const Json* rf = jreq.get("response_format");
        if (const Json* js = rf ? rf->get("json_schema") : nullptr; js && rf->get("type") && rf->get("type")->s == "json_schema") copts.answer_schema = js->get("schema");
        const Json* tc = jreq.get("tool_choice");
        bool parallel = true;
        json_bool(jreq.get("parallel_tool_calls"), parallel);
        const bool tools_off = tc && tc->is_str() && tc->s == "none";
        if (tools_off) ctools = nullptr;
        if (json_present(rf) || (json_present(tc) && !tools_off && !(tc->is_str() && tc->s == "auto"))) {
            gspec = grammar::grammar_for_request(json_present(rf) ? rf : nullptr, ctools, json_present(tc) ? tc : nullptr, parallel);
            if (!gspec.error.empty()) { fail(bad(gspec.error, json_present(rf) ? "response_format" : "tool_choice")); return; }
        } else if (opt.lazy_tool_grammar && ctools && !tools_off) {
            gspec = grammar::grammar_for_request(nullptr, ctools, nullptr, parallel);
            if (!gspec.error.empty()) { fail(bad(gspec.error, "tools")); return; }
        }
        if (gspec.kind == grammar::GrammarKind::tools_auto && !opt.lazy_tool_grammar) gspec = grammar::GrammarSpec{};
        p.one_call = ctools && !parallel && gspec.kind == grammar::GrammarKind::none;
    }
    // `grammar` (llama.cpp): a GBNF string the output must follow. It is its own constraint: not with response_format, tools or tool_choice.
    std::string grammar_param = chat ? "response_format" : "grammar";
    if (const Json* gj = jreq.get("grammar"); json_present(gj)) {
        if (!gj->is_str() || gj->s.find_first_not_of(" \t\r\n") == std::string::npos) { fail(bad("'grammar' must be a non-empty GBNF string", "grammar")); return; }
        const Json* rf = jreq.get("response_format");
        const bool rf_set = json_present(rf) && !(rf->type == Json::Obj && rf->get("type") && rf->get("type")->is_str() && rf->get("type")->s == "text");
        if (gspec.kind != grammar::GrammarKind::none || ctools || rf_set) {
            fail(bad("'grammar' cannot be combined with response_format, tools or tool_choice", "grammar", "invalid_value"));
            return;
        }
        gspec = grammar::grammar_for_gbnf(gj->s, chat);
        if (!gspec.error.empty()) { fail(bad(gspec.error, "grammar")); return; }
        grammar_param = "grammar";
    } else {
        grammar_param = chat ? "response_format" : "grammar";
    }
    // (a text to go on with, without a chat around it, is drawn as a reply of the usual kind)
    if (!parse_common(opt, jreq, chat, p, e, (chat ? effort : opt.effort) != "off", think_close_)) { fail(e); return; }
    if (p.n > 1 && (dialect == Dialect::Responses || dialect == Dialect::Messages)) {
        fail(bad("this API has no choices: n must be 1 (use /v1/chat/completions for n > 1)", "n", "unsupported_parameter"));
        return;
    }

    // prompt
    MediaService::Prepared media_prep;
    std::vector<MediaRun> media_runs;
    if (chat) {
        // pictures and videos: read and prepared here (the connection thread), encoded later by the engine when the prefill reaches them
        std::vector<MediaRef> order;
        if (!lang_.prompt_media(cmsgs, ctools, copts, order, perr)) { fail(bad(perr, "messages", "invalid_media")); return; }
        MediaService::Prepared& prep = media_prep;
        std::vector<MediaRun>& runs = media_runs;
        if (!order.empty()) {
            if (!opt.vision) {
                const bool video = std::any_of(order.begin(), order.end(), [](const MediaRef& r) { return r.kind == MediaRef::Video; });
                fail(bad(std::string("Vision is off, so ") + (video ? "videos" : "images") + " cannot be read. It is turned on in BFuzed under Settings, Vision and documents (--vision dynamic).", "messages", "vision_off"));
                return;
            }
            MediaError me;
            if (!opt.vision->prepare(order, media_origin(req.peer, req.headers, opt.vision->policy()), prep, me)) {
                ApiError ae = bad(me.message, "messages", me.code);
                ae.status = me.status;
                fail(ae);
                return;
            }
        }
        if (!lang_.build_prompt(tok_, cmsgs, ctools, copts, p.prompt, perr, order.empty() ? nullptr : &prep.layout, &runs)) { fail(bad(perr, "messages")); return; }
        if (!order.empty()) {
            const auto probe = opt.vision->make_prompt(prep, runs);
            if (!probe->check(p.prompt, lang_.media_pads(), perr)) { fail(bad(perr, "messages", "invalid_media")); return; }
        }
    } else {
        const Json* pr = jreq.get("prompt");
        if (!pr) { fail(bad("'prompt' is required", "prompt")); return; }
        const Json* one = pr;
        if (pr->type == Json::Arr && pr->a.size() == 1 && (pr->a[0].is_str() || pr->a[0].type == Json::Arr)) one = &pr->a[0];
        else if (pr->type == Json::Arr && pr->a.size() > 1 && !(pr->a[0].type == Json::Num)) { fail(bad("only one prompt per request is supported", "prompt")); return; }
        if (one->is_str()) {
            p.prompt = lang_.raw_prompt(tok_, one->s);
        } else if (one->type == Json::Arr) {
            for (const Json& x : one->a) {
                double v;
                if (!json_number(&x, v) || v < 0 || v >= lang_.vocab_size()) { fail(bad("'prompt' token ids must be integers in range", "prompt")); return; }
                p.prompt.push_back(static_cast<int32_t>(v));
            }
        } else {
            fail(bad("'prompt' must be a string or an array of token ids", "prompt"));
            return;
        }
        if (const Json* sf = jreq.get("suffix"); json_present(sf)) {
            if (!sf->is_str()) { fail(bad("'suffix' must be a string", "suffix")); return; }
            std::vector<int32_t> ids;
            if (!lang_.infill_prompt(tok_, p.prompt, sf->s, ids)) { fail(bad("this model cannot fill in text before a suffix", "suffix", "unsupported_parameter")); return; }
            p.prompt = std::move(ids);
        }
        bool echo = false;
        if (json_bool(jreq.get("echo"), echo) && echo) { fail(bad("echo is not supported", "echo", "unsupported_parameter")); return; }
    }
    if (p.prompt.empty()) { fail(bad("the prompt is empty")); return; }
    const int n_prompt = about.prompt = static_cast<int>(p.prompt.size());
    if (dialect == Dialect::CountTokens) {
        send_json(c, req, 200, "{\"input_tokens\":" + std::to_string(n_prompt) + "}");
        metrics_.count_request(route, 200);
        return;
    }
    if (n_prompt + 1 > opt.max_seq) {
        fail(bad("This model's maximum context length is " + std::to_string(opt.max_seq) + " tokens. However, your request resulted in " +
                 std::to_string(n_prompt) + " tokens.", chat ? "messages" : "prompt", "context_length_exceeded"));
        return;
    }
    const int room = opt.max_seq - n_prompt - 1;
    int want = chat ? (opt.default_max_tokens > 0 ? opt.default_max_tokens : room) : (opt.default_max_tokens > 0 ? opt.default_max_tokens : 16);
    bool limited = !chat || opt.default_max_tokens > 0;
    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        const Json* mt = jreq.get(key);
        if (!json_present(mt)) continue;
        double v;
        if (!json_number(mt, v) || v < 0) { fail(bad(std::string("'") + key + "' must be a non-negative integer", key)); return; }
        want = static_cast<int>(std::min(v, 2.0e9));
        limited = true;
        break;
    }
    p.max_new = std::min(want, room);
    about.to_the_end = want >= room;
    // The thinking budget: the request's field (else the server's default) limited by the answer room of the cap. The guard of a thinking request enforces it.
    const bool thinks = chat && p.think_prefilled && think_close_ >= 0;
    const int wrap_cost = static_cast<int>(wrap_up_.size());
    BudgetConfig bcfg;
    if (thinks) {
        bcfg.budget = thinking_budget(budget_fields, opt.reasoning_budget_tokens, opt.answer_room, p.max_new, wrap_cost);
        bcfg.max_new = p.max_new;
        bcfg.think_close = think_close_;
        bcfg.wrap_up = wrap_up_;
        bcfg.wrap_up_fits = wrap_up_fits(opt.answer_room, p.max_new, wrap_cost);
        bcfg.piece = [this](int32_t id) { return tok_.decode_token(id); };
        bcfg.dialect = &lang_;
        bcfg.tok = &tok_;
        bcfg.close = lang_.close_thinking(tok_, false);
        if (lang_.thinks_again()) bcfg.close_again = lang_.close_thinking(tok_, true);
    }

    if (!p.seed_given) p.sp.seed = next_seed(opt);
    const uint64_t base_seed = p.sp.seed;
    const std::string id = new_id(dialect == Dialect::Responses ? "resp_" : dialect == Dialect::Messages ? "msg_" : chat ? "chatcmpl-" : "cmpl-");
    about.id = id;
    about.choices = p.n;
    if (about.number) about.ran = ran_with(jreq, opt.client_sampling, p, effort, effort_sent, budget_fields.given || opt.reasoning_budget_tokens > 0 ? bcfg.budget : 0, budget_fields.given, limited);
    std::unique_ptr<DialectWriter> writer;
    if (dialect == Dialect::Responses) writer = make_responses_writer(id, opt.model_id, n_prompt, rmeta, [this](const char* pfx) { return new_id(pfx); });
    else if (dialect == Dialect::Messages) writer = make_messages_writer(id, opt.model_id, n_prompt, [this](const char* pfx) { return new_id(pfx); });
    if (writer) writer->set_logprobs(p.want_logprobs);
    const long long created = static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    const std::string fp = "fp_" + opt.version;
    const std::string head = "\"id\":" + json_quote(id) + ",\"object\":\"" + (chat ? "chat.completion.chunk" : "text_completion") + "\",\"created\":" +
                             std::to_string(created) + ",\"model\":" + json_quote(opt.model_id);
    const std::string seed_hdr = "X-Seed: " + std::to_string(base_seed) + "\r\nX-Request-Id: " + id + "\r\n";
    const int n = p.n;

    EndInfo zero_end;
    zero_end.prompt_tokens = n_prompt;
    zero_end.finish_reason = "length";

    // chunk / body builders
    auto chunk_chat = [&](int ci, const std::string& delta, const std::string& finish, const std::string& logprobs, const std::string& tail = {}) {
        return "data: {" + head + ",\"system_fingerprint\":" + json_quote(fp) + ",\"choices\":[{\"index\":" + std::to_string(ci) + ",\"delta\":" + delta + ",\"logprobs\":" +
               (logprobs.empty() ? "null" : logprobs) + ",\"finish_reason\":" + (finish.empty() ? "null" : json_quote(finish)) + "}]" + tail + "}\n\n";
    };
    auto chunk_text = [&](int ci, const std::string& text, const std::string& finish, const std::string& logprobs, const std::string& tail = {}) {
        return "data: {" + head + ",\"choices\":[{\"text\":" + json_quote(text) + ",\"index\":" + std::to_string(ci) + ",\"logprobs\":" + (logprobs.empty() ? "null" : logprobs) +
               ",\"finish_reason\":" + (finish.empty() ? "null" : json_quote(finish)) + "}]" + tail + "}\n\n";
    };

    if (p.max_new <= 0 && writer) {   // nothing may be generated: answer without the engine
        if (p.stream) {
            std::string r = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + cors_lines(req) + seed_hdr + "Connection: close\r\n\r\n";
            r += writer->stream_head() + writer->end(zero_end, {});
            c.send(r);
        } else {
            writer->end(zero_end, {});
            send_json(c, req, 200, writer->body(), seed_hdr);
        }
        metrics_.count_request(route, 200);
        return;
    }
    if (p.max_new <= 0) {   // nothing may be generated: answer without the engine
        EndInfo total = zero_end;
        if (p.stream) {
            std::string r = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + cors_lines(req) + seed_hdr + "Connection: close\r\n\r\n";
            for (int ci = 0; ci < n; ++ci) {
                const std::string tail = ci + 1 == n && !p.include_usage ? ",\"timings\":" + timings_json(total) : std::string();
                if (chat) r += chunk_chat(ci, "{\"role\":\"assistant\",\"content\":\"\"}", "", "") + chunk_chat(ci, "{}", "length", "", tail);
                else r += chunk_text(ci, "", "length", "", tail);
            }
            if (p.include_usage) r += "data: {" + head + ",\"choices\":[],\"usage\":" + usage_json(total) + ",\"timings\":" + timings_json(total) + "}\n\n";
            r += "data: [DONE]\n\n";
            c.send(r);
        } else {
            std::string b = std::string("{\"id\":") + json_quote(id) + ",\"object\":\"" + (chat ? "chat.completion" : "text_completion") + "\",\"created\":" + std::to_string(created) +
                            ",\"model\":" + json_quote(opt.model_id) + ",\"choices\":[";
            for (int ci = 0; ci < n; ++ci)
                b += std::string(ci ? "," : "") + "{\"index\":" + std::to_string(ci) + "," +
                     (chat ? "\"message\":{\"role\":\"assistant\",\"content\":\"\"}" : "\"text\":\"\"") + ",\"logprobs\":null,\"finish_reason\":\"length\"}";
            b += "],\"usage\":" + usage_json(total) + ",\"timings\":" + timings_json(total) + "}";
            send_json(c, req, 200, b, seed_hdr);
        }
        metrics_.count_request(route, 200);
        return;
    }

    // The jobs: one per choice, all with the same prompt; choice i samples with choice_seed(seed, i). They share one event channel.
    std::vector<std::shared_ptr<Job>> jobs;
    struct Told {                                             // in the book of requests; out of it again when the request is turned away after all
        RequestBook& book;
        std::shared_ptr<RequestBook::Card> card;
        bool queued = false;
        ~Told() { if (!queued) book.withdraw(card); }
    } told{book_, book_.arrive(about)};
    auto ch = std::make_shared<EventChannel>();
    grammar::PackVocab pv;
    if (gspec.kind != grammar::GrammarKind::none) {
        std::string verr;
        if (!shared_grammar_vocab(tok_, static_cast<size_t>(lang_.vocab_size()), lang_.stop_ids(), pv, verr)) {
            ApiError se;
            se.status = 500;
            se.type = "server_error";
            se.message = "grammar vocabulary: " + verr;
            fail(se);
            return;
        }
    }
    for (int ci = 0; ci < n; ++ci) {
        auto job = std::make_shared<Job>();
        std::unique_ptr<TokenGuard> constraint;
        if (gspec.kind != grammar::GrammarKind::none) {
            std::string verr;
            auto g = std::make_unique<GrammarTokenGuard>(pv);
            if (!g->begin(gspec.compiled(), p.prompt, verr)) { fail(bad(verr, grammar_param)); return; }
            constraint = std::move(g);
            job->grammar = true;
            ++metrics_.grammar_requests;
        }
        job->think = std::make_shared<ThinkControl>();
        if (thinks) job->guard = std::make_unique<BudgetGuard>(std::move(constraint), bcfg, job->think.get());
        else job->guard = std::move(constraint);
        job->events = ch;
        job->stop_ids = lang_.stop_ids();
        AssemblerOptions ao;
        ao.tok = &tok_;
        ao.dialect = &lang_;
        ao.think_prefilled = chat && p.think_prefilled;
        ao.split_reasoning = chat;
        ao.parse_tools = chat;
        ao.stream_calls = p.stream;
        ao.hide_thinking = effort == "off";
        ao.stops = p.stops;
        ao.one_call = p.one_call;
        ao.cancel = &job->cancel;
        ao.card = told.card;
        ao.tool_kinds = tool_param_kinds(ctools);
        job->assembler = std::make_unique<ResponseAssembler>(ao, [ch, ci](Event&& ev) { ev.choice = ci; ch->push(std::move(ev)); });
        job->gen.id = counter_.fetch_add(1);
        job->numbered = about.number != 0;
        job->gen.prompt = p.prompt;
        if (!media_runs.empty()) job->gen.media = opt.vision->make_prompt(media_prep, media_runs);   // every choice encodes (and caches) its own view of the same pictures
        job->gen.sampling = p.sp;
        job->gen.sampling.seed = choice_seed(base_seed, ci);
        job->gen.max_new = p.max_new;
        job->gen.stop_ids = job->stop_ids.data();
        job->gen.n_stop = static_cast<int>(job->stop_ids.size());
        job->gen.logprob_top = p.logprob_top;
        job->gen.sink = job->assembler.get();
        job->gen.guard = job->guard.get();
        job->gen.cancel = &job->cancel;
        jobs.push_back(std::move(job));
    }
    // answer now finds the request by its response id (and the client's own id) from here on
    std::vector<std::shared_ptr<ThinkControl>> think_controls;
    for (const auto& j : jobs) think_controls.push_back(j->think);
    struct LiveScope {
        LiveRequests& live;
        std::shared_ptr<LiveRequests::Entry> entry;
        ~LiveScope() { live.close(entry); }
    } live_scope{live_, live_.open(id, req.header("x-client-request-id"), about.number, std::move(think_controls))};
    book_.set_jobs(told.card, jobs, came);
    told.queued = queue_.try_push_all(jobs);
    if (!told.queued) {
        ApiError q;
        q.status = 503;
        q.type = "server_overloaded";
        q.code = "queue_full";
        q.message = std::to_string(opt.queue_max) + (opt.queue_max == 1 ? " request is" : " requests are") + " queued already.";
        fail(q, "Retry-After: 1\r\n");
        return;
    }
    auto cancel_all = [&] { for (auto& j : jobs) j->cancel = true; };
    // The client may close its connection at any moment: then the engine stops at its next step, and this thread hears of it where it waits for tokens.
    struct Watch {
        Conn& conn;
        ~Watch() { conn.on_gone({}); }
    } watch{c};
    c.on_gone([&] {
        told.card->left();
        cancel_all();
        ch->close();
    });
    const bool job_numbered = about.number != 0;
    const auto client_left = [&](int code) {
        told.card->left();
        cancel_all();
        metrics_.count_request(route, code);
    };
    // While nothing comes a stream gets a sign of life now and then, so that nobody on the way thinks the connection is dead.
    const std::chrono::milliseconds breath(opt.keepalive_s * 1000);
    auto last_io = std::chrono::steady_clock::now();
    const auto until_breath = [&] { return static_cast<int>(std::max<long long>(1, std::chrono::duration_cast<std::chrono::milliseconds>(last_io + breath - std::chrono::steady_clock::now()).count())); };
    const auto breathe = [&](const std::string& sign) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_io < breath) return true;
        last_io = now;
        return c.send(sign);
    };
    EventRuns events(*ch, n, lang_.thinks_again());
    // The head of a stream says nothing yet. It goes out with the first event, or after a moment: until then the engine can still find that it is not able to do anything for this request, and another one gets it.
    std::string held;
    const auto hold = [&](std::string head) {
        held = std::move(head);
        return !events.look(kMoment) && !ch->closed() ? c.send(std::exchange(held, {})) : true;
    };
    const auto send = [&](const std::string& s) {
        last_io = std::chrono::steady_clock::now();
        return c.send(held.empty() ? s : std::exchange(held, {}) + s);
    };
    const auto error_of = [](const Event& ev) {
        ApiError e;
        e.status = ev.status, e.type = "server_error", e.code = ev.code, e.message = ev.text;
        return e;
    };
    // The engine gives the request back as it came: the server in front asks the next one, because this one ends without a word.
    const auto given_back = [&](const Event& ev) { return ev.type == Event::Error && ev.again && job_numbered && (held.empty() == !p.stream); };

    const std::string route_ok = route;
    auto lp_chat = [&](const std::vector<LogprobEntry>& v) { return v.empty() ? std::string() : chat_logprobs_json(tok_, v); };
    std::vector<size_t> text_offset(static_cast<size_t>(n), 0);
    std::vector<EndInfo> ends(static_cast<size_t>(n));
    int n_ended = 0;
    // usage of the whole request: the prompt once, the completions summed
    auto total_usage = [&] {
        EndInfo t = ends[0];
        t.cached_tokens = ends[0].cached_tokens;
        t.completion_tokens = 0;
        t.reasoning_tokens = 0;
        t.prompt_ms = 0.0;
        t.predicted_ms = 0.0;
        for (const EndInfo& e : ends) {
            t.prompt_ms = std::max(t.prompt_ms, e.prompt_ms);
            t.predicted_ms = std::max(t.predicted_ms, e.predicted_ms);
            t.completion_tokens += e.completion_tokens;
            t.reasoning_tokens += e.reasoning_tokens;
            t.cached_tokens = std::min(t.cached_tokens, e.cached_tokens);
        }
        return t;
    };

    if (writer) {   // Responses / Messages: the writer shapes every event and the final object
        std::vector<std::string> call_ids;   // one id per call: made when the call starts, or at the end for a call that was never started
        const char* id_prefix = dialect == Dialect::Messages ? "toolu_" : "call_";
        const auto end_ids = [&](const EndInfo& u) {
            while (call_ids.size() < u.tool_calls.size()) call_ids.push_back(new_id(id_prefix));
            return call_ids;
        };
        if (p.stream) {
            const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n" + cors_lines(req) + seed_hdr +
                                    "Connection: close\r\n\r\n";
            if (!hold(hdr + writer->stream_head())) return client_left(200);
            for (;;) {
                Event ev;
                if (!events.first(ev, until_breath())) {
                    if (ch->closed() || !breathe(writer->keep_alive())) return client_left(200);
                    continue;
                }
                std::string reasoning, content, out;
                std::vector<Event> tool_evs;
                Event end_ev;
                bool have_end = false;
                for (;;) {
                    if (ev.type == Event::Text) (ev.reasoning ? reasoning : content) += ev.text;
                    else if (ev.type == Event::ToolStart || ev.type == Event::ToolArgs) tool_evs.push_back(std::move(ev));
                    else if (ev.type == Event::Logprobs) { for (const LogprobEntry& x : ev.logprobs) writer->logprob(x.channel, x.call, entry_json(tok_, x)); }
                    else if (ev.type == Event::Break) out += writer->new_text();
                    else { end_ev = std::move(ev); have_end = true; break; }
                    if (!events.more(ev)) break;
                }
                out += writer->text(true, reasoning);
                out += writer->text(false, content);
                std::string pending;   // the pieces of one call that arrived together go out as one event
                int pending_index = -1;
                const auto flush_pending = [&]() {
                    if (!pending.empty()) out += writer->tool_args(pending_index, pending);
                    pending.clear();
                };
                for (Event& te : tool_evs) {
                    if (te.type == Event::ToolStart) {
                        flush_pending();
                        call_ids.push_back(new_id(id_prefix));
                        out += writer->tool_start(te.index, te.text, call_ids.back());
                    } else {
                        pending_index = te.index;
                        pending += te.text;
                    }
                }
                flush_pending();
                if (have_end) {
                    if (given_back(end_ev)) return;
                    if (end_ev.type == Event::Error) {
                        out += writer->stream_error(end_ev.text, end_ev.code);
                    } else {
                        out += writer->end(end_ev.end, end_ids(end_ev.end));
                    }
                    send(out);
                    metrics_.count_request(route_ok, 200);
                    return;
                }
                if (!out.empty() && !send(out)) return client_left(200);
            }
        }
        for (;;) {
            Event ev;
            if (!ch->pop(ev)) return client_left(499);
            if (given_back(ev)) return;
            if (ev.type == Event::Text) { writer->text(ev.reasoning, ev.text); continue; }
            if (ev.type == Event::Logprobs) { for (const LogprobEntry& x : ev.logprobs) writer->logprob(x.channel, x.call, entry_json(tok_, x)); continue; }
            if (ev.type == Event::Break) { writer->new_text(); continue; }
            if (ev.type == Event::ToolStart || ev.type == Event::ToolArgs) continue;   // the whole calls come with the end
            if (ev.type == Event::Error) {
                send_error(c, req, error_of(ev), seed_hdr + kDoNotRepeat);
                metrics_.count_request(route_ok, ev.status);
                return;
            }
            writer->end(ev.end, end_ids(ev.end));
            send_json(c, req, 200, writer->body(), seed_hdr);
            metrics_.count_request(route_ok, 200);
            return;
        }
    }

    if (p.stream) {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n" + cors_lines(req) + seed_hdr +
                          "Connection: close\r\n\r\n";
        if (chat)
            for (int ci = 0; ci < n; ++ci) hdr += chunk_chat(ci, "{\"role\":\"assistant\",\"content\":\"\"}", "", "");
        if (!hold(std::move(hdr))) return client_left(200);
        std::vector<std::vector<std::string>> tcids(static_cast<size_t>(n));   // ids of the tool calls of every choice, made when a call starts
        for (;;) {
            Event ev;
            if (!events.first(ev, until_breath())) {
                if (ch->closed() || !breathe(": keep-alive\n\n")) return client_left(200);
                continue;
            }
            // coalesce what is already waiting into one chunk per choice
            std::vector<std::string> reasoning(static_cast<size_t>(n)), content(static_cast<size_t>(n));
            std::vector<std::vector<LogprobEntry>> lps(static_cast<size_t>(n));
            std::vector<std::vector<Event>> tool_evs(static_cast<size_t>(n));
            std::vector<Event> end_evs;
            Event err_ev;
            bool have_err = false;
            for (;;) {
                const size_t ci = static_cast<size_t>(ev.choice);
                if (ev.type == Event::Text) (ev.reasoning ? reasoning[ci] : content[ci]) += ev.text;
                else if (ev.type == Event::Break) (ev.reasoning ? reasoning[ci] : content[ci]) += kBetweenMessages;
                else if (ev.type == Event::Logprobs) for (auto& x : ev.logprobs) lps[ci].push_back(std::move(x));
                else if (ev.type == Event::ToolStart || ev.type == Event::ToolArgs) tool_evs[ci].push_back(std::move(ev));
                else if (ev.type == Event::Error) { err_ev = std::move(ev); have_err = true; break; }
                else end_evs.push_back(std::move(ev));
                if (!events.more(ev)) break;
            }
            std::string out;
            auto emit_pending = [&](int ci) {
                const size_t k = static_cast<size_t>(ci);
                if (reasoning[k].empty() && content[k].empty() && lps[k].empty()) return;
                if (chat) {
                    std::string delta = "{";
                    if (!reasoning[k].empty()) delta += "\"reasoning_content\":" + json_quote(reasoning[k]);
                    if (!content[k].empty()) delta += std::string(reasoning[k].empty() ? "" : ",") + "\"content\":" + json_quote(content[k]);
                    delta += "}";
                    out += chunk_chat(ci, delta, "", lp_chat(lps[k]));
                } else {
                    out += chunk_text(ci, content[k] + reasoning[k], "", lps[k].empty() ? std::string() : completion_logprobs_json(tok_, lps[k], text_offset[k]));
                }
            };
            for (int ci = 0; ci < n; ++ci) emit_pending(ci);
            if (have_err) {
                if (given_back(err_ev)) return;
                cancel_all();
                out += "data: " + error_json(error_of(err_ev)) + "\n\n";   // a failed stream has no finish chunk and no [DONE]
                send(out);
                metrics_.count_request(route_ok, 200);
                return;
            }
            // tool calls of every choice: the first chunk of a call carries its index, id, type and name (arguments empty), the arguments follow in pieces
            for (int ci = 0; ci < n; ++ci) {
                const size_t k = static_cast<size_t>(ci);
                std::string pending;
                int pending_index = -1;
                const auto flush_pending = [&]() {
                    if (!pending.empty())
                        out += chunk_chat(ci, "{\"tool_calls\":[{\"index\":" + std::to_string(pending_index) + ",\"function\":{\"arguments\":" + json_quote(pending) + "}}]}", "", "");
                    pending.clear();
                };
                for (Event& te : tool_evs[k]) {
                    if (te.type == Event::ToolStart) {
                        flush_pending();
                        tcids[k].push_back(new_id("call_"));
                        out += chunk_chat(ci, "{\"tool_calls\":[{\"index\":" + std::to_string(te.index) + ",\"id\":" + json_quote(tcids[k].back()) +
                                          ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(te.text) + ",\"arguments\":\"\"}}]}", "", "");
                    } else {
                        pending_index = te.index;
                        pending += te.text;
                    }
                }
                flush_pending();
            }
            for (Event& ee : end_evs) {
                const int ci = ee.choice;
                const EndInfo& u = ee.end;
                // the last choice to end carries the request's speed figures (in the usage chunk when the client asked for one)
                ends[static_cast<size_t>(ci)] = u;
                const std::string tail = n_ended + 1 == n && !p.include_usage ? ",\"timings\":" + timings_json(total_usage()) : std::string();
                std::vector<std::string>& ids = tcids[static_cast<size_t>(ci)];
                const size_t streamed = ids.size();
                while (ids.size() < u.tool_calls.size()) ids.push_back(new_id("call_"));
                if (chat) {
                    // a call that was never started while it was written goes out whole
                    if (u.tool_calls.size() > streamed) out += chunk_chat(ci, "{\"tool_calls\":" + tool_calls_json(u.tool_calls, ids, true, streamed) + "}", "", "");
                    out += chunk_chat(ci, "{}", u.finish_reason, "", tail);
                } else {
                    out += chunk_text(ci, "", u.finish_reason, "", tail);
                }
                ++n_ended;
            }
            if (n_ended == n) {
                if (p.include_usage) out += "data: {" + head + ",\"choices\":[],\"usage\":" + usage_json(total_usage()) + ",\"timings\":" + timings_json(total_usage()) + "}\n\n";
                out += "data: [DONE]\n\n";
                send(out);
                metrics_.count_request(route_ok, 200);
                return;
            }
            if (!out.empty() && !send(out)) return client_left(200);
        }
    }

    // non-stream: collect everything
    std::vector<std::string> reasoning(static_cast<size_t>(n)), content(static_cast<size_t>(n));
    std::vector<std::vector<LogprobEntry>> lps(static_cast<size_t>(n));
    for (;;) {
        Event ev;
        if (!ch->pop(ev)) return client_left(499);
        if (given_back(ev)) return;
        const size_t ci = static_cast<size_t>(ev.choice);
        if (ev.type == Event::Text || ev.type == Event::Break) { (ev.reasoning ? reasoning[ci] : content[ci]) += ev.type == Event::Text ? ev.text : kBetweenMessages; continue; }
        if (ev.type == Event::Logprobs) { for (auto& x : ev.logprobs) lps[ci].push_back(std::move(x)); continue; }
        if (ev.type == Event::ToolStart || ev.type == Event::ToolArgs) continue;   // the whole calls come with the end
        if (ev.type == Event::Error) {
            cancel_all();
            send_error(c, req, error_of(ev), seed_hdr + kDoNotRepeat);
            metrics_.count_request(route_ok, ev.status);
            return;
        }
        ends[ci] = ev.end;
        if (++n_ended < n) continue;

        std::string b = "{\"id\":" + json_quote(id) + ",\"object\":\"" + (chat ? "chat.completion" : "text_completion") + "\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_quote(opt.model_id);
        if (chat) b += ",\"system_fingerprint\":" + json_quote(fp);
        b += ",\"choices\":[";
        for (int k = 0; k < n; ++k) {
            const size_t kk = static_cast<size_t>(k);
            const EndInfo& u = ends[kk];
            std::vector<std::string> tcids;
            for (size_t t = 0; t < u.tool_calls.size(); ++t) tcids.push_back(new_id("call_"));
            if (k) b += ",";
            if (chat) {
                b += "{\"index\":" + std::to_string(k) + ",\"message\":{\"role\":\"assistant\",\"content\":";
                if (content[kk].empty() && !u.tool_calls.empty()) b += "null"; else b += json_quote(content[kk]);
                if (p.think_prefilled && effort != "off") b += ",\"reasoning_content\":" + json_quote(reasoning[kk]);
                if (!u.tool_calls.empty()) b += ",\"tool_calls\":" + tool_calls_json(u.tool_calls, tcids, false);
                b += "},\"logprobs\":" + (lps[kk].empty() ? std::string("null") : lp_chat(lps[kk])) + ",\"finish_reason\":" + json_quote(u.finish_reason) + "}";
            } else {
                b += "{\"text\":" + json_quote(content[kk]) + ",\"index\":" + std::to_string(k) + ",\"logprobs\":" +
                     (lps[kk].empty() ? std::string("null") : completion_logprobs_json(tok_, lps[kk], text_offset[kk])) + ",\"finish_reason\":" + json_quote(u.finish_reason) + "}";
            }
        }
        b += "],\"usage\":" + usage_json(total_usage()) + ",\"timings\":" + timings_json(total_usage()) + "}";
        send_json(c, req, 200, b, seed_hdr);
        metrics_.count_request(route_ok, 200);
        return;
    }
}

}  // namespace bfuzed
