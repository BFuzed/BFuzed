#include "serve/dialect_common.hpp"

#include <cmath>
#include <cstdlib>

#include "serve/dialects.hpp"

namespace bfuzed {
namespace dialect {
void put(Json& obj, const std::string& key, Json value) {
    for (auto& kv : obj.o) {
        if (kv.first == key) {
            kv.second = std::move(value);
            return;
        }
    }
    obj.o.emplace_back(key, std::move(value));
}

bool whole_number_min(const Json* j, double min, double* value) {
    if (!j || j->type != Json::Num) return false;
    char* end = nullptr;
    const double v = std::strtod(j->s.c_str(), &end);
    if (end == j->s.c_str() || !std::isfinite(v)) return false;
    if (std::floor(v) != v || v < min) return false;
    if (value) *value = v;
    return true;
}

bool fail(ApiError& err, std::string message, std::string param, std::string code) {
    err = ApiError();
    err.status = 400;
    err.type = "invalid_request_error";
    err.message = std::move(message);
    err.param = std::move(param);
    err.code = std::move(code);
    return false;
}

Json text_part(const std::string& text) {
    Json p = j_obj();
    put(p, "type", j_str("text"));
    put(p, "text", j_str(text));
    return p;
}

Json collapse(std::vector<Json> parts) {
    if (parts.size() == 1 && parts[0].type == Json::Obj && str_of(&parts[0], "type") == "text") {
        const Json* t = parts[0].get("text");
        return j_str(t && t->type == Json::Str ? t->s : std::string());
    }
    Json arr = j_arr();
    arr.a = std::move(parts);
    return arr;
}

bool is_image_kind(const std::string& t) { return t == "image" || t == "image_url" || t == "input_image"; }
bool is_video_kind(const std::string& t) { return t == "video" || t == "video_url" || t == "input_video"; }

void copy_common(const Json& req, Json& chat) {
    static const char* const kKeys[] = {
        "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty", "thinking_temperature",
        "seed", "n", "logit_bias", "stream", "stream_options", "chat_template_kwargs", "preserve_thinking", "preserve_reasoning", "stop",
        "reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget", "top_a", "tfs", "typical", "xtc_probability", "xtc_threshold",
        "dynatemp_min", "dynatemp_max", "dynatemp_exponent", "smoothing_factor", "smoothing_curve", "penalty_last_n", "samplers_order", "sampler_order",
        "relaxed_drafting", "mirostat"};
    for (const char* k : kKeys)
        if (const Json* v = present(req, k)) put(chat, k, *v);
}

Effort map_effort(const std::string& n, const ChatDialect& lang) {
    Effort e;
    e.level = lang.effort_level(n);
    e.kind = e.level.empty() ? Effort::Invalid : e.level == "off" ? Effort::Off : Effort::Level;
    return e;
}

void apply_effort(Json& chat, const Effort& e) {
    if (e.kind == Effort::Off) put(chat, "enable_thinking", j_bool(false));
    else if (e.kind == Effort::Level) put(chat, "reasoning_effort", j_str(e.level));
}

void normalize_system_turns(std::vector<Json>& msgs, const ChatDialect& lang) {
    size_t lead = 0;
    while (lead < msgs.size() && str_of(&msgs[lead], "role") == "system" && is_str(msgs[lead].get("content"))) ++lead;
    if (lead > 1) {
        std::string joined;
        for (size_t i = 0; i < lead; ++i) {
            if (i) joined += "\n\n";
            joined += msgs[i].get("content")->s;
        }
        Json merged = j_obj();
        put(merged, "role", j_str("system"));
        put(merged, "content", j_str(joined));
        msgs.erase(msgs.begin(), msgs.begin() + static_cast<long>(lead));
        msgs.insert(msgs.begin(), std::move(merged));
    }
    for (size_t i = 1; i < msgs.size() && !lang.system_anywhere(); ++i)
        if (msgs[i].type == Json::Obj && str_of(&msgs[i], "role") == "system") put(msgs[i], "role", j_str("user"));
}

void pin_billing_stamp(std::string& text) {
    static const std::string kPrefix = "x-anthropic-billing-header:";
    if (text.compare(0, kPrefix.size(), kPrefix) != 0) return;

    // the call hash: cch=<up to 16 characters>;
    size_t at = text.find("cch=", kPrefix.size());
    if (at != std::string::npos && at <= 160) {
        const size_t v0 = at + 4;
        const size_t semi = text.find(';', v0);
        if (semi != std::string::npos && semi - v0 >= 1 && semi - v0 <= 16) text.replace(v0, semi - v0, semi - v0, 'f');
    }

    // the version: cc_version=a.b.c.<suffix>; the suffix after the third dot is pinned
    at = text.find("cc_version=");
    if (at != std::string::npos && at <= 160) {
        const size_t v0 = at + 11;
        const size_t semi = text.find(';', v0);
        if (semi != std::string::npos && semi - v0 >= 1 && semi - v0 <= 64) {
            size_t dots = 0, third = std::string::npos;
            for (size_t i = v0; i < semi; ++i) {
                if (text[i] == '.' && ++dots == 3) {
                    third = i;
                    break;
                }
            }
            if (third != std::string::npos && third + 1 < semi) text.replace(third + 1, semi - third - 1, semi - third - 1, 'f');
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------------------- media blocks

}  // namespace dialect

namespace {
using namespace dialect;

// A string, or an object holding a string `url`; "" for anything else.
std::string url_of(const Json* v) {
    if (!v) return {};
    if (v->type == Json::Str) return v->s;
    if (v->type == Json::Obj) return str_of(v, "url");
    return {};
}

std::string data_url(const std::string& media_type, const std::string& data) { return "data:" + media_type + ";base64," + data; }

}  // namespace

bool media_block_to_chat_part(const Json& block, Json& part, std::string& err) {
    const std::string kind = block.type == Json::Obj ? str_of(&block, "type") : std::string();

    if (is_image_kind(kind)) {
        std::string url;
        const Json* src = block.get("source");
        if (is_obj(src)) {
            const std::string st = str_of(src, "type");
            if (st == "base64") {
                const Json* mt = src->get("media_type");
                const Json* data = src->get("data");
                if (!is_str(mt) || !is_str(data)) {
                    err = "an image source of type base64 needs media_type and data";
                    return false;
                }
                url = data_url(mt->s, data->s);
            } else if (st == "url") {
                url = str_of(src, "url");
                if (url.empty()) {
                    err = "an image source of type url needs a url";
                    return false;
                }
            } else {
                err = "an image source must be of type base64 or url";
                return false;
            }
        } else if (const Json* iu = block.get("image_url")) {
            url = url_of(iu);
        }
        if (url.empty()) {
            err = "an image part needs an image_url (a data: or http(s) URL)";
            return false;
        }
        Json inner = j_obj();
        put(inner, "url", j_str(url));
        part = j_obj();
        put(part, "type", j_str("image_url"));
        put(part, "image_url", std::move(inner));
        return true;
    }

    if (is_video_kind(kind)) {
        std::string url;
        if (const Json* vu = block.get("video_url")) {
            url = url_of(vu);
        } else if (const Json* src = block.get("source"); is_obj(src)) {
            if (str_of(src, "type") == "base64") {
                const Json* mt = src->get("media_type");
                const Json* data = src->get("data");
                if (is_str(mt) && is_str(data)) url = data_url(mt->s, data->s);
            } else {
                url = str_of(src, "url");
            }
        }
        if (url.empty()) {
            err = "a video part needs a video_url (a data: or http(s) URL)";
            return false;
        }
        Json inner = j_obj();
        put(inner, "url", j_str(url));
        if (const Json* fps = present(block, "fps")) put(inner, "fps", *fps);
        if (const Json* mf = present(block, "max_frames")) put(inner, "max_frames", *mf);
        part = j_obj();
        put(part, "type", j_str("video_url"));
        put(part, "video_url", std::move(inner));
        return true;
    }

    err = "not an image or video block";
    return false;
}

}  // namespace bfuzed
