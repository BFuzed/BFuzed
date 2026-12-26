#include "serve/tool_stream.hpp"

#include <cctype>

#include "serve/utf8.hpp"

namespace bfuzed {
namespace {
const std::string kCallOpen = "<tool_call>", kCallClose = "</tool_call>", kFuncOpen = "<function=", kFuncClose = "</function>", kParamOpen = "<parameter=",
                  kParamClose = "</parameter>";

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
// True when `s` is shorter than `tag` and is the start of it: the tag may still be arriving.
bool partial_tag(const std::string& s, const std::string& tag) { return s.size() < tag.size() && tag.compare(0, s.size(), s) == 0; }

// Length of the longest suffix of `s` that is a proper prefix of `tag`.
size_t hold_back(const std::string& s, const std::string& tag) {
    for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k)
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

// The characters of `s` as the inside of a JSON string literal.
std::string escaped(const std::string& s) {
    const std::string q = json_quote(sanitize_utf8(s));
    return q.substr(1, q.size() - 2);
}

bool string_enum(const Json& e) {
    if (e.type != Json::Arr || e.a.empty()) return false;
    for (const Json& v : e.a) if (!v.is_str()) return false;
    return true;
}

ParamKind kind_of_schema(const Json& s) {
    ParamKind k;
    if (s.type != Json::Obj) return k;
    if (const Json* e = s.get("enum"); e && e->type == Json::Arr && !e->a.empty()) { k.text = string_enum(*e); return k; }
    if (const Json* t = s.get("type")) {
        if (t->is_str()) { k.text = t->s == "string"; k.null = t->s == "null"; k.boolean = t->s == "boolean"; return k; }
        if (t->type == Json::Arr) {
            for (const Json& x : t->a) {
                if (x.is_str() && x.s == "string") k.text = true;
                if (x.is_str() && x.s == "null") k.null = true;
                if (x.is_str() && x.s == "boolean") k.boolean = true;
            }
            k.boolean = k.boolean && !k.text;
            return k;
        }
    }
    if (s.get("enum") || s.get("const") || s.get("properties") || s.get("items")) return k;
    // a union of plain strings and null
    const Json* u = s.get("anyOf") ? s.get("anyOf") : s.get("oneOf");
    if (!u || u->type != Json::Arr || u->a.empty()) return k;
    bool text = false, null = false;
    for (const Json& b : u->a) {
        const Json* bt = b.get("type");
        if (b.type != Json::Obj || !bt || b.get("enum") || b.get("const") || b.get("properties") || b.get("items") || b.get("$ref")) return ParamKind{};
        std::vector<std::string> types;
        if (bt->is_str()) types.push_back(bt->s);
        else if (bt->type == Json::Arr) for (const Json& x : bt->a) types.push_back(x.is_str() ? x.s : "");
        else return ParamKind{};
        for (const auto& t : types) {
            if (t == "string") text = true;
            else if (t == "null") null = true;
            else return ParamKind{};
        }
    }
    k.text = text;
    k.null = null;
    return k;
}

}  // namespace

ToolParamKinds tool_param_kinds(const Json* tools) {
    ToolParamKinds out;
    if (!tools || tools->type != Json::Arr) return out;
    for (const Json& t : tools->a) {
        const Json* fn = t.get("function") ? t.get("function") : &t;
        const Json* name = fn->get("name");
        if (!name || !name->is_str()) continue;
        auto& params = out[name->s];
        const Json* schema = fn->get("parameters");
        const Json* props = schema ? schema->get("properties") : nullptr;
        if (!props || props->type != Json::Obj) continue;
        for (const auto& kv : props->o) params[kv.first] = kind_of_schema(kv.second);
    }
    return out;
}

ParamKind ToolStream::kind_of(const std::string& param) const {
    const auto t = kinds_.find(name_);
    if (t == kinds_.end()) return ParamKind{};
    const auto p = t->second.find(param);
    return p == t->second.end() ? ParamKind{} : p->second;
}

// A parameter given as text, as its value: null where null is a type and the text says so, else the text; any other parameter is JSON when it parses. A date, a version or an address only looks like a number.
std::string ToolStream::decode_raw(std::string value, const ParamKind& k) const {
    if (!value.empty() && value[0] == '\r') value.erase(0, 1);
    if (!value.empty() && value[0] == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();
    if (k.text) {
        size_t b = value.find_first_not_of(" \t\r\n"), e = value.find_last_not_of(" \t\r\n");
        const bool is_null = b != std::string::npos && value.compare(b, e - b + 1, "null") == 0;
        return k.null && is_null ? "null" : json_quote(sanitize_utf8(value));
    }
    Json v;
    std::string err;
    if (json_parse(value, v, err) && json_numbers_ok(v)) return json_dumps(v);
    if (k.boolean) {   // the model writes a boolean the way its reference parser reads it: True / False in any case
        const size_t b = value.find_first_not_of(" \t\r\n"), e = value.find_last_not_of(" \t\r\n");
        std::string word = b == std::string::npos ? std::string() : value.substr(b, e - b + 1);
        for (char& c : word) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (word == "true" || word == "false") return word;
    }
    return json_quote(sanitize_utf8(value));
}

void ToolStream::arg(std::vector<ToolStreamEvent>& out, std::string piece) {
    if (piece.empty()) return;
    args_ += piece;
    out.push_back(ToolStreamEvent{ToolStreamEvent::Args, started_ - 1, std::move(piece)});
}

void ToolStream::complete() {
    done_.push_back(ToolCallResult{name_, args_});
    state_ = State::Outside;
}

void ToolStream::feed(const std::string& text, std::vector<ToolStreamEvent>& out) {
    buf_ += text;
    run(out, false);
}

void ToolStream::finish(std::vector<ToolStreamEvent>& out) {
    run(out, true);
    switch (state_) {
        case State::Text: arg(out, escaped(buf_) + "\""); buf_.clear(); break;
        case State::Raw: arg(out, decode_raw(buf_, kind_of(param_))); buf_.clear(); break;
        default: break;
    }
    if ((state_ == State::Text || state_ == State::Raw || state_ == State::Between) && !json_closed_) {
        arg(out, "}");
        json_closed_ = true;
    }
}

void ToolStream::end_call(std::vector<ToolStreamEvent>& out) {
    if (state_ == State::Outside || state_ == State::Name) {   // no call was started
        buf_.clear();
        state_ = State::Outside;
        return;
    }
    finish(out);
    buf_.clear();
    complete();
}

void ToolStream::run(std::vector<ToolStreamEvent>& out, bool) {
    for (;;) {
        switch (state_) {
            case State::Outside: {
                const size_t p = buf_.find(kCallOpen);
                if (p == std::string::npos) {   // keep what may be the start of the tag
                    const size_t keep = hold_back(buf_, kCallOpen);
                    buf_.erase(0, buf_.size() - keep);
                    return;
                }
                buf_.erase(0, p + kCallOpen.size());
                state_ = State::Name;
                break;
            }
            case State::Name: {
                const size_t a = buf_.find(kFuncOpen), c = buf_.find(kCallClose);
                if (c != std::string::npos && (a == std::string::npos || c < a)) {   // a call without a function: nothing to report
                    buf_.erase(0, c + kCallClose.size());
                    state_ = State::Outside;
                    break;
                }
                if (a == std::string::npos) return;
                const size_t b = buf_.find('>', a + kFuncOpen.size());
                if (b == std::string::npos) return;
                name_ = buf_.substr(a + kFuncOpen.size(), b - a - kFuncOpen.size());
                buf_.erase(0, b + 1);
                ++started_;
                args_.clear();
                first_param_ = true;
                json_closed_ = false;
                out.push_back(ToolStreamEvent{ToolStreamEvent::Start, started_ - 1, name_});
                arg(out, "{");
                state_ = State::Between;
                break;
            }
            case State::Between: {
                size_t ws = 0;
                while (ws < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[ws]))) ++ws;
                buf_.erase(0, ws);
                if (buf_.empty()) return;
                if (starts_with(buf_, kParamOpen)) {
                    const size_t b = buf_.find('>');
                    if (b == std::string::npos) return;
                    param_ = buf_.substr(kParamOpen.size(), b - kParamOpen.size());
                    arg(out, std::string(first_param_ ? "" : ",") + json_quote(param_) + ":");
                    first_param_ = false;
                    buf_.erase(0, b + 1);
                    const ParamKind k = kind_of(param_);
                    value_started_ = false;
                    if (k.text && !k.null) {
                        arg(out, "\"");
                        state_ = State::Text;
                    } else {
                        state_ = State::Raw;
                    }
                } else if (starts_with(buf_, kFuncClose)) {
                    buf_.erase(0, kFuncClose.size());
                    arg(out, "}");
                    json_closed_ = true;
                    state_ = State::Closing;
                } else if (starts_with(buf_, kCallClose)) {   // </function> is missing
                    arg(out, "}");
                    json_closed_ = true;
                    state_ = State::Closing;
                } else if (partial_tag(buf_, kParamOpen) || partial_tag(buf_, kFuncClose) || partial_tag(buf_, kCallClose)) {
                    return;
                } else {
                    buf_.erase(0, 1);   // text between the parameters is not part of the call
                }
                break;
            }
            case State::Text: {
                if (!value_started_) {   // an optional carriage return and one newline open the value
                    if (buf_.empty()) return;
                    if (buf_[0] == '\r') {
                        if (buf_.size() < 2) return;
                        buf_.erase(0, buf_[1] == '\n' ? 2 : 1);
                    } else if (buf_[0] == '\n') {
                        buf_.erase(0, 1);
                    }
                    value_started_ = true;
                }
                const size_t e = buf_.find(kParamClose);
                if (e != std::string::npos) {
                    std::string value = buf_.substr(0, e);
                    if (!value.empty() && value.back() == '\n') value.pop_back();
                    arg(out, escaped(value) + "\"");
                    buf_.erase(0, e + kParamClose.size());
                    state_ = State::Between;
                    break;
                }
                size_t safe = buf_.size() - hold_back(buf_, kParamClose);
                if (safe > 0 && buf_[safe - 1] == '\n') --safe;   // may be the newline before </parameter>
                safe = utf8_complete_prefix(buf_.substr(0, safe));
                if (safe > 0) {
                    arg(out, escaped(buf_.substr(0, safe)));
                    buf_.erase(0, safe);
                }
                return;
            }
            case State::Raw: {
                const size_t e = buf_.find(kParamClose);
                if (e == std::string::npos) return;
                arg(out, decode_raw(buf_.substr(0, e), kind_of(param_)));
                buf_.erase(0, e + kParamClose.size());
                state_ = State::Between;
                break;
            }
            case State::Closing: {
                size_t ws = 0;
                while (ws < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[ws]))) ++ws;
                buf_.erase(0, ws);
                if (buf_.empty()) return;
                if (starts_with(buf_, kCallClose)) {
                    buf_.erase(0, kCallClose.size());
                    complete();
                } else if (starts_with(buf_, kCallOpen)) {   // </tool_call> is missing: the next call starts
                    complete();
                } else if (partial_tag(buf_, kCallClose) || partial_tag(buf_, kCallOpen)) {
                    return;
                } else {
                    buf_.erase(0, 1);
                }
                break;
            }
        }
    }
}

}  // namespace bfuzed
