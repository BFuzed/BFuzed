#include "chat_format.hpp"
#include "prefill/media_prompt.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>

namespace bfuzed {
namespace {
// ---------------------------------------------------------------- JSON
struct JP {
    const std::string& s;
    size_t i = 0;
    std::string err;
    explicit JP(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i; }
    bool fail(const char* m) { if (err.empty()) err = std::string(m) + " at offset " + std::to_string(i); return false; }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += static_cast<char>(cp);
        else if (cp < 0x800) { o += static_cast<char>(0xC0 | (cp >> 6)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += static_cast<char>(0xE0 | (cp >> 12)); o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
        else { o += static_cast<char>(0xF0 | (cp >> 18)); o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return fail("bad \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i + k]; v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        i += 4;
        return true;
    }
    bool str(std::string& out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        ++i; out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) break;
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break; case '\\': out += '\\'; break; case '/': out += '/'; break;
                case 'b': out += '\b'; break; case 'f': out += '\f'; break; case 'n': out += '\n'; break;
                case 'r': out += '\r'; break; case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        size_t save = i; i += 2;
                        uint32_t lo;
                        if (hex4(lo) && lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { i = save; }
                    }
                    if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;      // half a character: a program has cut its text there
                    put_utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool val(Json& v, int depth) {
        if (depth > 200) return fail("too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end");
        char c = s[i];
        if (c == '{') {
            ++i; v.type = Json::Obj; ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (true) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                Json c2;
                if (!val(c2, depth + 1)) return false;
                v.o.emplace_back(std::move(k), std::move(c2));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i; v.type = Json::Arr; ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (true) {
                Json c2;
                if (!val(c2, depth + 1)) return false;
                v.a.push_back(std::move(c2));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Json::Str; return str(v.s); }
        if (s.compare(i, 4, "true") == 0) { v.type = Json::Bool; v.b = true; i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { v.type = Json::Bool; v.b = false; i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { v.type = Json::Null; i += 4; return true; }
        size_t st = i;
        while (i < s.size() && (std::strchr("+-.eE", s[i]) || (s[i] >= '0' && s[i] <= '9'))) ++i;
        if (i == st) return fail("unexpected character");
        v.type = Json::Num; v.s = s.substr(st, i - st);
        return true;
    }
};

void dumps_rec(const Json& v, std::string& o) {
    switch (v.type) {
        case Json::Null: o += "null"; break;
        case Json::Bool: o += v.b ? "true" : "false"; break;
        case Json::Num: o += v.s; break;
        case Json::Str: o += json_quote(v.s); break;
        case Json::Arr:
            o += '[';
            for (size_t k = 0; k < v.a.size(); ++k) { if (k) o += ", "; dumps_rec(v.a[k], o); }
            o += ']';
            break;
        case Json::Obj:
            o += '{';
            for (size_t k = 0; k < v.o.size(); ++k) {
                if (k) o += ", ";
                o += json_quote(v.o[k].first); o += ": "; dumps_rec(v.o[k].second, o);
            }
            o += '}';
            break;
    }
}

// ---------------------------------------------------------------- text helpers
// Python str.isspace() code points (used by str.strip()).
bool py_space(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
size_t lead_space_bytes(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp; size_t n;
        if (c < 0x80) { cp = c; n = 1; }
        else if (c == 0xC2 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); n = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); n = 3; }
        else break;
        if (!py_space(cp)) break;
        i += n;
    }
    return i;
}
size_t trail_space_bytes(const std::string& s) {
    size_t e = s.size();
    while (e > 0) {
        unsigned char c = static_cast<unsigned char>(s[e - 1]);
        uint32_t cp; size_t n;
        if (c < 0x80) { cp = c; n = 1; }
        else if (e >= 2 && static_cast<unsigned char>(s[e - 2]) == 0xC2) { cp = (0xC2 & 0x1F) << 6 | (c & 0x3F); n = 2; }
        else if (e >= 3 && (static_cast<unsigned char>(s[e - 3]) & 0xF0) == 0xE0) {
            cp = ((static_cast<unsigned char>(s[e - 3]) & 0x0F) << 12) | ((static_cast<unsigned char>(s[e - 2]) & 0x3F) << 6) | (c & 0x3F); n = 3;
        } else break;
        if (!py_space(cp)) break;
        e -= n;
    }
    return s.size() - e;
}
std::string lstrip(const std::string& s) { return s.substr(lead_space_bytes(s)); }
std::string rstrip(const std::string& s) { return s.substr(0, s.size() - trail_space_bytes(s)); }
std::string strip(const std::string& s) { return rstrip(lstrip(s)); }

struct Seg { std::string text; bool special; int media = -1; };   // media >= 0: the picture or video of that index stands here

const char* kEffortOrder[] = {"xhigh", "high", "low", "off"};
bool valid_effort(const std::string& e) { for (auto* x : kEffortOrder) if (e == x) return true; return false; }

// Python _as_text: str -> itself, anything else -> json.dumps
std::string as_text(const Json& v) { return v.type == Json::Str ? v.s : json_dumps(v); }

bool normalize_arguments(const ChatToolCall& tc, std::vector<std::pair<std::string, Json>>& pairs, std::string& err) {
    Json args = tc.arguments;
    if (tc.has_arguments_string) {
        std::string t = strip(tc.arguments_string);
        if (t.empty()) return true;
        std::string e2;
        if (!json_parse(t, args, e2)) { err = "tool arguments not valid JSON: " + tc.arguments_string; return false; }
    }
    if (args.type == Json::Null) return true;
    if (args.type == Json::Obj) { pairs = args.o; return true; }
    if (args.type == Json::Arr) {
        for (const auto& it : args.a) {
            if (it.type != Json::Obj) { err = "list argument element must be dict"; return false; }
            for (const auto& kv : it.o) pairs.push_back(kv);
        }
        return true;
    }
    err = "unsupported arguments type";
    return false;
}

void tool_call_segs(const ChatToolCall& tc, const std::vector<std::pair<std::string, Json>>& pairs, std::vector<Seg>& segs) {
    segs.push_back({"<tool_call>\n", true});
    std::string body = "<function=" + tc.name + ">\n";
    for (const auto& kv : pairs) {
        body += "<parameter=" + kv.first + ">\n" + as_text(kv.second) + "\n</parameter>\n";
    }
    body += "</function>\n";
    segs.push_back({body, false});
    segs.push_back({"</tool_call>", true});
}

}  // namespace

bool json_parse(const std::string& text, Json& out, std::string& err) {
    JP p(text);
    out = Json();
    if (!p.val(out, 0)) { err = p.err; return false; }
    p.ws();
    if (p.i != text.size()) { err = "trailing data after JSON value"; return false; }
    return true;
}

std::string json_quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break; case '\t': o += "\\t"; break; case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    o += '"';
    return o;
}

bool json_numbers_ok(const Json& v) {
    if (v.type == Json::Num) {
        const char* p = v.s.c_str();
        const auto digits = [&] { const char* b = p; while (*p >= '0' && *p <= '9') ++p; return p > b; };
        if (*p == '-') ++p;
        if (*p == '0') ++p; else if (!digits()) return false;
        if (*p == '.' && (++p, !digits())) return false;
        if (*p == 'e' || *p == 'E') { ++p; if (*p == '+' || *p == '-') ++p; if (!digits()) return false; }
        return *p == '\0';
    }
    for (const Json& x : v.a) if (!json_numbers_ok(x)) return false;
    for (const auto& kv : v.o) if (!json_numbers_ok(kv.second)) return false;
    return true;
}
std::string json_dumps(const Json& v) { std::string o; dumps_rec(v, o); return o; }

bool normalize_thinking(const ChatOptions& o, std::string& eff, std::string& err) {
    if (!o.reasoning_effort.empty() && !valid_effort(o.reasoning_effort)) {
        err = "unsupported reasoning_effort value: '" + o.reasoning_effort + "', expected one of xhigh, high, low, off";
        return false;
    }
    const std::string& r = o.reasoning_effort;
    int t = o.enable_thinking;  // -1 None, 0 False, 1 True
    std::string res;
    if (t == -1) res = r.empty() ? "high" : r;
    else if (t == 0) res = (r.empty() || r == "off") ? "off" : "";
    else res = r.empty() ? "high" : (r == "off" ? "" : r);
    if (res.empty()) {
        err = std::string("conflict thinking settings: enable_thinking=") + (t == 1 ? "True" : "False") + " reasoning_effort=" + r;
        return false;
    }
    eff = res;
    return true;
}

static bool is_media_type(const std::string& t) {
    return t == "image_url" || t == "input_image" || t == "image" || t == "video_url" || t == "input_video" || t == "video";
}

// A url: a string, or an object holding "url".
static std::string url_of(const Json* v) {
    if (!v) return "";
    if (v->type == Json::Str) return v->s;
    if (v->type == Json::Obj) { const Json* u = v->get("url"); if (u && u->type == Json::Str) return u->s; }
    return "";
}

bool media_ref_from_part(const Json& part, MediaRef& out, std::string& err) {
    out = MediaRef();
    const Json* ty = part.get("type");
    const std::string t = ty && ty->type == Json::Str ? ty->s : "";
    out.kind = (t == "video_url" || t == "input_video" || t == "video") ? MediaRef::Video : MediaRef::Image;
    std::string src;
    if (const Json* s = part.get("source")) {   // Anthropic: {"type": "base64", "media_type", "data"} or {"type": "url", "url"}
        if (s->type == Json::Str) src = s->s;
        else if (s->type == Json::Obj) {
            const Json* st = s->get("type");
            const Json* data = s->get("data");
            if (st && st->type == Json::Str && st->s == "base64" && data && data->type == Json::Str) {
                const Json* mt = s->get("media_type");
                const std::string def = out.kind == MediaRef::Video ? "video/mp4" : "image/png";
                src = "data:" + (mt && mt->type == Json::Str ? mt->s : def) + ";base64," + data->s;
            } else {
                src = url_of(s);
                if (src.empty()) if (const Json* pth = s->get("path")) if (pth->type == Json::Str) src = pth->s;
            }
        }
    }
    if (src.empty()) src = url_of(part.get(out.kind == MediaRef::Video ? "video_url" : "image_url"));
    if (src.empty() && out.kind == MediaRef::Video)   // llama.cpp: {"type": "input_video", "input_video": {"url"} or {"data", "format"}}
        if (const Json* iv = part.get("input_video")) if (iv->type == Json::Obj) {
            const Json* data = iv->get("data");
            if (data && data->type == Json::Str && !data->s.empty()) {
                const Json* fmt = iv->get("format");
                src = "data:video/" + (fmt && fmt->type == Json::Str && !fmt->s.empty() ? fmt->s : std::string("mp4")) + ";base64," + data->s;
            } else {
                src = url_of(iv);
            }
        }
    if (src.empty()) {
        err = out.kind == MediaRef::Video ? "a video must be a data: URL, an http(s) URL or a local file path"
                                          : "an image must be a data: URL, an http(s) URL or a local file path";
        return false;
    }
    out.source = std::move(src);
    if (out.kind == MediaRef::Video) {   // the part's own sampling, on the part or inside video_url / input_video
        const Json* holders[3] = {&part, part.get("video_url"), part.get("input_video")};
        for (const Json* h : holders) {
            if (!h || h->type != Json::Obj) continue;
            if (const Json* f = h->get("fps")) if (f->type == Json::Num && out.fps == 0) out.fps = std::strtod(f->s.c_str(), nullptr);
            if (const Json* f = h->get("max_frames")) if (f->type == Json::Num && out.max_frames == 0) out.max_frames = static_cast<int>(std::strtol(f->s.c_str(), nullptr, 10));
        }
        for (const Json* h : holders) {
            if (!h || h->type != Json::Obj) continue;
            if (const Json* f = h->get("fps")) if (f->type == Json::Num && !(std::strtod(f->s.c_str(), nullptr) > 0 && std::strtod(f->s.c_str(), nullptr) <= 60)) { err = "a video's fps must be a number above 0 and at most 60, not " + f->s; return false; }
            if (const Json* f = h->get("max_frames")) if (f->type == Json::Num) { const double v = std::strtod(f->s.c_str(), nullptr); if (!(v >= 4 && v <= 768 && v == static_cast<int>(v))) { err = "a video's max_frames must be a whole number from 4 to 768, not " + f->s; return false; } }
        }
    }
    return true;
}

bool chat_msg_from_json(const Json& m, ChatMsg& out, std::string& err) {
    out = ChatMsg();
    const Json* role = m.get("role");
    if (m.type != Json::Obj || !role || !role->is_str()) { err = "message without string role"; return false; }
    out.role = role->s;
    if (out.role == "developer") { out.role = "system"; out.developer = true; }
    if (const Json* n = m.get("name"); n && n->is_str()) out.name = n->s;
    if (out.role != "system" && out.role != "user" && out.role != "assistant" && out.role != "tool") {
        err = "unsupported message role: '" + out.role + "', expected ('system', 'user', 'assistant', 'tool')";
        return false;
    }
    if (const Json* c = m.get("content")) {
        if (c->type == Json::Str) { out.has_content = true; out.content_parts.push_back(c->s); }
        else if (c->type == Json::Arr) {
            out.has_content = true;
            for (const auto& p : c->a) {
                if (p.type == Json::Str) out.content_parts.push_back(p.s);
                else if (p.type == Json::Obj) {
                    const Json* ty = p.get("type");
                    if (!ty || ty->s == "text" || ty->s == "input_text") { const Json* t = p.get("text"); out.content_parts.push_back(t ? t->s : ""); }
                    else if (is_media_type(ty->s)) {
                        MediaRef r;
                        if (!media_ref_from_part(p, r, err)) return false;
                        r.after = out.content_parts.size();
                        out.media.push_back(std::move(r));
                    }
                    else { err = "unsupported content part type: '" + ty->s + "'"; return false; }
                } else { err = "bad content part"; return false; }
            }
        } else if (c->type != Json::Null) { out.has_content = true; out.content_parts.push_back(as_text(*c)); }
    }
    const Json* rc = m.get("reasoning_content");
    if (!rc) rc = m.get("reasoning");
    if (rc && rc->type != Json::Null) {
        out.has_reasoning = true;
        if (rc->type == Json::Str) out.reasoning = rc->s;
        else if (rc->type == Json::Arr) {
            for (const auto& p : rc->a) {
                if (p.type == Json::Str) out.reasoning += p.s;
                else if (p.type == Json::Obj && (!p.get("type") || p.get("type")->s == "text")) { const Json* t = p.get("text"); if (t) out.reasoning += t->s; }
                else out.reasoning += as_text(p);
            }
        } else out.reasoning = as_text(*rc);
    }
    if (const Json* tcs = m.get("tool_calls")) {
        if (tcs->type == Json::Arr) {
            for (const auto& tc : tcs->a) {
                ChatToolCall c;
                if (tc.type != Json::Obj) continue;
                if (const Json* id = tc.get("id")) c.id = id->s;
                const Json* fn = tc.get("function");
                const Json* src = (fn && fn->type == Json::Obj) ? fn : &tc;
                if (const Json* n = src->get("name")) c.name = n->s;
                if (const Json* a = src->get("arguments")) {
                    if (a->type == Json::Str) { c.has_arguments_string = true; c.arguments_string = a->s; }
                    else c.arguments = *a;
                }
                out.tool_calls.push_back(std::move(c));
            }
        }
    }
    const Json* tid = m.get("tool_call_id");
    if (!tid) tid = m.get("id");
    if (tid && tid->type != Json::Null) { out.has_tool_call_id = true; out.tool_call_id = tid->type == Json::Str ? tid->s : tid->s; }
    return true;
}

// The text parts of a message in order, with its pictures and videos between them where they were named.
static void push_content(const ChatMsg& m, std::vector<Seg>& segs, std::vector<MediaRef>* order) {
    size_t mi = 0;
    auto media_before = [&](size_t part) {
        for (; mi < m.media.size() && m.media[mi].after <= part; ++mi) {
            segs.push_back({"", true, order ? static_cast<int>(order->size()) : 0});
            if (order) order->push_back(m.media[mi]);
        }
    };
    for (size_t i = 0; i < m.content_parts.size(); ++i) {
        media_before(i);
        if (!m.content_parts[i].empty()) segs.push_back({m.content_parts[i], false});
    }
    media_before(m.content_parts.size());
}

static bool render_segments(const std::vector<ChatMsg>& in, const Json* tools, const ChatOptions& opts,
                            std::vector<Seg>& segs, std::string& effort_out, std::string& err,
                            std::vector<MediaRef>* media_order = nullptr) {
    std::string effort;
    if (!normalize_thinking(opts, effort, err)) return false;
    effort_out = effort;

    std::vector<ChatMsg> msgs = in;
    // preserve_thinking == false: drop reasoning of assistant turns before the last user turn.
    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) if (msgs[i].role == "user") { last_user = i; break; }
        for (int i = 0; i < last_user; ++i) if (msgs[i].role == "assistant") { msgs[i].has_reasoning = false; msgs[i].reasoning.clear(); }
    }
    // Reorder runs of consecutive tool messages by the preceding assistant's tool_calls ids.
    {
        std::vector<ChatMsg> out;
        std::map<std::string, size_t> idx;
        size_t i = 0;
        while (i < msgs.size()) {
            if (msgs[i].role == "assistant") {
                idx.clear();
                for (size_t k = 0; k < msgs[i].tool_calls.size(); ++k)
                    if (!msgs[i].tool_calls[k].id.empty() && !idx.count(msgs[i].tool_calls[k].id)) idx[msgs[i].tool_calls[k].id] = k + 1;
                out.push_back(msgs[i++]);
                continue;
            }
            if (msgs[i].role != "tool") { out.push_back(msgs[i++]); continue; }
            std::vector<std::pair<std::pair<size_t, size_t>, ChatMsg>> run;
            bool unresolved = false;
            size_t off = 0;
            while (i < msgs.size() && msgs[i].role == "tool") {
                size_t pos = 0;
                if (msgs[i].has_tool_call_id && idx.count(msgs[i].tool_call_id)) pos = idx[msgs[i].tool_call_id];
                else unresolved = true;
                run.push_back({{pos, off++}, msgs[i]});
                ++i;
            }
            if (!unresolved) std::stable_sort(run.begin(), run.end(), [](auto& a, auto& b) { return a.first < b.first; });
            for (auto& r : run) out.push_back(std::move(r.second));
        }
        msgs.swap(out);
    }
    // Reasoning-effort instruction is its own leading system turn.
    {
        ChatMsg sys; sys.role = "system"; sys.has_content = true; sys.content_parts.push_back("Reasoning effort is set to " + effort + ".");
        msgs.insert(msgs.begin(), sys);
    }
    // Normalize tools.
    std::vector<Json> tools_norm;
    if (tools && tools->type == Json::Arr) {
        for (const auto& t : tools->a) {
            if (t.type != Json::Obj) { err = "unsupported tool spec"; return false; }
            const Json* ty = t.get("type");
            const Json* fn = t.get("function");
            Json n; n.type = Json::Obj;
            if (ty && ty->s == "function" && fn) tools_norm.push_back(t);
            else if (fn) { n.o.emplace_back("type", Json()); n.o.back().second.type = Json::Str; n.o.back().second.s = "function"; n.o.emplace_back("function", *fn); tools_norm.push_back(n); }
            else { n.o.emplace_back("type", Json()); n.o.back().second.type = Json::Str; n.o.back().second.s = "function"; n.o.emplace_back("function", t); tools_norm.push_back(n); }
        }
    }

    for (size_t mi = 0; mi < msgs.size(); ++mi) {
        const ChatMsg& m = msgs[mi];
        if (m.role == "system") {
            segs.push_back({"<|im_start|>system\n", true});
            bool any = false;
            if (!m.media.empty()) { err = std::string("a system prompt cannot hold ") + (m.media[0].kind == MediaRef::Video ? "a video" : "an image"); return false; }
            for (const auto& p : m.content_parts) if (!p.empty()) { segs.push_back({p, false}); any = true; }
            if (mi == 0 && !tools_norm.empty()) {
                if (any) segs.push_back({"\n\n", true});
                segs.push_back({"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", true});
                for (const auto& t : tools_norm) { segs.push_back({json_dumps(t), false}); segs.push_back({"\n", true}); }
                segs.push_back({"</tools>\n\nIf you choose to call a function, use exactly this format:\n", true});
                segs.push_back({"<tool_call>\n", true});
                segs.push_back({"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false});
                segs.push_back({"</tool_call>", true});
            }
            segs.push_back({"<|im_end|>\n", true});
        } else if (m.role == "user") {
            segs.push_back({"<|im_start|>user\n", true});
            push_content(m, segs, media_order);
            segs.push_back({"<|im_end|>\n", true});
        } else if (m.role == "tool") {
            segs.push_back({"<|im_start|>tool\n", true});
            for (const auto& r : m.media) if (r.kind == MediaRef::Video) { err = "a tool result cannot hold a video"; return false; }
            push_content(m, segs, media_order);
            segs.push_back({"\n<|im_end|>\n", true});
        } else {  // assistant
            segs.push_back({"<|im_start|>assistant\n", true});
            if (!m.media.empty()) { err = std::string("an assistant message cannot hold ") + (m.media[0].kind == MediaRef::Video ? "a video" : "an image"); return false; }
            std::vector<std::string> cb = m.content_parts;
            for (auto& t : cb) { if (t.empty()) continue; t = lstrip(t); if (!t.empty()) break; }
            for (size_t k = cb.size(); k-- > 0;) { if (cb[k].empty()) continue; cb[k] = rstrip(cb[k]); if (!cb[k].empty()) break; }
            segs.push_back({"<think>", true});
            std::string r = m.has_reasoning ? strip(m.reasoning) : std::string();
            if (!r.empty()) segs.push_back({r, false});
            segs.push_back({"</think>", true});
            for (const auto& t : cb) if (!t.empty()) segs.push_back({t, false});
            for (const auto& tc : m.tool_calls) {
                std::vector<std::pair<std::string, Json>> pairs;
                if (!normalize_arguments(tc, pairs, err)) return false;
                tool_call_segs(tc, pairs, segs);
            }
            segs.push_back({"<|im_end|>", true});
            segs.push_back({"\n", true});
        }
    }
    segs.push_back({"<|im_start|>assistant\n", true});
    segs.push_back({"<think>", true});
    if (effort == "off") segs.push_back({"</think>", true});
    return true;
}

bool chat_prompt_media(const std::vector<ChatMsg>& msgs, const Json* tools, const ChatOptions& opts, std::vector<MediaRef>& order,
                       std::string& err) {
    std::vector<Seg> segs; std::string eff;
    order.clear();
    return render_segments(msgs, tools, opts, segs, eff, err, &order);
}

bool build_chat_prompt_ids(const BpeTokenizer& tok, const std::vector<ChatMsg>& msgs, const Json* tools,
                           const ChatOptions& opts, std::vector<int32_t>& ids, std::string& err,
                           const std::vector<MediaLayout>* layout, std::vector<MediaRun>* runs) {
    std::vector<Seg> segs; std::string eff;
    std::vector<MediaRef> order;
    if (!render_segments(msgs, tools, opts, segs, eff, err, &order)) return false;
    if (order.size() != (layout ? layout->size() : 0)) { err = "the prompt holds " + std::to_string(order.size()) + " images or videos and its layout " + std::to_string(layout ? layout->size() : 0); return false; }
    ids.clear();
    if (runs) runs->clear();
    const std::vector<int32_t> vstart = tok.encode("<|vision_start|>", true), vend = tok.encode("<|vision_end|>", true);
    auto group_ids = [&](const MediaGroup& g, int32_t pad, std::vector<MediaRun>* r) {
        ids.insert(ids.end(), vstart.begin(), vstart.end());
        if (r) r->push_back({static_cast<int>(ids.size()), g});
        ids.insert(ids.end(), static_cast<size_t>(g.rows), pad);
        ids.insert(ids.end(), vend.begin(), vend.end());
    };
    for (const auto& s : segs) {
        if (s.media >= 0) {
            const MediaLayout& lay = (*layout)[static_cast<size_t>(s.media)];
            if (lay.groups.empty()) { err = "an image without rows"; return false; }
            if (!lay.video) {
                group_ids(lay.groups[0], kImagePadId, runs);
            } else {   // the processor's own text: "<t seconds>" in front of each group's start and end
                for (const MediaGroup& g : lay.groups) {
                    char buf[48];
                    std::snprintf(buf, sizeof buf, "<%.1f seconds>", g.time);
                    const auto t = tok.encode(buf, false);
                    ids.insert(ids.end(), t.begin(), t.end());
                    group_ids(g, kVideoPadId, runs);
                }
            }
            continue;
        }
        auto v = tok.encode(s.text, s.special);
        ids.insert(ids.end(), v.begin(), v.end());
    }
    return true;
}

static void read_controls(const Json& o, ChatOptions& opts) {
    if (const Json* v = o.get("enable_thinking")) { if (v->type == Json::Bool) opts.enable_thinking = v->b ? 1 : 0; }
    if (const Json* v = o.get("reasoning_effort")) { if (v->type == Json::Str) opts.reasoning_effort = v->s; }
    // preserve_reasoning is another name of preserve_thinking (llama.cpp)
    for (const char* name : {"preserve_thinking", "preserve_reasoning"})
        if (const Json* v = o.get(name)) { if (v->type == Json::Bool) opts.preserve_thinking = v->b; }
    if (const Json* r = o.get("reasoning")) {
        if (const Json* e = r->get("effort")) { if (e->type == Json::Str) opts.reasoning_effort = e->s; }
    }
}

bool chat_request_from_json(const Json& req, std::vector<ChatMsg>& msgs, const Json*& tools, ChatOptions& opts,
                            std::string& err) {
    const Json* ms = req.get("messages");
    if (!ms || ms->type != Json::Arr || ms->a.empty()) { err = "missing or empty messages"; return false; }
    msgs.clear();
    for (const auto& m : ms->a) {
        ChatMsg cm;
        if (!chat_msg_from_json(m, cm, err)) return false;
        msgs.push_back(std::move(cm));
    }
    tools = nullptr;
    if (const Json* t = req.get("tools")) if (t->type == Json::Arr && !t->a.empty()) tools = t;
    opts = ChatOptions();
    read_controls(req, opts);
    if (const Json* k = req.get("chat_template_kwargs"); k && k->type == Json::Obj) {
        read_controls(*k, opts);
        if (const Json* d = k->get("current_date"); d && d->is_str()) opts.current_date = d->s;
    }
    return true;
}

ParsedAssistant parse_assistant_text(const std::string& body, bool think_prefilled) {
    ParsedAssistant r;
    std::string rest = body;
    if (think_prefilled) {
        r.has_reasoning = true;
        size_t c = rest.find("</think>");
        if (c == std::string::npos) { r.reasoning = rest; return r; }   // truncated inside the think block
        r.reasoning = rest.substr(0, c);
        rest = rest.substr(c + 8);
    }
    size_t tc = rest.find("<tool_call>");
    r.content = rest.substr(0, tc);
    while (tc != std::string::npos) {
        size_t close = rest.find("</tool_call>", tc);
        if (close == std::string::npos) { r.incomplete_tool_call = true; break; }
        std::string inner = rest.substr(tc + 11, close - (tc + 11));
        // "\n<function=NAME>\n" ( "<parameter=KEY>\nVALUE\n</parameter>\n" )* "</function>\n"
        size_t f = inner.find("<function=");
        size_t fe = (f == std::string::npos) ? f : inner.find(">", f);
        if (f != std::string::npos && fe != std::string::npos) {
            ParsedToolCall p;
            p.name = inner.substr(f + 10, fe - (f + 10));
            Json args; args.type = Json::Obj;
            size_t pos = fe + 1;
            while (true) {
                size_t ps = inner.find("<parameter=", pos);
                if (ps == std::string::npos) break;
                size_t pe = inner.find(">", ps);
                if (pe == std::string::npos) break;
                std::string key = inner.substr(ps + 11, pe - (ps + 11));
                size_t vs = pe + 1;
                if (vs < inner.size() && inner[vs] == '\r') ++vs;
                if (vs < inner.size() && inner[vs] == '\n') ++vs;
                size_t ve = inner.find("\n</parameter>", vs);
                if (ve == std::string::npos) ve = inner.find("</parameter>", vs);
                if (ve == std::string::npos) break;
                std::string val = inner.substr(vs, ve - vs);
                Json jv; std::string e2;
                if (!json_parse(val, jv, e2)) { jv = Json(); jv.type = Json::Str; jv.s = val; }
                args.o.emplace_back(key, std::move(jv));
                pos = ve + 1;
            }
            p.arguments_json = json_dumps(args);
            r.tool_calls.push_back(std::move(p));
        }
        tc = rest.find("<tool_call>", close + 12);
    }
    return r;
}

}  // namespace bfuzed
