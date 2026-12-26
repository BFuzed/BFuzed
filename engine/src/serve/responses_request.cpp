// OpenAI Responses request -> chat-completions request.
#include <set>
#include <string>
#include <vector>

#include "serve/api_json.hpp"
#include "serve/base64.hpp"
#include "serve/dialect_common.hpp"
#include "serve/dialects.hpp"

namespace bfuzed {
namespace {
using namespace dialect;

constexpr const char* kUnsupportedParam = "unsupported_parameter";

// ------------------------------------------------------------------------------------------------------------------------------ content

// Content of a message / tool output / instructions: text parts, pictures, videos and files as chat content (a plain string when it is one text part).
bool content_of(const Json* v, const std::string& param, Json& out, ApiError& err) {
    if (!v || v->type == Json::Null) { out = j_str(""); return true; }
    if (v->type == Json::Str) { out = *v; return true; }
    if (v->type != Json::Arr) return fail(err, "expected a string or an array of content parts", param);

    std::vector<Json> parts;
    for (size_t j = 0; j < v->a.size(); ++j) {
        const Json& p = v->a[j];
        const std::string pj = at(param, j);
        if (p.type == Json::Str) { parts.push_back(text_part(p.s)); continue; }
        if (p.type != Json::Obj) return fail(err, "expected a content part object", pj);
        const std::string kind = str_of(&p, "type");
        if (kind == "input_text" || kind == "output_text" || kind == "text" || kind == "summary_text" || kind == "reasoning_text") {
            const Json* t = present(p, "text");
            if (t && t->type != Json::Str) return fail(err, "text must be a string", pj + ".text");
            parts.push_back(text_part(t ? t->s : std::string()));
        } else if (kind == "refusal") {
            parts.push_back(text_part(str_of(&p, "refusal")));
        } else if (is_image_kind(kind) || is_video_kind(kind)) {
            Json part;
            std::string merr;
            if (!media_block_to_chat_part(p, part, merr)) return fail(err, merr + "; this server keeps no files", pj, kUnsupportedParam);
            parts.push_back(std::move(part));
        } else if (kind == "input_file") {
            parts.push_back(p);
        } else {
            return fail(err, "content parts of type '" + kind + "' are not supported (text, images, videos and files are)", pj + ".type", kUnsupportedParam);
        }
    }
    out = parts.empty() ? j_str("") : collapse(std::move(parts));
    return true;
}

bool has_content(const Json& msg) {
    const Json* c = msg.get("content");
    if (!c) return false;
    if (c->type == Json::Str) return !c->s.empty();
    if (c->type == Json::Arr) return !c->a.empty();
    return c->type != Json::Null;
}

bool has_tool_calls(const Json& msg) {
    const Json* t = msg.get("tool_calls");
    return t && t->type == Json::Arr && !t->a.empty();
}

// ------------------------------------------------------------------------------------------------------------------------------ the conversation

struct Conversation {
    std::vector<Json> msgs;
    int open = -1;                        // index of the assistant message the next call joins (-1: none)
    std::vector<std::string> reasoning;   // texts of reasoning items waiting for the turn they belong to
    int generated_ids = 0;
    bool compaction_skipped = false;

    std::string take_reasoning() {
        std::string all;
        for (const std::string& r : reasoning) all += r;
        reasoning.clear();
        return all;
    }
    void drop_turn() { open = -1; reasoning.clear(); }
    // A new assistant message that becomes the open turn; the waiting reasoning goes into it.
    void begin_turn(Json content) {
        Json m = j_obj();
        put(m, "role", j_str("assistant"));
        put(m, "content", std::move(content));
        if (!reasoning.empty()) put(m, "reasoning_content", j_str(take_reasoning()));
        msgs.push_back(std::move(m));
        open = static_cast<int>(msgs.size()) - 1;
    }
};

bool decode_encrypted(const std::string& enc, std::string& text) {
    static const std::string kTag = "reasoning:";
    std::string raw;
    if (!base64_decode(enc.substr(kTag.size()), raw)) return false;
    Json j;
    std::string perr;
    if (!json_parse(raw, j, perr) || j.type != Json::Obj) return false;
    const Json* t = j.get("text");
    if (!is_str(t)) return false;
    text = t->s;
    return true;
}

bool add_reasoning(Conversation& cv, const Json& item, const std::string& pi, ApiError& err) {
    const Json* c = present(item, "content");
    if (c && c->type != Json::Arr) return fail(err, "reasoning content must be an array", pi + ".content");
    std::string text;
    if (c) {
        for (const Json& p : c->a) {
            if (p.type != Json::Obj) continue;
            const std::string t = str_of(&p, "type");
            if (t == "reasoning_text" || t == "text") text += str_of(&p, "text");
        }
    }
    if (text.empty()) {
        const std::string enc = str_of(&item, "encrypted_content");
        if (enc.compare(0, 10, "reasoning:") == 0 && !decode_encrypted(enc, text))
            return fail(err, "this reasoning item's encrypted_content is damaged", pi + ".encrypted_content", "invalid_encrypted_content");
    }
    if (text.empty()) return true;
    if (cv.open >= 0) {
        const Json& turn = cv.msgs[static_cast<size_t>(cv.open)];
        if (has_tool_calls(turn) || has_content(turn)) cv.open = -1;   // a new model turn starts here
    }
    cv.reasoning.push_back(text);
    return true;
}

bool add_call(Conversation& cv, const Json& item, const std::string& kind, const std::string& pi, ApiError& err) {
    const Json* nm = item.get("name");
    if (!is_str(nm) || nm->s.empty()) return fail(err, "a function_call needs a name", pi + ".name");
    std::string name = nm->s;
    const std::string ns = str_of(&item, "namespace");
    if (!ns.empty()) name = ns + "." + name;

    std::string id = str_of(&item, "call_id");
    if (!is_str(item.get("call_id"))) id = "call_" + std::to_string(++cv.generated_ids);

    std::string args;
    if (kind == "custom_tool_call") {
        Json o = j_obj();
        put(o, "input", j_str(str_of(&item, "input")));
        args = json_dumps(o);
    } else {
        const Json* a = present(item, "arguments");
        if (!a) args = "{}";
        else if (a->type == Json::Str) args = a->s.empty() ? std::string("{}") : a->s;
        else args = json_dumps(*a);
    }

    if (cv.open < 0 || !cv.reasoning.empty()) cv.begin_turn(j_str(""));
    Json fn = j_obj();
    put(fn, "name", j_str(name));
    put(fn, "arguments", j_str(args));
    Json call = j_obj();
    put(call, "id", j_str(id));
    put(call, "type", j_str("function"));
    put(call, "function", std::move(fn));
    Json& turn = cv.msgs[static_cast<size_t>(cv.open)];
    const Json* have = turn.get("tool_calls");
    if (!have) put(turn, "tool_calls", j_arr());
    for (auto& kv : turn.o)
        if (kv.first == "tool_calls") kv.second.a.push_back(std::move(call));
    return true;
}

bool add_call_output(Conversation& cv, const Json& item, const std::string& pi, ApiError& err) {
    Json content;
    const Json* out = present(item, "output");
    if (!out) {
        content = j_str("");
    } else if (out->type == Json::Obj) {
        const std::string t = str_of(out, "type");
        if (is_image_kind(t) || t == "input_text" || t == "input_file") {
            Json one = j_arr();
            one.a.push_back(*out);
            if (!content_of(&one, pi + ".output", content, err)) return false;
        } else {
            content = j_str(json_dumps(*out));
        }
    } else if (!content_of(out, pi + ".output", content, err)) {
        return false;
    }
    Json m = j_obj();
    put(m, "role", j_str("tool"));
    put(m, "tool_call_id", j_str(str_of(&item, "call_id")));
    put(m, "content", std::move(content));
    cv.msgs.push_back(std::move(m));
    cv.drop_turn();
    return true;
}

bool add_message(Conversation& cv, const Json& item, const std::string& pi, ApiError& err) {
    const std::string role = str_of(&item, "role");
    if (role != "user" && role != "assistant" && role != "system" && role != "developer")
        return fail(err, "unknown message role '" + role + "'", pi + ".role");
    Json content;
    if (!content_of(item.get("content"), pi + ".content", content, err)) return false;
    if (role == "assistant") {
        cv.begin_turn(std::move(content));
        return true;
    }
    cv.drop_turn();
    Json m = j_obj();
    put(m, "role", j_str(role == "developer" ? "system" : role));
    put(m, "content", std::move(content));
    cv.msgs.push_back(std::move(m));
    return true;
}

bool convert_input(const Json& input, Conversation& cv, ApiError& err) {
    for (size_t i = 0; i < input.a.size(); ++i) {
        const Json& item = input.a[i];
        const std::string pi = at("input", i);
        if (item.type != Json::Obj) return fail(err, "expected an input item object", pi);
        const Json* ty = item.get("type");
        const std::string kind = is_str(ty) ? ty->s : (item.get("role") ? std::string("message") : std::string());

        if (kind == "message") {
            if (!add_message(cv, item, pi, err)) return false;
        } else if (kind == "reasoning") {
            if (!add_reasoning(cv, item, pi, err)) return false;
        } else if (kind == "function_call" || kind == "custom_tool_call") {
            if (!add_call(cv, item, kind, pi, err)) return false;
        } else if (kind == "function_call_output" || kind == "custom_tool_call_output") {
            if (!add_call_output(cv, item, pi, err)) return false;
        } else if (kind == "item_reference") {
            return fail(err, "item references need stored responses, and this server keeps none: send the items themselves", pi, kUnsupportedParam);
        } else if (kind == "additional_tools") {
            // nothing to do
        } else if (kind == "compaction" || kind == "context_compaction") {
            cv.drop_turn();
            cv.compaction_skipped = true;
        } else {
            return fail(err, "input items of type '" + kind + "' are not supported", pi + ".type", kUnsupportedParam);
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------------------------------------ tools

struct ToolsOut {
    std::vector<Json> list;
    ResponsesMeta* meta = nullptr;
    bool groups = false;                     // ChatDialect::tool_groups
};

bool add_tool(ToolsOut& out, const Json& t, const std::string& param, const std::string& ns, const std::string& ns_desc, ApiError& err) {
    const Json* nm = t.get("name");
    if (!is_str(nm) || nm->s.empty()) return fail(err, "a tool needs a name", param + ".name");
    const std::string flat = ns.empty() ? nm->s : ns + "." + nm->s;
    const bool custom = str_of(&t, "type") == "custom";

    std::string desc = str_of(&t, "description");
    if (!ns_desc.empty() && !out.groups) desc = desc.empty() ? ns_desc : ns_desc + "\n\n" + desc;

    Json params;
    if (custom) {
        const Json* f = t.get("format");
        if (is_obj(f) && str_of(f, "type") == "grammar" && is_str(f->get("definition")))
            desc += "\n\nThe input must follow this " + str_of(f, "syntax") + " grammar:\n" + f->get("definition")->s;
        Json input = j_obj();
        put(input, "type", j_str("string"));
        put(input, "description", j_str("the raw input"));
        Json props = j_obj();
        put(props, "input", std::move(input));
        params = j_obj();
        put(params, "type", j_str("object"));
        put(params, "properties", std::move(props));
        Json req = j_arr();
        req.a.push_back(j_str("input"));
        put(params, "required", std::move(req));
    } else if (const Json* p = present(t, "parameters")) {
        if (p->type != Json::Obj) return fail(err, "tool \"" + flat + "\": \"parameters\" must be an object (its JSON schema)", param + ".parameters");
        params = *p;
    } else {
        params = j_obj();
        put(params, "type", j_str("object"));
        put(params, "properties", j_obj());
    }

    Json fn = j_obj();
    put(fn, "name", j_str(flat));
    put(fn, "description", j_str(desc));
    put(fn, "parameters", std::move(params));
    Json tool = j_obj();
    put(tool, "type", j_str("function"));
    put(tool, "function", std::move(fn));
    if (!ns.empty() && out.groups) {
        Json group = j_obj();
        put(group, "name", j_str(ns));
        put(group, "description", j_str(ns_desc));
        put(tool, "group", std::move(group));
    }
    out.list.push_back(std::move(tool));

    ResponsesMeta::ToolName n;
    n.ns = ns;
    n.name = nm->s;
    n.custom = custom;
    out.meta->names[flat] = n;
    return true;
}

bool convert_tools(const Json& tools, ToolsOut& out, ApiError& err) {
    if (tools.type != Json::Arr) return fail(err, "tools must be an array", "tools");
    for (size_t i = 0; i < tools.a.size(); ++i) {
        const Json& t = tools.a[i];
        const std::string pt = at("tools", i);
        if (t.type != Json::Obj) return fail(err, "expected a tool object", pt);
        const Json* ty = t.get("type");
        if (!is_str(ty)) return fail(err, "a tool needs a type", pt + ".type");
        if (ty->s == "function" || ty->s == "custom") {
            if (!add_tool(out, t, pt, "", "", err)) return false;
        } else if (ty->s == "namespace") {
            const Json* nm = t.get("name");
            if (!is_str(nm) || nm->s.empty()) return fail(err, "a namespace needs a name", pt + ".name");
            const std::string desc = str_of(&t, "description");
            const Json* members = present(t, "tools");
            if (!members) continue;
            if (members->type != Json::Arr) return fail(err, "namespace tools must be an array", pt + ".tools");
            for (size_t j = 0; j < members->a.size(); ++j) {
                const Json& m = members->a[j];
                const std::string pm = at(pt + ".tools", j);
                const Json* mt = m.type == Json::Obj ? m.get("type") : nullptr;
                const std::string mk = is_str(mt) ? mt->s : std::string("function");
                if (m.type != Json::Obj || (mk != "function" && mk != "custom")) return fail(err, "a namespace holds function tools", pm);
                if (!add_tool(out, m, pm, nm->s, desc, err)) return false;
            }
        }
        // other types (hosted tools) are ignored
    }
    return true;
}

std::string flat_name(const Json* entry) {
    const std::string name = str_of(entry, "name");
    const std::string ns = str_of(entry, "namespace");
    return ns.empty() ? name : ns + "." + name;
}

bool convert_tool_choice(const Json& tc, ToolsOut& tools, Json& chat_choice, ApiError& err) {
    if (tc.type == Json::Str) {
        if (tc.s != "auto" && tc.s != "none" && tc.s != "required") return fail(err, "tool_choice: must be auto, none or required", "tool_choice");
        chat_choice = tc;
        return true;
    }
    if (tc.type != Json::Obj) return fail(err, "tool_choice: must be a string or an object", "tool_choice");
    const std::string type = str_of(&tc, "type");
    if (type == "function" || type == "custom") {
        std::string name = str_of(&tc, "name");
        if (name.empty()) name = str_of(tc.get("function"), "name");
        if (name.empty()) return fail(err, "tool_choice.name: Field required", "tool_choice");
        const std::string ns = str_of(&tc, "namespace");
        Json fn = j_obj();
        put(fn, "name", j_str(ns.empty() ? name : ns + "." + name));
        chat_choice = j_obj();
        put(chat_choice, "type", j_str("function"));
        put(chat_choice, "function", std::move(fn));
        return true;
    }
    if (type == "allowed_tools") {
        const std::string mode = str_of(&tc, "mode");
        if (mode != "auto" && mode != "required") return fail(err, "allowed_tools mode must be auto or required", "tool_choice.mode");
        const Json* list = tc.get("tools");
        if (!is_arr(list) || list->a.empty()) return fail(err, "allowed_tools needs a non-empty list of tools", "tool_choice.tools");
        std::set<std::string> chosen;
        for (size_t i = 0; i < list->a.size(); ++i) {
            const Json& e = list->a[i];
            const std::string pe = at("tool_choice.tools", i);
            if (e.type != Json::Obj || str_of(&e, "name").empty()) return fail(err, "expected a named function or custom tool", pe);
            const std::string flat = flat_name(&e);
            if (!tools.meta->names.count(flat)) return fail(err, "the allowed tool must match a tool declared in this request", pe);
            chosen.insert(flat);
        }
        std::vector<Json> kept;
        for (Json& t : tools.list)
            if (chosen.count(str_of(t.get("function"), "name"))) kept.push_back(std::move(t));
        tools.list = std::move(kept);
        chat_choice = j_str(mode);
        return true;
    }
    return fail(err, "tool_choice.type: must be function, custom or allowed_tools", "tool_choice.type");
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------- entry

bool responses_to_chat(const Json& req, Json& chat, ResponsesMeta& meta, ApiError& err, const ChatDialect& lang) {
    chat = j_obj();
    meta = ResponsesMeta();

    if (const Json* v = present(req, "previous_response_id"))
        if (!(v->type == Json::Str && v->s.empty()))
            return fail(err, "this server keeps no responses (stateless): send the whole conversation in input instead of previous_response_id", "previous_response_id", kUnsupportedParam);
    if (present(req, "conversation"))
        return fail(err, "this server keeps no conversations (stateless): send the whole conversation in input", "conversation", kUnsupportedParam);
    if (const Json* v = present(req, "background"))
        if (v->type == Json::Bool && v->b) return fail(err, "background responses are not supported: use stream or wait for the answer", "background", kUnsupportedParam);
    if (present(req, "prompt"))
        return fail(err, "stored prompt templates are not supported: send instructions and input", "prompt", kUnsupportedParam);

    if (const Json* mo = present(req, "max_output_tokens")) {
        if (!whole_number_min(mo, 1)) return fail(err, "max_output_tokens must be a positive whole number", "max_output_tokens");
        put(chat, "max_tokens", *mo);
    }
    if (const Json* r = present(req, "reasoning"))
        if (r->type != Json::Obj) return fail(err, "reasoning must be an object", "reasoning");

    Conversation cv;

    if (const Json* ins = present(req, "instructions")) {
        Json c;
        if (!content_of(ins, "instructions", c, err)) return false;
        if (!(c.type == Json::Str && c.s.empty())) {
            Json m = j_obj();
            put(m, "role", j_str("system"));
            put(m, "content", std::move(c));
            cv.msgs.push_back(std::move(m));
        }
    }

    // input
    const Json* in = present(req, "input");
    Json single;
    if (!in) return fail(err, "input is required: a string or an array of input items", "input", "missing_required_parameter");
    if (in->type == Json::Str) {
        Json item = j_obj();
        put(item, "type", j_str("message"));
        put(item, "role", j_str("user"));
        put(item, "content", *in);
        single = j_arr();
        single.a.push_back(std::move(item));
        in = &single;
    } else if (in->type != Json::Arr) {
        return fail(err, "input must be a string or an array of input items", "input");
    }
    if (!convert_input(*in, cv, err)) return false;
    if (cv.compaction_skipped) {
        bool any = false;
        for (const Json& m : cv.msgs)
            if (str_of(&m, "role") != "system" && (has_tool_calls(m) || has_content(m))) any = true;
        if (!any)
            return fail(err, "no conversation remains after skipping unreadable compaction history; resend readable history or send a new message", "input", kUnsupportedParam);
    }
    if (cv.msgs.empty()) return fail(err, "input: at least one item is required", "input");
    normalize_system_turns(cv.msgs, lang);
    {
        Json arr = j_arr();
        arr.a = std::move(cv.msgs);
        put(chat, "messages", std::move(arr));
    }

    // tools and tool_choice
    ToolsOut tools;
    tools.meta = &meta;
    tools.groups = lang.tool_groups();
    if (const Json* t = present(req, "tools"))
        if (!convert_tools(*t, tools, err)) return false;
    if (const Json* tc = present(req, "tool_choice")) {
        Json choice;
        if (!convert_tool_choice(*tc, tools, choice, err)) return false;
        put(chat, "tool_choice", std::move(choice));
    }
    if (!tools.list.empty()) {
        Json arr = j_arr();
        arr.a = std::move(tools.list);
        put(chat, "tools", std::move(arr));
    }
    if (const Json* v = present(req, "parallel_tool_calls")) put(chat, "parallel_tool_calls", *v);

    // text.format
    if (const Json* text = present(req, "text")) {
        if (text->type != Json::Obj) return fail(err, "text must be an object", "text");
        if (const Json* fmt = present(*text, "format")) {
            if (fmt->type != Json::Obj) return fail(err, "text.format must be an object", "text.format");
            const Json* ft = present(*fmt, "type");
            const std::string type = ft ? (ft->type == Json::Str ? ft->s : std::string("?")) : std::string("text");
            if (type == "json_object") {
                Json rf = j_obj();
                put(rf, "type", j_str("json_object"));
                put(chat, "response_format", std::move(rf));
            } else if (type == "json_schema") {
                Json js = j_obj();
                for (const char* k : {"name", "schema", "strict", "description"})
                    if (const Json* v = present(*fmt, k)) put(js, k, *v);
                Json rf = j_obj();
                put(rf, "type", j_str("json_schema"));
                put(rf, "json_schema", std::move(js));
                put(chat, "response_format", std::move(rf));
            } else if (type != "text") {
                return fail(err, "text.format.type must be text, json_object or json_schema", "text.format.type");
            }
        }
    }

    // thinking effort
    {
        const Json* r = present(req, "reasoning");
        const std::string effort = r ? str_of(r, "effort") : std::string();
        if (!effort.empty()) {
            const Effort e = map_effort(effort, lang);
            if (e.kind == Effort::Invalid)
                return fail(err, "unknown reasoning effort '" + effort + "': use none, low, medium, high or xhigh", "reasoning.effort");
            apply_effort(chat, e);
        }
        const std::string top = str_of(&req, "reasoning_effort");
        if (!top.empty() && !chat.get("reasoning_effort") && !chat.get("enable_thinking")) {
            const Effort e = map_effort(top, lang);
            if (e.kind == Effort::Invalid) return fail(err, "unknown reasoning effort '" + top + "': use none, low, medium, high or xhigh", "reasoning_effort");
            apply_effort(chat, e);
        }
    }

    copy_common(req, chat);

    // include / logprobs
    bool want_logprobs = false;
    if (const Json* inc = present(req, "include")) {
        if (inc->type == Json::Arr) {
            for (const Json& s : inc->a) {
                if (s.type != Json::Str) continue;
                if (s.s == "reasoning.encrypted_content") meta.encrypted_reasoning = true;
                if (s.s == "message.output_text.logprobs") want_logprobs = true;
            }
        }
    }
    double top_n = 0;
    if (const Json* tl = present(req, "top_logprobs")) {
        if (!whole_number_min(tl, 0, &top_n) || top_n > 20) return fail(err, "top_logprobs must be a whole number from 0 to 20", "top_logprobs");
        meta.top_logprobs = *tl;
    }
    if (want_logprobs) {
        put(chat, "logprobs", j_bool(true));
        put(chat, "top_logprobs", j_int(static_cast<long long>(top_n)));
    }

    // what the response object echoes
    if (const Json* v = present(req, "instructions")) meta.instructions = *v;
    meta.tools = req.get("tools") ? *req.get("tools") : j_arr();
    meta.tool_choice = req.get("tool_choice") ? *req.get("tool_choice") : j_str("auto");
    if (const Json* v = req.get("text"); is_obj(v)) meta.text = *v;
    if (const Json* v = req.get("reasoning"); is_obj(v)) meta.reasoning = *v;
    {
        const Json* md = req.get("metadata");
        meta.metadata = is_obj(md) ? *md : j_obj();
    }
    if (const Json* v = req.get("temperature")) meta.temperature = *v;
    if (const Json* v = req.get("top_p")) meta.top_p = *v;
    if (const Json* v = req.get("max_output_tokens")) meta.max_output_tokens = *v;
    {
        const Json* pc = req.get("parallel_tool_calls");
        meta.parallel_tool_calls = (pc && pc->type == Json::Bool) ? *pc : j_bool(true);
    }
    return true;
}

}  // namespace bfuzed
