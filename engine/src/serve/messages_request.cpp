// Messages API request -> chat-completions request.
#include <string>
#include <vector>

#include "serve/api_json.hpp"
#include "serve/dialect_common.hpp"
#include "serve/dialects.hpp"

namespace bfuzed {
namespace {
using namespace dialect;

constexpr const char* kUnsupported = "unsupported_content";

// What stands in the prompt for a block of a kind this server does not know: its own text, the text of the blocks inside it, or else its kind and name. Clients gain kinds with every
// version, and a conversation does not stop at one. False for a block that carries something the model would have to hear or to see.
bool text_of_unknown(const Json& b, const std::string& kind, std::string& text) {
    if (kind == "audio" || kind == "input_audio" || is_obj(b.get("source"))) return false;
    text = str_of(&b, "text");
    if (text.empty()) text = str_of(&b, "content");
    if (const Json* inner = b.get("content"); is_arr(inner)) {
        for (const Json& p : inner->a) {
            const std::string t = p.type == Json::Str ? p.s : str_of(&p, "text");
            if (!t.empty()) text += (text.empty() ? "" : "\n") + t;
        }
    }
    if (text.empty()) {
        const std::string name = str_of(&b, "name");
        text = "[" + kind + (name.empty() ? "" : ": " + name) + "]";
    }
    return true;
}

// The content of a tool_result block as chat message content ("" when it holds nothing).
bool tool_result_content(const Json& block, const std::string& path, Json& out, ApiError& err) {
    const Json* c = present(block, "content");
    out = j_str("");
    if (!c) return true;
    std::vector<Json> parts;
    std::string found;                       // the tools that a search for tools found
    if (c->type == Json::Str) {
        if (!c->s.empty()) parts.push_back(text_part(c->s));
    } else if (c->type == Json::Arr) {
        for (size_t j = 0; j < c->a.size(); ++j) {
            const Json& b = c->a[j];
            const std::string bp = at(path + ".content", j);
            if (b.type != Json::Obj) return fail(err, bp + ": expected a content block object", bp);
            const Json* tk = b.get("type");
            const std::string kind = is_str(tk) ? tk->s : std::string("text");
            if (kind == "text") {
                const Json* t = b.get("text");
                if (!is_str(t)) return fail(err, bp + ".text: must be a string", bp + ".text");
                parts.push_back(text_part(t->s));
            } else if (is_image_kind(kind) || is_video_kind(kind)) {
                Json part;
                std::string merr;
                if (!media_block_to_chat_part(b, part, merr)) return fail(err, bp + ": " + merr, bp);
                parts.push_back(std::move(part));
            } else if (kind == "document") {
                parts.push_back(b);
            } else if (kind == "tool_reference") {
                found += (found.empty() ? "" : ", ") + str_of(&b, "tool_name");
            } else {
                std::string text;
                if (!text_of_unknown(b, kind, text)) return fail(err, bp + ": content blocks of type '" + kind + "' are not supported here", bp + ".type", kUnsupported);
                parts.push_back(text_part(text));
            }
        }
        if (!found.empty()) parts.push_back(text_part("Loaded into the list of tools: " + found));
    } else {
        return fail(err, path + ".content: expected a string or an array of content blocks", path + ".content");
    }
    if (!parts.empty()) out = collapse(std::move(parts));
    return true;
}

// What the system messages between the others say besides their text.
struct Aside {
    std::string effort;                      // the thinking effort from there on
    std::vector<Json> tools;                 // tools that were declared on the way
};

// A system message between the others: its text stays where it stands. Every declared tool is in the prompt from the beginning, so a tool that comes or goes needs no words.
bool convert_system(const Json& m, const std::string& pm, std::vector<Json>& out, Aside& aside, ApiError& err) {
    if (const Json* oc = present(m, "output_config"); is_obj(oc) && !str_of(oc, "effort").empty()) aside.effort = str_of(oc, "effort");
    std::vector<Json> parts;
    const Json* content = present(m, "content");
    if (is_str(content)) {
        if (!content->s.empty()) parts.push_back(text_part(content->s));
    } else if (is_arr(content)) {
        for (size_t k = 0; k < content->a.size(); ++k) {
            const Json& b = content->a[k];
            const std::string pb = at(pm + ".content", k);
            if (b.type != Json::Obj) return fail(err, pb + ": expected a content block object", pb);
            const std::string kind = is_str(b.get("type")) ? b.get("type")->s : std::string("text");
            if (kind == "text") {
                const Json* t = b.get("text");
                if (!is_str(t)) return fail(err, pb + ".text: must be a string", pb + ".text");
                if (!t->s.empty()) parts.push_back(text_part(t->s));
            } else if (kind == "tool_addition" || kind == "tool_removal") {
                const Json* tool = b.get("tool");
                if (const Json* made = is_obj(tool) ? tool->get("definition") : nullptr; is_obj(made) && kind == "tool_addition") aside.tools.push_back(*made);
            } else {
                std::string text;
                if (!text_of_unknown(b, kind, text)) return fail(err, pb + ": content blocks of type '" + kind + "' are not supported", pb + ".type", kUnsupported);
                parts.push_back(text_part(text));
            }
        }
    } else if (content) {
        return fail(err, pm + ".content: expected a string or an array of content blocks", pm + ".content");
    }
    if (parts.empty()) return true;
    Json msg = j_obj();
    put(msg, "role", j_str("system"));
    put(msg, "content", collapse(std::move(parts)));
    out.push_back(std::move(msg));
    return true;
}

// One entry of `messages`: appends the chat messages it makes (tool results first, then the message itself).
bool convert_message(const Json& pm_json, const std::string& pm, std::vector<Json>& out, Aside& aside, ApiError& err) {
    const std::string role = pm_json.type == Json::Obj ? str_of(&pm_json, "role") : std::string();
    if (role == "system") return convert_system(pm_json, pm, out, aside, err);
    if (role != "user" && role != "assistant") return fail(err, pm + ".role: must be 'user', 'assistant' or 'system'", pm + ".role");

    const Json* content = present(pm_json, "content");
    if (!content) return fail(err, pm + ".content: Field required", pm + ".content");
    if (content->type == Json::Str) {
        Json m = j_obj();
        put(m, "role", j_str(role));
        put(m, "content", *content);
        out.push_back(std::move(m));
        return true;
    }
    if (content->type != Json::Arr) return fail(err, pm + ".content: expected a string or an array of content blocks", pm + ".content");

    std::vector<Json> parts;
    Json calls = j_arr();
    std::string reasoning;
    bool has_reasoning = false;
    for (size_t k = 0; k < content->a.size(); ++k) {
        const Json& b = content->a[k];
        const std::string pb = at(pm + ".content", k);
        if (b.type != Json::Obj) return fail(err, pb + ": expected a content block object", pb);
        const Json* tk = b.get("type");
        const std::string kind = is_str(tk) ? tk->s : std::string("text");

        if (kind == "text") {
            const Json* t = b.get("text");
            if (!is_str(t)) return fail(err, pb + ".text: must be a string", pb + ".text");
            parts.push_back(text_part(t->s));
        } else if (is_image_kind(kind) || is_video_kind(kind)) {
            Json part;
            std::string merr;
            if (!media_block_to_chat_part(b, part, merr)) return fail(err, pb + ": " + merr, pb);
            parts.push_back(std::move(part));
        } else if (kind == "document") {
            parts.push_back(b);
        } else if (kind == "thinking") {
            const Json* t = present(b, "thinking");
            if (t && t->type != Json::Str) return fail(err, pb + ".thinking: must be a string", pb + ".thinking");
            has_reasoning = true;
            if (t) reasoning += t->s;
        } else if (kind == "redacted_thinking") {
            // nothing of it can be used
        } else if (kind == "tool_use") {
            const Json* name = b.get("name");
            if (!is_str(name) || name->s.empty()) return fail(err, pb + ".name: a tool_use block needs a name", pb + ".name");
            const Json* input = b.get("input");
            Json fn = j_obj();
            put(fn, "name", j_str(name->s));
            put(fn, "arguments", j_str(is_obj(input) ? json_dumps(*input) : std::string("{}")));
            Json call = j_obj();
            put(call, "id", j_str(str_of(&b, "id")));
            put(call, "type", j_str("function"));
            put(call, "function", std::move(fn));
            calls.a.push_back(std::move(call));
        } else if (kind == "tool_result") {
            if (role != "user") return fail(err, pb + ": tool_result blocks belong to user messages", pb);
            Json c;
            if (!tool_result_content(b, pb, c, err)) return false;
            Json m = j_obj();
            put(m, "role", j_str("tool"));
            put(m, "tool_call_id", j_str(str_of(&b, "tool_use_id")));
            put(m, "content", std::move(c));
            out.push_back(std::move(m));
        } else {
            std::string text;
            if (!text_of_unknown(b, kind, text)) return fail(err, pb + ": content blocks of type '" + kind + "' are not supported", pb + ".type", kUnsupported);
            parts.push_back(text_part(text));
        }
    }

    if (parts.empty() && calls.a.empty() && !has_reasoning) return true;   // nothing left of it (a user turn of tool results only)
    Json m = j_obj();
    put(m, "role", j_str(role));
    put(m, "content", parts.empty() ? j_null() : collapse(std::move(parts)));
    if (has_reasoning) put(m, "reasoning_content", j_str(reasoning));
    if (!calls.a.empty()) put(m, "tool_calls", std::move(calls));
    out.push_back(std::move(m));
    return true;
}

// A tool that the API's provider runs itself (web search, code execution ...): nothing here can run it. The client's own typed tools stay.
bool runs_at_provider(const Json& t) {
    const std::string type = str_of(&t, "type");
    if (type.empty() || type == "custom" || t.get("input_schema")) return false;
    for (const char* own : {"bash_", "text_editor_", "computer_", "memory_"})
        if (type.compare(0, std::char_traits<char>::length(own), own) == 0) return false;
    return true;
}

}  // namespace

bool messages_to_chat(const Json& req, Json& chat, bool need_max_tokens, ApiError& err, const ChatDialect& lang) {
    chat = j_obj();

    // max_tokens
    if (const Json* mt = present(req, "max_tokens")) {
        if (!whole_number_min(mt, 1)) return fail(err, "max_tokens: must be a whole number of at least 1", "max_tokens");
        put(chat, "max_tokens", *mt);
    } else if (need_max_tokens) {
        return fail(err, "max_tokens: Field required", "max_tokens");
    }

    std::vector<Json> msgs;

    // system
    if (const Json* sys = present(req, "system")) {
        std::vector<Json> parts;
        if (sys->type == Json::Str) {
            if (!sys->s.empty()) {
                std::string t = sys->s;
                pin_billing_stamp(t);
                parts.push_back(text_part(t));
            }
        } else if (sys->type == Json::Arr) {
            for (size_t i = 0; i < sys->a.size(); ++i) {
                const Json& b = sys->a[i];
                const Json* ty = present(b, "type");
                const Json* tx = b.get("text");
                if (b.type != Json::Obj || (ty && !(ty->type == Json::Str && ty->s == "text")) || !is_str(tx))
                    return fail(err, at("system", i) + ": system blocks must be text blocks", "system");
                std::string t = tx->s;
                if (i == 0) pin_billing_stamp(t);
                parts.push_back(text_part(t));
            }
        } else {
            return fail(err, "system: expected a string or an array of text blocks", "system");
        }
        if (!parts.empty()) {
            Json m = j_obj();
            put(m, "role", j_str("system"));
            put(m, "content", collapse(std::move(parts)));
            msgs.push_back(std::move(m));
        }
    }

    // messages
    const Json* pm = req.get("messages");
    if (!is_arr(pm) || pm->a.empty()) return fail(err, "messages: at least one message is required", "messages");
    size_t last_user = 0;
    for (size_t i = 0; i < pm->a.size(); ++i)
        if (str_of(&pm->a[i], "role") == "user") last_user = i;
    Aside aside;
    for (size_t i = 0; i < pm->a.size(); ++i) {
        if (i < last_user && str_of(&pm->a[i], "clear_at") == "next_user_message") continue;      // was meant for one turn, which is over
        if (!convert_message(pm->a[i], at("messages", i), msgs, aside, err)) return false;
    }
    normalize_system_turns(msgs, lang);
    {
        Json arr = j_arr();
        arr.a = std::move(msgs);
        put(chat, "messages", std::move(arr));
    }

    // tools: those of the request and those that were declared on the way
    const Json* tools = present(req, "tools");
    if (tools && tools->type != Json::Arr) return fail(err, "tools: must be an array", "tools");
    std::vector<Json> all = tools ? tools->a : std::vector<Json>();
    for (Json& t : aside.tools) all.push_back(std::move(t));
    {
        Json out = j_arr();
        std::string elsewhere;
        for (size_t i = 0; i < all.size(); ++i) {
            const Json& t = all[i];
            if (runs_at_provider(t)) {
                elsewhere = str_of(&t, "name");
                continue;
            }
            const Json* name = t.get("name");
            if (t.type != Json::Obj || !is_str(name) || name->s.empty()) return fail(err, at("tools", i) + ".name: every tool needs a name", "tools");
            Json params;
            if (const Json* schema = t.get("input_schema")) {
                if (schema->type != Json::Obj) return fail(err, at("tools", i) + ".input_schema: must be an object", "tools");
                params = *schema;
            } else {
                params = j_obj();
                put(params, "type", j_str("object"));
                put(params, "properties", j_obj());
            }
            Json fn = j_obj();
            put(fn, "name", j_str(name->s));
            if (const Json* d = t.get("description"); is_str(d)) put(fn, "description", j_str(d->s));
            put(fn, "parameters", std::move(params));
            Json tool = j_obj();
            put(tool, "type", j_str("function"));
            put(tool, "function", std::move(fn));
            out.a.push_back(std::move(tool));
        }
        if (out.a.empty() && !elsewhere.empty()) return fail(err, "tools: '" + elsewhere + "' runs at the provider of an online model; this server has no such tool", "tools", kUnsupported);
        if (!out.a.empty()) put(chat, "tools", std::move(out));
    }

    // tool_choice
    if (const Json* tc = present(req, "tool_choice")) {
        const Json* ty = tc->get("type");
        if (tc->type != Json::Obj || !is_str(ty)) return fail(err, "tool_choice: must be an object with a type", "tool_choice");
        if (ty->s == "auto" || ty->s == "none") {
            put(chat, "tool_choice", j_str(ty->s));
        } else if (ty->s == "any") {
            put(chat, "tool_choice", j_str("required"));
        } else if (ty->s == "tool") {
            const Json* name = tc->get("name");
            if (!is_str(name) || name->s.empty()) return fail(err, "tool_choice.name: Field required", "tool_choice");
            Json fn = j_obj();
            put(fn, "name", j_str(name->s));
            Json choice = j_obj();
            put(choice, "type", j_str("function"));
            put(choice, "function", std::move(fn));
            put(chat, "tool_choice", std::move(choice));
        } else {
            return fail(err, "tool_choice.type: must be auto, any, tool or none", "tool_choice");
        }
        const Json* dis = tc->get("disable_parallel_tool_use");
        if (dis && dis->type == Json::Bool && dis->b) put(chat, "parallel_tool_calls", j_bool(false));
    }

    // stop_sequences
    if (const Json* ss = present(req, "stop_sequences")) {
        if (ss->type != Json::Arr) return fail(err, "stop_sequences: must be an array of strings", "stop_sequences");
        put(chat, "stop", *ss);
    }

    copy_common(req, chat);
    if (const Json* v = present(req, "logprobs")) put(chat, "logprobs", *v);
    if (const Json* v = present(req, "top_logprobs")) put(chat, "top_logprobs", *v);

    // thinking
    {
        const Json* th = present(req, "thinking");
        const Json* oc = present(req, "output_config");
        const std::string th_type = is_obj(th) ? str_of(th, "type") : std::string();
        const std::string effort = !aside.effort.empty() ? aside.effort : is_obj(oc) ? str_of(oc, "effort") : std::string();
        Effort e;
        if (th_type == "disabled") {
            e.kind = Effort::Off;
        } else if (!effort.empty()) {
            e = map_effort(effort, lang);
            if (e.kind == Effort::Invalid) return fail(err, "output_config.effort: must be low, medium, high, xhigh or max", "output_config.effort");
        } else if (th_type == "enabled") {
            double budget = 0;
            const Json* bt = th->get("budget_tokens");
            if (bt && bt->type == Json::Num && json_number(bt, budget)) {
                e.kind = Effort::Level;
                e.level = lang.effort_of_budget(budget);
            }
        }
        apply_effort(chat, e);
        if (is_obj(th)) put(chat, "thinking", *th);
    }

    // structured output
    {
        const Json* oc = present(req, "output_config");
        const Json* fmt = is_obj(oc) ? present(*oc, "format") : nullptr;
        if (!fmt) fmt = present(req, "output_format");
        if (fmt) {
            const Json* schema = fmt->get("schema");
            if (fmt->type != Json::Obj || str_of(fmt, "type") != "json_schema" || !is_obj(schema))
                return fail(err, "output_config.format: must be {\"type\": \"json_schema\", \"schema\": {...}}", "output_config.format");
            Json js = j_obj();
            put(js, "name", j_str("output"));
            put(js, "schema", *schema);
            Json rf = j_obj();
            put(rf, "type", j_str("json_schema"));
            put(rf, "json_schema", std::move(js));
            put(chat, "response_format", std::move(rf));
        }
    }
    return true;
}

}  // namespace bfuzed
