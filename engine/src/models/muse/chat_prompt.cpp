// The prompt of Muse Glimmer: the creators' chat_template.jinja written out, macro by macro. Control tokens are placed by id and the text between two of them is encoded as plain text in one
// piece, so the ids are the template's, and text of a caller cannot become a control token (the template breaks a "<|" inside each content part; one split over two parts would pass it).
#include "models/muse/chat_prompt.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>

namespace bfuzed::muse {
namespace {
const char kInvokeOpen[] = "<atem:function_calls>\n<atem:invoke name=\"", kInvokeClose[] = "</atem:invoke>\n</atem:function_calls>";

std::string replaced(const std::string& s, const std::string& from, const std::string& to) {
    std::string out;
    size_t at = 0;
    for (size_t p; (p = s.find(from, at)) != std::string::npos; at = p + from.size()) out.append(s, at, p - at) += to;
    return at ? out.append(s, at, std::string::npos) : s;
}

// Python's truth of a value; an absent one is false.
bool truthy(const Json* v) {
    if (!v) return false;
    switch (v->type) {
        case Json::Null: return false;
        case Json::Bool: return v->b;
        case Json::Num: return std::strtod(v->s.c_str(), nullptr) != 0.0;
        case Json::Str: return !v->s.empty();
        case Json::Arr: return !v->a.empty();
        case Json::Obj: return !v->o.empty();
    }
    return false;
}
bool is_false(const Json* v) { return v && v->type == Json::Bool && !v->b; }
const Json& function_of(const Json& tool) { const Json* f = tool.get("function"); return f ? *f : tool; }
std::string text_of(const Json* v) { return !v ? std::string() : v->is_str() ? v->s : json_dumps(*v); }
std::string json_text(const std::string& s) { return escaped_text(json_quote(s)); }

// One function of the tool list, as the model was trained to read it.
std::string function_line(const std::string& name, const Json& fn, bool deferred) {
    std::string desc = truthy(fn.get("description")) ? text_of(fn.get("description")) : std::string();
    if (deferred) return "\n{\"name\": " + json_text(name) + ", \"description\": " + json_text(desc + " [deferred: use tool_search to load full schema]") + ", \"defer_loading\": true}";
    const Json* p = fn.get("parameters");
    std::string schema = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    if (truthy(p)) {
        schema = json_dumps(*p);
        if (p->type == Json::Obj && !p->get("additionalProperties")) schema = schema.substr(0, schema.size() - 1) + ", \"additionalProperties\": false}";
    }
    return "\n{\"name\": " + json_text(name) + ", \"description\": " + json_text(desc) + ", \"parameters\": " + escaped_text(schema) + "}";
}

bool is_namespace(const Json& tool) { const Json* t = tool.get("type"); return t && t->is_str() && t->s == "namespace"; }

// Tools that name their group (ChatDialect::tool_groups) as the namespaces the template knows: {type: namespace, name, description, tools: [functions without the group in their names]}.
Json with_namespaces(const Json& tools) {
    Json out;
    out.type = Json::Arr;
    for (const Json& t : tools.a) {
        const Json* g = t.get("group");
        const std::string name = g ? text_of(g->get("name")) : std::string();
        if (name.empty() || text_of(function_of(t).get("name")).rfind(name + ".", 0) != 0) { out.a.push_back(t); continue; }
        if (out.a.empty() || !is_namespace(out.a.back()) || text_of(out.a.back().get("name")) != name) {
            Json ns = *g, type, list;
            type.type = Json::Str;
            type.s = "namespace";
            list.type = Json::Arr;
            ns.o.emplace_back("type", type);
            ns.o.emplace_back("tools", list);
            out.a.push_back(std::move(ns));
        }
        Json fn = function_of(t);
        for (auto& kv : fn.o) if (kv.first == "name") kv.second.s.erase(0, name.size() + 1);
        out.a.back().o.back().second.a.push_back(std::move(fn));
    }
    return out;
}

std::string tool_definitions(const Json& tools) {
    std::string meta, functions;
    bool loose = false;
    for (const Json& tool : tools.a) {
        if (!is_namespace(tool)) {
            const Json& fn = function_of(tool);
            if (!loose) meta += "\n{\"name\": \"\", \"description\": \"\"}";
            loose = true;
            functions += function_line(text_of(fn.get("name")), fn, truthy(fn.get("defer_loading")));
            continue;
        }
        const std::string name = text_of(tool.get("name"));
        const bool deferred = truthy(tool.get("defer_loading"));
        std::string desc = truthy(tool.get("description")) ? text_of(tool.get("description")) : std::string();
        static const std::vector<Json> none;
        const Json* list = tool.get("tools");
        const std::vector<Json>& members = truthy(list) ? list->a : none;
        bool some_deferred = false, some_not = false;
        for (const Json& m : members) (is_false(function_of(m).get("defer_loading")) ? some_not : some_deferred) = true;
        if (deferred) desc += std::string(desc.empty() ? "" : " ") + "[deferred: use tool_search to discover functions]";
        meta += "\n{\"name\": " + json_text(name) + ", \"description\": " + json_text(desc) + (deferred ? ", \"has_deferred_functions\": true}" : "}");
        for (const Json& m : members) {
            const Json& fn = function_of(m);
            const bool eager = some_deferred && some_not && is_false(fn.get("defer_loading"));   // of a deferred namespace only the functions that say they are not
            if (!deferred || eager) functions += function_line(name + "." + text_of(fn.get("name")), fn, !deferred && truthy(fn.get("defer_loading")));
        }
    }
    return "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
           "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
           "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
           "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not "
           "expected to be valid XML and is parsed with regular expressions.\n"
           "Here are the functions available in JSONSchema format:\n"
           "// Tool metadata" + meta + "\n// Function schemas" + functions + "\n\n"
           "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as "
           "shown below:\n"
           "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
           "to=example_tool_name_1.example_function_name_1\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
           "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "to=example_tool_name_2.example_function_name_2\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
           "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
           "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "Tool Use Constraints:\n"
           "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
}

std::string valid_recipients(const Json* tools) {
    std::string out = "Use the appropriate recipient for each message:\n\n"
                      "- \"self\": private reasoning and tool planning.\n"
                      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> names;
    if (tools) {
        bool first = true;
        for (const Json& t : tools->a) {
            if (is_namespace(t)) names.push_back(text_of(t.get("name")) + ".*");
            else if (first) names.push_back("[func_name] (e.g., " + text_of(function_of(t).get("name")) + ")"), first = false;
        }
        std::sort(names.begin(), names.end());   // by code point, which the order of UTF-8 bytes is
        names.erase(std::unique(names.begin(), names.end()), names.end());
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
           "\n# Valid recipients: \"self\", \"commentary\"";
    for (const std::string& n : names) out += ", \"" + header_text(n) + "\"";
    return out + ", \"user\".";
}

std::string today() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char b[16];
    std::strftime(b, sizeof(b), "%Y-%m-%d", &tm);
    return b;
}

// Collects the prompt: text runs up to the next control token and is encoded whole (without a tokenizer: dropped).
class Writer {
public:
    Writer(const BpeTokenizer* tok, std::vector<int32_t>& ids) : tok_(tok), ids_(ids) {}
    void control(int32_t id) { flush(); ids_.push_back(id); }
    void text(const std::string& s) { run_ += s; }
    void open(const std::string& role) { control(kStart); text(role); control(kMessage); }
    int rows(int32_t pad, int n) {   // the first of them
        flush();
        const int at = static_cast<int>(ids_.size());
        ids_.insert(ids_.end(), static_cast<size_t>(n), pad);
        return at;
    }
    void flush() {
        if (run_.empty()) return;
        const std::vector<int32_t> v = tok_ ? tok_->encode(run_, false) : std::vector<int32_t>();
        ids_.insert(ids_.end(), v.begin(), v.end());
        run_.clear();
    }

private:
    const BpeTokenizer* tok_;
    std::vector<int32_t>& ids_;
    std::string run_;
};

// The name a tool result is written under: its own, else that of the call it answers, else its id; without an id, the n-th result of a run answers the turn's n-th call.
std::string result_name(const std::vector<ChatMsg>& msgs, size_t i) {
    const ChatMsg& m = msgs[i];
    if (!m.name.empty()) return m.name;
    if (m.has_tool_call_id && !m.tool_call_id.empty()) {
        std::string name = m.tool_call_id;
        for (const ChatMsg& a : msgs)
            for (const ChatToolCall& c : a.tool_calls) if (c.id == m.tool_call_id) name = c.name;
        return name;
    }
    size_t first = i;
    while (first > 0 && msgs[first - 1].role == "tool") --first;
    return first > 0 && i - first < msgs[first - 1].tool_calls.size() ? msgs[first - 1].tool_calls[i - first].name : std::string();
}

// A call's arguments as an object. Text that is no JSON object (a call the model did not finish) stays readable under one name.
Json arguments_of(const ChatToolCall& c) {
    Json args = c.arguments, raw;
    std::string e;
    if (c.has_arguments_string) {
        if (c.arguments_string.find_first_not_of(" \t\r\n") == std::string::npos) args = Json();
        else if (!json_parse(c.arguments_string, args, e)) { args = Json(); args.type = Json::Str; args.s = c.arguments_string; }
    }
    if (args.type == Json::Obj) return args;
    raw.type = Json::Obj;
    if (args.type != Json::Null) raw.o.emplace_back("arguments", args);
    return raw;
}

}  // namespace

std::string escaped_text(const std::string& s) { return replaced(replaced(replaced(s, "<|", "< |"), "<image>", "< image>"), "<video>", "< video>"); }
std::string header_text(const std::string& s) { return replaced(replaced(escaped_text(s), "\r", " "), "\n", " "); }
std::string attribute_text(const std::string& s) {
    return replaced(replaced(replaced(replaced(replaced(header_text(s), "&", "&amp;"), "\"", "&quot;"), "'", "&#39;"), "<", "&lt;"), ">", "&gt;");
}

std::string call_text(const std::string& name, const Json& arguments) {
    std::string s = kInvokeOpen + attribute_text(name) + "\">\n";
    for (const auto& kv : arguments.o)
        s += "<atem:parameter name=\"" + attribute_text(kv.first) + "\">" + escaped_text(kv.second.type == Json::Str ? kv.second.s : json_dumps(kv.second)) + "</atem:parameter>\n";
    return s + kInvokeClose;
}

bool write_prompt(const BpeTokenizer* tok, const std::vector<ChatMsg>& messages, const Json* tools, const ChatOptions& options, int strength, std::vector<int32_t>& ids, std::string& err,
                  std::vector<MediaRef>* order, const std::vector<MediaLayout>* layout, std::vector<MediaRun>* runs) {
    if (tools && (tools->type != Json::Arr || tools->a.empty())) tools = nullptr;
    const Json grouped = tools ? with_namespaces(*tools) : Json();
    if (tools) tools = &grouped;
    if (tools)
        for (const Json& t : tools->a) {
            bool named = truthy(function_of(t).get("name"));
            if (const Json* list = t.get("tools"); named && is_namespace(t) && truthy(list)) for (const Json& m : list->a) named = named && truthy(function_of(m).get("name"));
            if (!named) { err = "tools: every tool needs a name"; return false; }
        }
    std::vector<ChatMsg> msgs = messages;
    if (!options.preserve_thinking) {   // the reasoning before the last user message goes
        size_t last = msgs.size();
        while (last > 0 && msgs[last - 1].role != "user") --last;
        for (size_t i = 0; i < last; ++i) msgs[i].has_reasoning = false, msgs[i].reasoning.clear();
    }
    ids.clear();
    if (runs) runs->clear();
    if (order) order->clear();
    Writer w(tok, ids);
    size_t n_media = 0;

    const auto media = [&](const MediaRef& r) {
        if (order) order->push_back(r);
        const size_t k = n_media++;
        if (!layout) return true;                                   // only the order is asked for
        if (k >= layout->size() || (*layout)[k].groups.empty()) { err = "an image without rows"; return false; }
        const MediaLayout& lay = (*layout)[k];
        if (!lay.video) {
            w.control(kImageOpen);
            const int at = w.rows(kPatch, lay.groups[0].rows);
            if (runs) runs->push_back({at, lay.groups[0]});
            w.control(kImageClose);
            return true;
        }
        w.control(kVideoOpen);
        for (size_t g = 0; g < lay.groups.size(); ++g) {
            char time[48];
            std::snprintf(time, sizeof(time), "Time: %.1fs", lay.groups[g].time);
            w.text(time);
            const int at = w.rows(kVideoPatch, lay.groups[g].rows);
            if (runs) runs->push_back({at, lay.groups[g]});
            w.control(g + 1 < lay.groups.size() ? kVideoSeparator : kVideoClose);
        }
        return true;
    };
    // The text parts in order with the pictures where they were named; `any`: something was written.
    const auto content = [&](const ChatMsg& m, bool& any) {
        size_t next = 0;
        for (size_t i = 0; i <= m.content_parts.size(); ++i) {
            for (; next < m.media.size() && m.media[next].after <= i; ++next, any = true) if (!media(m.media[next])) return false;
            if (i < m.content_parts.size() && !m.content_parts[i].empty()) w.text(escaped_text(m.content_parts[i])), any = true;
        }
        return true;
    };
    const auto no_media = [&](const ChatMsg& m, const char* where) {
        for (const MediaRef& r : m.media)
            if (r.kind == MediaRef::Video || m.role != "tool") { err = std::string(where) + " cannot hold " + (r.kind == MediaRef::Video ? "a video" : "an image"); return false; }
        return true;
    };

    // ---- the system message: who the model is, the first message's instructions, the tools, the answer's schema, the reasoning strength, the recipients
    std::string instructions;
    size_t i = 0;
    if (!msgs.empty() && msgs[0].role == "system") {
        if (!no_media(msgs[0], "a system prompt")) return false;
        for (const std::string& p : msgs[0].content_parts) instructions += escaped_text(p);
        static const char* const kWords[][2] = {{"Reasoning effort", "Reasoning strength"}, {"Reasoning Effort", "Reasoning Strength"}, {"reasoning effort", "reasoning strength"}, {"REASONING EFFORT", "REASONING STRENGTH"}};
        for (const auto& word : kWords) instructions = replaced(instructions, word[0], word[1]);
        i = 1;
    }
    std::string sys = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: " +
                      (options.current_date.empty() ? today() : options.current_date) + ".";
    if (!instructions.empty()) sys += "\n\n" + instructions;
    if (tools) sys += "\n\n" + tool_definitions(*tools);
    if (options.answer_schema && options.answer_schema->type == Json::Obj)
        sys += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: " + escaped_text(json_dumps(*options.answer_schema));
    std::string lower = instructions;
    for (char& c : lower) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    if (lower.find("reasoning strength:") == std::string::npos) sys += "\n\nReasoning strength: " + std::to_string(strength) + ".";
    sys += "\n\n" + valid_recipients(tools);
    w.control(kBeginOfText);
    w.open("system");
    w.text(sys);
    w.control(kEndOfTurn);

    // ---- the conversation
    for (; i < msgs.size(); ++i) {
        const ChatMsg& m = msgs[i];
        bool any = false;
        if (m.role == "system") {
            if (!no_media(m, "a system prompt")) return false;
            w.open(m.developer ? "developer" : "system");
            if (!content(m, any)) return false;
            w.control(kEndOfTurn);
        } else if (m.role == "user") {
            w.open("user");
            if (!content(m, any)) return false;
            w.control(kEndOfTurn);
        } else if (m.role == "tool") {
            const std::string name = result_name(msgs, i);
            if (name.empty()) { err = "a tool result needs the tool_call_id of its call, or a name"; return false; }
            if (!no_media(m, "a tool result")) return false;
            w.open("tool " + header_text(name));
            w.text("<tool_output name=\"" + attribute_text(name) + "\">\n");
            if (!content(m, any)) return false;
            w.text("\n</tool_output>");
            w.control(kEndOfTurn);
        } else {
            if (!no_media(m, "an assistant message")) return false;
            if (!m.reasoning.empty()) {
                w.open("assistant to=self");
                w.text(escaped_text(m.reasoning));
                w.control(kEndOfMessage);
            }
            bool said = false;
            for (const std::string& p : m.content_parts) said = said || !p.empty();
            if (!m.tool_calls.empty()) {
                if (said) {
                    w.open("assistant to=commentary");
                    if (!content(m, any)) return false;
                    w.control(kEndOfMessage);
                }
                const bool goes_on = i + 1 < msgs.size() && msgs[i + 1].role == "assistant";
                for (size_t c = 0; c < m.tool_calls.size(); ++c) {
                    w.open("assistant to=" + header_text(m.tool_calls[c].name));
                    w.text(call_text(m.tool_calls[c].name, arguments_of(m.tool_calls[c])));
                    w.control(c + 1 < m.tool_calls.size() || goes_on ? kEndOfMessage : kEndOfTurn);
                }
            } else if (said || m.reasoning.empty()) {
                w.open("assistant to=user");
                if (!content(m, any)) return false;
                w.control(kEndOfTurn);
            }
        }
    }
    w.control(kStart);
    w.text("assistant");
    w.flush();
    if (layout && layout->size() != n_media) {
        err = "the prompt holds " + std::to_string(n_media) + " images or videos and its layout " + std::to_string(layout->size());
        return false;
    }
    return true;
}

}  // namespace bfuzed::muse
