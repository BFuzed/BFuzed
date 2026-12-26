// request.cpp - json_schema_to_gbnf (the document entry point) and grammar_from_request (spec text -> compiled grammar).
#include <string>

#include "grammar/schema.hpp"
#include "grammar/schema_emit.hpp"

namespace bfuzed::grammar {
using T = JsonValue::Type;

std::string json_schema_to_gbnf(std::string_view schema_json, std::string& err) {
    JsonValue doc;
    if (!JsonReader::parse(schema_json, doc, err)) return "";
    schema::Converter conv;
    try {
        schema::Tree tree;
        schema::build_tree(doc, doc, tree);
        conv.convert_schema("", tree.root);
    } catch (const std::exception& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
        return "";
    }
    if (!conv.errors().empty()) {
        err = "schema: JSON schema conversion failed:";
        for (const std::string& e : conv.errors()) err += "\n" + e;
        return "";
    }
    return conv.text();
}

namespace {
// the function name of a tool entry: function.name of an OpenAI-style entry, else the entry's own name
std::string tool_name(const JsonValue& tool) {
    if (!tool.is(T::Object)) return "";
    if (const JsonValue* f = tool.get("function"))
        if (f->is(T::Object))
            if (const JsonValue* n = f->get("name"))
                if (n->is(T::String)) return n->s;
    if (const JsonValue* n = tool.get("name"))
        if (n->is(T::String)) return n->s;
    return "";
}

}  // namespace

RequestGrammar grammar_from_request(std::string_view grammar_json, std::string& err) {
    RequestGrammar rg;
    JsonValue spec;
    if (!JsonReader::parse(grammar_json, spec, err)) return rg;
    const JsonValue* kind = spec.get("kind");
    if (!kind || !kind->is(T::String)) {
        err = "grammar: missing kind";
        return rg;
    }
    bool parallel = true;
    if (const JsonValue* p = spec.get("parallel_tool_calls"))
        if (p->is(T::Bool) && !p->b) parallel = false;

    std::string text;
    const std::string& k = kind->s;
    if (k == "json_object" || k == "json_schema") {
        std::string schema_text = "{\"type\":\"object\"}";
        if (k == "json_schema") {
            const JsonValue* s = spec.get("schema");
            if (!s) {
                err = "grammar: json_schema needs a schema";
                return rg;
            }
            schema_text = s->dump();
        }
        if (const JsonValue* tools = spec.get("tools")) {
            if (!tools->is(T::Array)) {
                err = "grammar: tools needs an array";
                return rg;
            }
            ToolGrammarOptions options;
            options.answer_schema = schema_text;
            options.multiple_calls = parallel;
            text = tool_call_gbnf(tools->dump(), options, err);
        } else {
            text = json_schema_to_gbnf(schema_text, err);
        }
    } else if (k == "tools") {
        const JsonValue* tools = spec.get("tools");
        if (!tools || !tools->is(T::Array)) {
            err = "grammar: tools needs an array";
            return rg;
        }
        bool forced = false, named = false;
        std::string wanted;
        if (const JsonValue* choice = spec.get("tool_choice")) {
            if (choice->is(T::String)) {
                if (choice->s == "none") return rg;
                forced = choice->s == "required";
            } else if (choice->is(T::Object)) {
                const JsonValue* fn = choice->get("function");
                const JsonValue* nm = fn && fn->is(T::Object) ? fn->get("name") : nullptr;
                if (!nm || !nm->is(T::String)) nm = choice->get("name");
                if (nm && nm->is(T::String)) {
                    named = forced = true;
                    wanted = nm->s;
                }
            }
        }
        JsonValue list = JsonValue::make_array();
        if (named && !wanted.empty()) {
            for (const JsonValue& t : tools->items)
                if (tool_name(t) == wanted) list.items.push_back(t);
            if (list.items.empty()) {
                err = "grammar: tool_choice names '" + wanted + "', which is not in tools";
                return rg;
            }
        } else {
            list = *tools;
        }
        ToolGrammarOptions options;
        options.multiple_calls = !named && parallel;
        text = tool_call_gbnf(list.dump(), options, err);
        if (!forced) {
            const ToolForm& form = tool_form();
            if (!form.trigger_pattern.empty()) rg.triggers.patterns.push_back(form.trigger_pattern);
            else rg.triggers.words.push_back(form.trigger);
            rg.triggers.once = !options.multiple_calls;
        }
    } else if (k == "gbnf") {
        const JsonValue* g = spec.get("grammar");
        if (!g || !g->is(T::String) || g->s.empty()) {
            err = "grammar: gbnf needs the grammar text";
            return rg;
        }
        text = g->s;
        if (!Grammar::parse(text, err)) return rg;             // a mistake is told with the client's own text, before anything is put around it
    } else {
        err = "grammar: unknown kind '" + k + "'";
        return rg;
    }

    if (text.empty()) {
        if (err.empty()) err = "grammar: no grammar text";
        return rg;
    }
    ParseOptions options;
    if (const ToolForm& form = tool_form(); !form.answer_open.empty() && k != "tools" && !spec.get("tools") && !spec.get("plain")) {   // the answer's message around it (a tool grammar has it already)
        text += "\nwhole-reply ::= " + form.lead + " " + form_literal(form, form.answer_open) + " root\n";
        options.root = "whole-reply";
    }
    rg.grammar = Grammar::parse(text, err, options);
    return rg;
}

}  // namespace bfuzed::grammar
