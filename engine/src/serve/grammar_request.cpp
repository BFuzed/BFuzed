// grammar_request.cpp - see grammar_request.hpp.
#include "serve/grammar_request.hpp"

#include <vector>

namespace bfuzed::grammar {
namespace {
Json make_str(const std::string& s) {
    Json j;
    j.type = Json::Str;
    j.s = s;
    return j;
}

// A tool in the OpenAI function-object shape ({type: function, function: {...}}); a bare function object is wrapped.
// False with `err` when it is not a function tool or names no function.
bool as_function(const Json& tool, Json& out, std::string& name, std::string& err) {
    if (tool.type != Json::Obj) {
        err = "tools: every tool must be an object";
        return false;
    }
    const Json* fn = tool.get("function");
    const Json* type = tool.get("type");
    if (type && fn) {
        if (!type->is_str() || type->s != "function" || fn->type != Json::Obj) {
            err = "tools: only function tools are supported";
            return false;
        }
        out = tool;
    } else if (!type && !fn) {
        out.type = Json::Obj;
        out.o.emplace_back("type", make_str("function"));
        out.o.emplace_back("function", tool);
    } else {
        err = "tools: only function tools are supported";
        return false;
    }
    const Json* nm = out.get("function")->get("name");
    if (!nm || !nm->is_str() || nm->s.empty()) {
        err = "tools: a tool needs a function name";
        return false;
    }
    name = nm->s;
    return true;
}

}  // namespace

std::string grammar_spec_text(const Json* response_format, const Json* tools, const Json* tool_choice,
                              bool parallel_tool_calls, GrammarKind& kind, std::string& err) {
    kind = GrammarKind::none;
    err.clear();

    // the answer the request asks for in JSON
    std::string answer;   // "" none, else the spec members of the answer
    if (response_format && response_format->type == Json::Obj) {
        const Json* type = response_format->get("type");
        const std::string t = type && type->is_str() ? type->s : "text";
        if (t == "json_object") {
            answer = "\"kind\":\"json_object\"";
        } else if (t == "json_schema") {
            const Json* js = response_format->get("json_schema");
            const Json* schema = js && js->type == Json::Obj ? js->get("schema") : nullptr;
            if (!schema || schema->type != Json::Obj) {
                err = "response_format: json_schema needs a schema object";
                return "";
            }
            answer = "\"kind\":\"json_schema\",\"schema\":" + json_dumps(*schema);
        } else if (t != "text") {
            err = "response_format: unsupported type '" + t + "'";
            return "";
        }
    } else if (response_format && response_format->type != Json::Null) {
        err = "response_format: must be an object";
        return "";
    }

    // the tool choice
    enum class Choice { auto_, none, required, named } choice = Choice::auto_;
    std::string named;
    if (tool_choice && tool_choice->type != Json::Null) {
        if (tool_choice->is_str()) {
            if (tool_choice->s == "auto") choice = Choice::auto_;
            else if (tool_choice->s == "none") choice = Choice::none;
            else if (tool_choice->s == "required") choice = Choice::required;
            else {
                err = "tool_choice: unknown value '" + tool_choice->s + "'";
                return "";
            }
        } else if (tool_choice->type == Json::Obj) {
            const Json* type = tool_choice->get("type");
            const Json* fn = tool_choice->get("function");
            const Json* nm = fn && fn->type == Json::Obj ? fn->get("name") : nullptr;
            if (!(type && type->is_str() && type->s == "function") || !nm || !nm->is_str() || nm->s.empty()) {
                err = "tool_choice: an object must be {\"type\":\"function\",\"function\":{\"name\":...}}";
                return "";
            }
            choice = Choice::named;
            named = nm->s;
        } else {
            err = "tool_choice: must be a string or an object";
            return "";
        }
    }

    // the tools on offer
    Json calls;
    calls.type = Json::Arr;
    bool named_found = false;
    const bool have_tools = tools && tools->type == Json::Arr && !tools->a.empty();
    if (tools && tools->type != Json::Null && tools->type != Json::Arr) {
        err = "tools: must be an array";
        return "";
    }
    if (have_tools && choice != Choice::none) {
        for (const Json& t : tools->a) {
            Json f;
            std::string name;
            if (!as_function(t, f, name, err)) return "";
            if (name == named) named_found = true;
            calls.a.push_back(std::move(f));
        }
    }
    const bool offered = !calls.a.empty();
    if (!offered && (choice == Choice::required || choice == Choice::named)) {
        err = choice == Choice::required ? "tool_choice: \"required\" needs tools" : "tool_choice: names a function but no tools are given";
        return "";
    }
    if (choice == Choice::named && !named_found) {
        err = "tool_choice: function '" + named + "' is not in tools";
        return "";
    }

    const std::string parallel = parallel_tool_calls ? "" : ",\"parallel_tool_calls\":false";
    const bool forced = choice == Choice::required || choice == Choice::named;
    if (!offered) {
        if (answer.empty()) return "";
        kind = GrammarKind::json;
        return "{" + answer + parallel + "}";
    }
    if (!answer.empty() && !forced) {   // tool calls or the JSON value, from the first answer token
        kind = GrammarKind::json;
        return "{" + answer + ",\"tools\":" + json_dumps(calls) + parallel + "}";
    }
    kind = forced ? GrammarKind::tools_forced : GrammarKind::tools_auto;
    const Json* tc = tool_choice && tool_choice->type != Json::Null ? tool_choice : nullptr;
    const Json autoj = make_str("auto");
    return "{\"kind\":\"tools\",\"tools\":" + json_dumps(calls) + ",\"tool_choice\":" + json_dumps(tc ? *tc : autoj) +
           parallel + "}";
}

bool GrammarCache::get(const std::string& spec_text, RequestGrammar& out, std::string& err) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(spec_text);
        if (it != index_.end()) {
            order_.splice(order_.begin(), order_, it->second);
            out = it->second->second;
            ++hits_;
            return true;
        }
        ++misses_;
    }
    err.clear();
    RequestGrammar rg = grammar_from_request(spec_text, err);
    if (!err.empty()) return false;
    if (rg.grammar && !rg.triggers.valid(err)) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(spec_text);   // another request may have compiled the same spec meanwhile
    if (it != index_.end()) {
        order_.splice(order_.begin(), order_, it->second);
        out = it->second->second;
        return true;
    }
    order_.emplace_front(spec_text, rg);
    index_[spec_text] = order_.begin();
    while (order_.size() > capacity_) {
        index_.erase(order_.back().first);
        order_.pop_back();
    }
    out = std::move(rg);
    return true;
}

size_t GrammarCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return order_.size();
}
uint64_t GrammarCache::hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
}
uint64_t GrammarCache::misses() const {
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
}

GrammarSpec grammar_for_gbnf(const std::string& gbnf, bool chat, GrammarCache* cache) {
    static GrammarCache shared(32);
    GrammarSpec out;
    const std::string text = "{\"kind\":\"gbnf\",\"grammar\":" + json_dumps(make_str(gbnf)) + (chat ? "}" : ",\"plain\":true}");
    RequestGrammar rg;
    if (!(cache ? cache : &shared)->get(text, rg, out.error)) return out;
    if (!rg.grammar) return out;
    out.kind = GrammarKind::gbnf;
    out.grammar = std::move(rg.grammar);
    return out;
}

GrammarSpec grammar_for_request(const Json* response_format, const Json* tools, const Json* tool_choice,
                                bool parallel_tool_calls, GrammarCache* cache) {
    static GrammarCache shared(32);
    GrammarSpec out;
    GrammarKind kind = GrammarKind::none;
    const std::string text = grammar_spec_text(response_format, tools, tool_choice, parallel_tool_calls, kind, out.error);
    if (!out.error.empty() || text.empty()) return out;
    RequestGrammar rg;
    if (!(cache ? cache : &shared)->get(text, rg, out.error)) return out;
    if (!rg.grammar) return out;
    out.kind = kind;
    out.grammar = std::move(rg.grammar);
    out.triggers = std::move(rg.triggers);
    return out;
}

}  // namespace bfuzed::grammar
