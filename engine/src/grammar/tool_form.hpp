// tool_form.hpp - the textual shape of a tool call that the tool-call grammar spells out.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed::grammar {
struct ToolForm {
    std::string call_open;        ///< opens a call block
    std::string call_close;       ///< closes it
    std::string fn_open;          ///< before the function name
    std::string fn_mid;           ///< after the name (with json_args, "{name}" is replaced by the JSON-quoted name)
    std::string fn_close;         ///< after the parameters
    std::string param_open;       ///< before a parameter name
    std::string param_mid_text;   ///< after the name of a parameter written as raw text
    std::string param_mid_value;  ///< after the name of a parameter written as a JSON value
    std::string param_close;      ///< after a parameter value
    std::string text_end;         ///< the text that ends a raw-text parameter (it must not occur inside one)
    bool calls_share_block = false;   ///< several calls live inside one open/close pair
    std::string trigger;          ///< the text that starts a call (lazy trigger word)
    std::string trigger_pattern;  ///< a regular expression that starts a call (used instead of trigger when non-empty)
    bool json_args = false;       ///< arguments are one JSON object instead of parameter blocks

    // ---- models whose reply is a sequence of messages, each behind a header: the grammar covers the reply from its first token (empty for the others: their grammar starts behind the thinking)
    std::vector<std::pair<std::string, int32_t>> control;   ///< the control tokens the texts of this form hold: named by id, so that no other spelling of them passes
    std::string lead;             ///< GBNF of what may come first (the thinking)
    std::string answer_open;      ///< the text in front of an answer: a JSON value, or the text of a client's own grammar
    std::string call_between;     ///< the text between two calls (empty: any white space)
    std::string (*attribute)(const std::string&) = nullptr;   ///< how a function or parameter name is written inside quotes; "{name}" in fn_mid is then the function's name in that spelling
};

/// The form of the Qwen family: <tool_call> <function=NAME> <parameter=P> ... </parameter> </function> </tool_call>, one call per block.
inline ToolForm qwen_tool_form() {
    ToolForm f;
    f.call_open = "<tool_call>\n";
    f.call_close = "\n</tool_call>";
    f.fn_open = "<function=";
    f.fn_mid = ">\n";
    f.fn_close = "</function>";
    f.param_open = "<parameter=";
    f.param_mid_text = ">\n";
    f.param_mid_value = ">\n";
    f.param_close = "\n</parameter>\n";
    f.text_end = "</parameter>";
    f.calls_share_block = false;
    f.trigger = "<tool_call>";
    f.trigger_pattern = "";
    f.json_args = false;
    return f;
}

namespace detail {
inline ToolForm& current_tool_form() {
    static ToolForm form = qwen_tool_form();
    return form;
}
}  // namespace detail

/// Replaces the process-wide form. Not thread safe: call it before requests start.
inline void set_tool_form(const ToolForm& form) { detail::current_tool_form() = form; }
inline const ToolForm& tool_form() { return detail::current_tool_form(); }

}  // namespace bfuzed::grammar
