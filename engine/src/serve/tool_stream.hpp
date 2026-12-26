#pragma once
// Incremental reader of the tool calls the model writes after a <tool_call> control token:
//     <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n... </function>\n</tool_call>
// Fed the text of the generated tokens piece by piece, it emits the call as it is written: a start (the name), then pieces of the call's arguments as JSON,
// built from the parameters. The pieces of one call, joined, are exactly the arguments object of that call (the same object the non-streamed reply has,
// because that reply is built from these pieces too). A parameter declared as text in the tool's schema streams its characters; any other value is decoded
// when its closing tag arrives (JSON if it parses, else text).
#include <map>
#include <string>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
struct ParamKind {
    bool text = false;   // the schema lets the model write the value as raw text (type string, an all-string enum, ...)
    bool null = false;   // null is one of its types
    bool boolean = false;   // boolean is a type and a string is not: the model may write the value as a Python literal (True / False)
};
// Tool name -> parameter name -> kind, from an OpenAI-style `tools` array (null: no declared parameters).
using ToolParamKinds = std::map<std::string, std::map<std::string, ParamKind>>;
ToolParamKinds tool_param_kinds(const Json* tools);

struct ToolStreamEvent {
    enum Kind { Start, Args } kind = Start;
    int index = 0;           // the call's position among the calls of the reply
    std::string text;        // Start: the function name; Args: a piece of the arguments JSON
};

struct ToolCallResult {
    std::string name;
    std::string arguments_json;
};

class ToolStream {
public:
    explicit ToolStream(ToolParamKinds kinds = {}) : kinds_(std::move(kinds)) {}
    void feed(const std::string& text, std::vector<ToolStreamEvent>& out);
    // The reply ended: closes the JSON of a call that was cut off (it is not among calls()).
    void finish(std::vector<ToolStreamEvent>& out);
    // The </tool_call> control token arrived: the open call (if any) ends here, whatever its text still lacks (a closing tag of a value, </function>).
    void end_call(std::vector<ToolStreamEvent>& out);
    // The calls that were completed by their </tool_call>, in order.
    const std::vector<ToolCallResult>& calls() const { return done_; }
    int started() const { return started_; }

private:
    enum class State { Outside, Name, Between, Text, Raw, Closing };
    void run(std::vector<ToolStreamEvent>& out, bool final);
    void arg(std::vector<ToolStreamEvent>& out, std::string piece);
    void complete();
    ParamKind kind_of(const std::string& param) const;
    std::string decode_raw(std::string value, const ParamKind& k) const;

    ToolParamKinds kinds_;
    std::string buf_;
    State state_ = State::Outside;
    int started_ = 0;
    std::string name_, args_, param_;
    bool first_param_ = true, value_started_ = false, json_closed_ = false;
    std::vector<ToolCallResult> done_;
};

}  // namespace bfuzed
