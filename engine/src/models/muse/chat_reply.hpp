#pragma once
// Reads the replies of Muse Glimmer: messages to recipients, and the calls written in them (dialect.hpp shows the format).
#include <string>
#include <vector>

#include "serve/chat_dialect.hpp"

namespace bfuzed::muse {
// The recipient a message's header names: "assistant to=self" -> "self"; "" when it names none.
std::string recipient_of(const std::string& header);

// The calls in the body of a message to a tool, read while it is written: each <atem:invoke> is one call, complete with its closing tag. The tags are read as loosely as the creators' own
// expressions do (other attributes, text between them); a value ends at the first </atem:parameter>, nothing of it is trimmed. A parameter declared as text streams its characters, any other
// one is decoded when it ends: JSON if it is some, else text.
class CallStream {
public:
    explicit CallStream(ToolParamKinds kinds) : kinds_(std::move(kinds)) {}
    void feed(const std::string& text, std::vector<ToolStreamEvent>& out);
    // The message ended. The open call ends with it: `whole`: it counts as a call, whatever its closing tags lack; else its JSON is closed and it is not among calls().
    void end(bool whole, std::vector<ToolStreamEvent>& out);
    void forget_open();                                          // the open call was never told to anyone
    int started() const { return started_; }
    bool open() const { return state_ != State::Outside; }
    const std::vector<ToolCallResult>& calls() const { return done_; }

private:
    enum class State { Outside, Between, Text, Value };
    bool step(std::vector<ToolStreamEvent>& out);                // one piece of the structure; false: more text is needed
    bool tag(const char* open, size_t at, std::string& name);    // the whole tag at `at` with its name attribute; "" when it has none
    void arg(std::vector<ToolStreamEvent>& out, const std::string& piece);
    void complete();

    ToolParamKinds kinds_;
    State state_ = State::Outside;
    std::string buf_, name_, args_;
    ParamKind kind_;
    size_t tag_end_ = 0;
    int started_ = 0;
    std::vector<ToolCallResult> done_;
};

class MessageReader : public ReplyReader {
public:
    explicit MessageReader(const ReplyOptions& o) : stream_calls_(o.stream_calls), tools_(o.parse_tools && !o.kinds.empty()), calls_(o.kinds) {}
    void token(int32_t id, const std::string& bytes, ReplyOut& out) override;
    void settle(ReplyOut& out) override;
    void finish(ReplyOut& out) override;
    bool thinking() const override { return state_ == State::Thinking; }
    const std::vector<ToolCallResult>& calls() const override { return calls_.calls(); }

private:
    enum class State { Header, Thinking, Answer, Call };
    void open_message(ReplyOut& out);
    void end_message(ReplyOut& out);
    void end_calls(bool message_ended, ReplyOut& out);
    void say(bool reasoning, int tokens, const std::string& text, ReplyOut& out);

    bool stream_calls_, tools_;
    CallStream calls_;
    State state_ = State::Header;
    std::string held_;                       // the header, or the body of a message to a tool in which no call has begun
    int held_tokens_ = 0;
    int first_call_ = 0;                     // calls begun before this message
    bool said_[2] = {false, false};          // the thinking / the answer has text already ...
    bool fresh_[2] = {false, false};         // ... and the next text of that kind is another message's
};

}  // namespace bfuzed::muse
