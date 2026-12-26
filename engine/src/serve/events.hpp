#pragma once
// Events a request produces on the engine thread and the connection thread consumes.
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
struct LogprobEntry {
    int32_t id = 0;
    float logprob = 0.0f;
    // Where the token's text went: the thinking, the answer, or tool call `call` (its markup included). A token that is in none of them (the close of the
    // thinking) has no entry.
    enum Channel { Content, Reasoning, Tool } channel = Content;
    int call = 0;
    std::vector<std::pair<int32_t, float>> top;
};

struct EndInfo {
    std::string finish_reason;                       // stop | length | tool_calls
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    int reasoning_tokens = 0;
    double prompt_ms = 0.0;                          // from the start of the request's prefill to its first token
    double predicted_ms = 0.0;                       // from its first token to its last
    std::string stop_string;                         // the client stop string that ended the reply (empty: none)
    std::vector<ParsedToolCall> tool_calls;
};

struct Event {
    // Break: the next text of this channel belongs to another message of the reply than the text before it (models that answer in several messages)
    enum Type { Text, Logprobs, ToolStart, ToolArgs, Embedding, End, Error, Break } type = Text;
    int choice = 0;                                  // the choice (`n > 1`) the event belongs to
    bool again = false;                              // Error: the engine ends, and it has done nothing for this request yet: another one may be asked
    int status = 500;                                // Error: of the answer, when it is no stream
    bool reasoning = false;                          // Text, Break: the think channel
    int index = 0;                                   // ToolStart / ToolArgs: the call's position in the reply
    std::string text;                                // Text; Error: the message; ToolStart: the function name; ToolArgs: a piece of the arguments JSON
    std::string code;                                // Error: a word for programs; may be empty
    std::vector<LogprobEntry> logprobs;              // Logprobs
    std::vector<float> embedding;                    // Embedding: one input's pooled vector
    EndInfo end;                                     // End
};

// Somebody at this computer does not want the reply any more. What was written of it has gone out, and it must not look like a whole one. (Client libraries ask again by themselves after a 5xx, but not after this.)
inline Event cancelled_here() {
    Event e;
    e.type = Event::Error;
    e.status = 499, e.code = "cancelled", e.text = "Cancelled on the computer that BFuzed runs on.";
    return e;
}

class EventChannel {
public:
    void push(Event&& e) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_back(std::move(e));
        }
        cv_.notify_one();
    }
    // Waits so many milliseconds at the most, or for as long as it takes; false when nothing arrived, or nobody wants it any more.
    bool pop(Event& out, int timeout_ms = -1) {
        std::unique_lock<std::mutex> lk(m_);
        const auto something = [&] { return closed_ || !q_.empty(); };
        if (timeout_ms < 0) cv_.wait(lk, something);
        else if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), something)) return false;
        if (closed_) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    // The client has gone: whoever waits for events for it goes home.
    void close() {
        {
            std::lock_guard<std::mutex> lk(m_);
            closed_ = true;
        }
        cv_.notify_all();
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(m_);
        return closed_;
    }
private:
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Event> q_;
    bool closed_ = false;
};

}  // namespace bfuzed
