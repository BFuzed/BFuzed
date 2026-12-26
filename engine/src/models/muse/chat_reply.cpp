#include "models/muse/chat_reply.hpp"

#include <algorithm>
#include <cctype>

#include "models/muse/chat_prompt.hpp"
#include "serve/utf8.hpp"

namespace bfuzed::muse {
namespace {
const std::string kInvoke = "<atem:invoke", kInvokeEnd = "</atem:invoke>", kParam = "<atem:parameter", kParamEnd = "</atem:parameter>";
constexpr size_t kLongestHeader = 512;       // more text without <|message|> is no header

bool blank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
std::string trimmed(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && blank(s[b])) ++b;
    while (e > b && blank(s[e - 1])) --e;
    return s.substr(b, e - b);
}

// A name as attribute_text wrote it, back to its text.
std::string attribute_value(std::string s) {
    static const char* const kWords[][2] = {{"&quot;", "\""}, {"&#39;", "'"}, {"&lt;", "<"}, {"&gt;", ">"}, {"&amp;", "&"}};
    for (const auto& w : kWords)
        for (size_t p = 0; (p = s.find(w[0], p)) != std::string::npos; ++p) s.replace(p, std::char_traits<char>::length(w[0]), w[1]);
    return s;
}

std::string json_inside(const std::string& s) {      // as the inside of a JSON string literal
    const std::string q = json_quote(sanitize_utf8(s));
    return q.substr(1, q.size() - 2);
}

// A whole value as JSON: null where null is a type and the text says so, text where text is, else JSON if it parses, else the text.
std::string value_json(const std::string& text, const ParamKind& k) {
    const std::string word = trimmed(text);
    if (k.text && k.null && word == "null") return word;
    Json v;
    std::string err;
    if (!k.text && json_parse(text, v, err) && json_numbers_ok(v)) return json_dumps(v);
    if (!k.text && k.boolean && (word == "True" || word == "False")) return word == "True" ? "true" : "false";
    return json_quote(sanitize_utf8(text));
}

// Length of the longest suffix of `s` that is a proper prefix of `tag`.
size_t held_back(const std::string& s, const std::string& tag) {
    for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k) if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

}  // namespace

std::string recipient_of(const std::string& header) {
    std::string h = trimmed(header);
    if (h.rfind("assistant", 0) == 0) h = trimmed(h.substr(9));
    return h.rfind("to=", 0) == 0 ? trimmed(h.substr(3)) : h;
}

// ---------------------------------------------------------------------------------------------------------------- the calls of a message

void CallStream::arg(std::vector<ToolStreamEvent>& out, const std::string& piece) {
    if (piece.empty()) return;
    args_ += piece;
    out.push_back(ToolStreamEvent{ToolStreamEvent::Args, started_ - 1, piece});
}

void CallStream::complete() {
    done_.push_back(ToolCallResult{name_, args_});
    state_ = State::Outside;
}

bool CallStream::tag(const char* open, size_t at, std::string& name) {
    name.clear();
    size_t p = at + std::char_traits<char>::length(open);
    for (bool quoted = false; p < buf_.size() && (quoted || buf_[p] != '>'); ++p) if (buf_[p] == '"') quoted = !quoted;   // a '>' inside quotes does not end it
    if (p == buf_.size()) return false;
    tag_end_ = p + 1;
    const std::string inside = buf_.substr(at, p - at);
    for (size_t n = 0; (n = inside.find("name=\"", n)) != std::string::npos; n += 6) {
        const size_t e = inside.find('"', n + 6);
        if (e == std::string::npos || e == n + 6 || std::isalnum(static_cast<unsigned char>(inside[n - 1])) || inside[n - 1] == '_') continue;
        name = attribute_value(inside.substr(n + 6, e - n - 6));
        break;
    }
    return true;
}

bool CallStream::step(std::vector<ToolStreamEvent>& out) {
    switch (state_) {
        case State::Outside: {
            const size_t p = buf_.find(kInvoke);
            if (p == std::string::npos) { buf_.erase(0, buf_.size() - held_back(buf_, kInvoke)); return false; }
            if (!tag(kInvoke.c_str(), p, name_)) { buf_.erase(0, p); return false; }
            buf_.erase(0, tag_end_);
            if (name_.empty()) return true;
            args_.clear();
            out.push_back(ToolStreamEvent{ToolStreamEvent::Start, started_++, name_});
            arg(out, "{");
            state_ = State::Between;
            return true;
        }
        case State::Between: {
            const size_t p = buf_.find(kParam), e = buf_.find(kInvokeEnd);
            if (e != std::string::npos && (p == std::string::npos || e < p)) {
                buf_.erase(0, e + kInvokeEnd.size());
                arg(out, "}");
                complete();
                return true;
            }
            if (p == std::string::npos) { buf_.erase(0, buf_.size() - std::max(held_back(buf_, kParam), held_back(buf_, kInvokeEnd))); return false; }
            std::string key;
            if (!tag(kParam.c_str(), p, key)) { buf_.erase(0, p); return false; }
            buf_.erase(0, tag_end_);
            if (key.empty()) return true;
            kind_ = ParamKind{};
            if (const auto fn = kinds_.find(name_); fn != kinds_.end())
                if (const auto declared = fn->second.find(key); declared != fn->second.end()) kind_ = declared->second;
            arg(out, std::string(args_.size() > 1 ? "," : "") + json_quote(sanitize_utf8(key)) + ":");
            state_ = kind_.text && !kind_.null ? State::Text : State::Value;
            if (state_ == State::Text) arg(out, "\"");
            return true;
        }
        case State::Text: {
            const size_t e = buf_.find(kParamEnd);
            size_t n = e;
            if (e == std::string::npos) n = utf8_complete_prefix(buf_.substr(0, buf_.size() - held_back(buf_, kParamEnd)));
            if (n > 0) arg(out, json_inside(buf_.substr(0, n)));
            buf_.erase(0, n);
            if (e == std::string::npos) return false;
            buf_.erase(0, kParamEnd.size());
            arg(out, "\"");
            state_ = State::Between;
            return true;
        }
        case State::Value: {
            const size_t e = buf_.find(kParamEnd);
            if (e == std::string::npos) return false;
            arg(out, value_json(buf_.substr(0, e), kind_));
            buf_.erase(0, e + kParamEnd.size());
            state_ = State::Between;
            return true;
        }
    }
    return false;
}

void CallStream::feed(const std::string& text, std::vector<ToolStreamEvent>& out) {
    buf_ += text;
    while (step(out)) {}
}

void CallStream::end(bool whole, std::vector<ToolStreamEvent>& out) {
    if (state_ == State::Text) arg(out, json_inside(buf_) + "\"");
    if (state_ == State::Value) arg(out, value_json(buf_, kind_));
    if (state_ != State::Outside) {
        arg(out, "}");
        if (whole) complete();
    }
    state_ = State::Outside;
    buf_.clear();
}

void CallStream::forget_open() {
    if (state_ != State::Outside) --started_;
    state_ = State::Outside;
    buf_.clear();
}

// ---------------------------------------------------------------------------------------------------------------- the messages of a reply

void MessageReader::say(bool reasoning, int tokens, const std::string& text, ReplyOut& out) {
    if (fresh_[reasoning] && !text.empty()) out.new_message(reasoning);
    fresh_[reasoning] = false;
    said_[reasoning] = said_[reasoning] || !text.empty();
    out.place(tokens, reasoning ? LogprobEntry::Reasoning : LogprobEntry::Content, 0);
    out.text(reasoning, text);
}

// <|message|>: the header is complete.
void MessageReader::open_message(ReplyOut& out) {
    const std::string to = recipient_of(held_);
    out.skip(held_tokens_ + 1);
    held_.clear();
    held_tokens_ = 0;
    state_ = to == "self" ? State::Thinking : to == "user" || to == "commentary" || to.empty() || !tools_ ? State::Answer : State::Call;
    if (state_ != State::Call) fresh_[state_ == State::Thinking] = said_[state_ == State::Thinking];
    first_call_ = calls_.started();
}

// The body of a message to a tool ended (or the reply inside it). Without streaming nothing of it has been told yet: its whole calls count, and a body without one is text.
void MessageReader::end_calls(bool message_ended, ReplyOut& out) {
    std::vector<ToolStreamEvent> events;
    if (!stream_calls_) {
        calls_.feed(held_, events);
        calls_.forget_open();
        events.erase(std::remove_if(events.begin(), events.end(), [&](const ToolStreamEvent& e) { return e.index >= calls_.started(); }), events.end());
    } else if (message_ended) {
        calls_.end(true, events);
    }
    if (held_tokens_ && calls_.started() == first_call_) {
        fresh_[0] = said_[0];
        say(false, held_tokens_, held_, out);
        out.end_text();
    } else if (held_tokens_) {
        out.place(held_tokens_, LogprobEntry::Tool, first_call_);
    }
    held_.clear();
    held_tokens_ = 0;
    if (!events.empty()) out.call(events);
}

void MessageReader::end_message(ReplyOut& out) {
    if (state_ == State::Call) end_calls(true, out);
    else out.end_text();
    if (state_ == State::Answer) out.end_answer();
    state_ = State::Header;
}

void MessageReader::token(int32_t id, const std::string& bytes, ReplyOut& out) {
    const bool ends = id == kEndOfMessage || id == kEndOfTurn;
    if (state_ == State::Header) {
        if (id == kMessage) return open_message(out);
        if (id == kStart) {                                          // a header begins (once more)
            out.skip(held_tokens_ + 1);
            held_.clear();
            held_tokens_ = 0;
            return;
        }
        if (!ends) held_ += bytes, ++held_tokens_;
        if (!ends && held_.size() <= kLongestHeader) return;
        state_ = State::Answer;                                      // no header after all: its text is the answer's
        fresh_[0] = said_[0];
        if (held_tokens_) say(false, held_tokens_, held_, out);
        held_.clear();
        held_tokens_ = 0;
        if (!ends) return;
    }
    if (ends || id == kStart) {
        end_message(out);
        out.skip(1);
        return;
    }
    if (state_ != State::Call) return say(state_ == State::Thinking, 1, bytes, out);
    if (!stream_calls_ || calls_.started() == first_call_) held_ += bytes, ++held_tokens_;
    if (!stream_calls_) return;
    std::vector<ToolStreamEvent> events;
    calls_.feed(bytes, events);
    if (calls_.started() == first_call_) return;                     // no call yet: it may still be plain text
    if (held_tokens_) out.place(held_tokens_, LogprobEntry::Tool, first_call_);
    else out.place(1, LogprobEntry::Tool, calls_.started() - 1);
    held_.clear();
    held_tokens_ = 0;
    if (!events.empty()) out.call(events);
}

void MessageReader::settle(ReplyOut& out) {
    if (state_ == State::Header && held_tokens_) {
        const std::string text = trimmed(held_);
        if (!text.empty() && text.rfind("to=", 0) != 0 && text.rfind("assistant", 0) != 0) say(false, held_tokens_, held_, out);
        else out.skip(held_tokens_);
        held_.clear();
        held_tokens_ = 0;
    } else if (state_ == State::Call) {
        end_calls(false, out);
    }
}

void MessageReader::finish(ReplyOut& out) {
    if (state_ != State::Call || !calls_.open()) return;
    std::vector<ToolStreamEvent> events;
    calls_.end(false, events);
    out.call(events);
}

}  // namespace bfuzed::muse
