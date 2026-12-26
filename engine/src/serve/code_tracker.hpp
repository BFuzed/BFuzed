#pragma once
// Tells whether the next character of a stream of markdown-ish text would sit inside code: an open fenced block, an indented block, or an open inline span.
// It reads the text line by line as it is fed, so it can be asked at any moment, also in the middle of a line.
#include <string>

namespace bfuzed {
class CodeTracker {
public:
    // Appends text (any cut: a line may arrive in several pieces).
    void feed(const std::string& text);
    // True when the position after everything fed so far is inside code.
    bool in_code() const;
    // True when the line being written holds nothing but whitespace so far.
    bool at_line_start() const;
    // Back to the start state (no fence, no line, no paragraph).
    void reset();

private:
    void finish_line();

    char fence_char_ = 0;          // '`' or '~' while a fenced block is open, else 0
    size_t fence_len_ = 0;         // the number of fence characters that opened it
    std::string line_;             // the unfinished line (without its newline)
    int para_runs_ = 0;            // backtick runs on the lines of the current paragraph
    bool para_open_ended_ = false; // the last run seen ended its line
    bool prev_blank_ = false;      // the previous line was blank
    bool in_indented_ = false;     // inside an indented code block
};

}  // namespace bfuzed
