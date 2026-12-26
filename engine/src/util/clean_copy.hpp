#pragma once
// The clean copy of a line of the log (util/clean_log.hpp): the same sentence, but of the texts put into it only those that are ours. console.cpp makes it beside every line; what may pass is said in console.hpp.
#include <cstdarg>
#include <string>
#include <string_view>

namespace bfuzed::console::clean {
inline constexpr std::string_view kForeign = "<line of another program>";

// The clean copy of `line`, which printf has made of `format` and `args`. False: it is the line itself, letter for letter, and `to` stays as it is.
// A text of several lines that may not pass leaves its word in every one of them, so that each line finds its own copy.
bool copy(std::string_view line, const char* format, va_list args, std::string& to);
void forget_marks();                                          // of ours(), reason(), left_out() and instead(), on this thread: the line that they stood in has been said

bool is_literal(const void* text);                            // it lies in the read-only memory of this program, where nothing ever comes that was not there when it was built
const char* word_for(std::string_view text);                  // what stands for a text that may not pass: "<folder>", "<file>", "<address>", "<text>"; "" for an empty one

}  // namespace bfuzed::console::clean
