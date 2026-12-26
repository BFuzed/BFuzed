#pragma once
// Another program that runs in the place of this one.
#include <string>
#include <vector>

namespace bfuzed {
// A program and its words as one line, in the form in which programs take it apart again (CreateProcess).
std::string command_line(const std::string& program, const std::vector<std::string>& words);

// Runs a program in this terminal: the keys, the input and the output are its own until it has ended. Its exit code, or -1 with `err` when it could not be started.
// Linux: it takes the place of this process, so there is no way back but the failure.
int run_in_terminal(const std::string& program, const std::vector<std::string>& words, std::string& err);

}  // namespace bfuzed
