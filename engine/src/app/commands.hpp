#pragma once
// `bfuzed status`, `load`, `unload`, `pause`, `resume`, `stop`, `download`: a word to the server of this folder, from a terminal or a script.
#include <string>
#include <vector>

namespace bfuzed::commands {
bool is_one(const std::vector<std::string>& words);           // the first word is one of them
// Exit codes: 0 done, 1 it said why not, 2 wrong words.
int run(const std::vector<std::string>& words, const std::string& user_data);
extern const char* const kHelp;                               // for --help

}  // namespace bfuzed::commands
