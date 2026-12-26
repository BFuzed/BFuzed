#pragma once
// The server: what it consists of, in which order its parts begin and end.
#include <string>
#include <vector>

#include "config/config_file.hpp"
#include "config/engine_config.hpp"

namespace bfuzed {
// Exit codes of the program as a server.
inline constexpr int kEnded = 0, kSaidWhy = 1, kWrongWords = 2, kPortTaken = 3, kStartAgain = 75;          // 75: whoever started it starts the program at the top again, with the same words

// Runs until somebody ends it. `words`: the command line as it was given, `file`: what --config says, `c`: both together. Returns the exit code; whatever went wrong has been said.
int run_server(const config::EngineConfig& c, const std::vector<std::string>& words, const config::ConfigFile& file);

}  // namespace bfuzed
