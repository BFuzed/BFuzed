#pragma once
// The engine program as a tool: what the computer has, and what a model would take on it, without loading anything. JSON on standard output, one object a line; the server and people with scripts read it.
// Exit code 0: it said what there is, also where nothing fits or no card was found; 2: words it does not know.
#include <cstdint>
#include <string>
#include <vector>

#include "config/engine_config.hpp"

namespace bfuzed {
// --cards [--every S] [--transfers]: the cards by the driver's word, no CUDA; with --every until the standard input ends.
// --check-computer [--models-dir D] [--ple FILE] [--prompt-cache-dir D]: the speed of what a model lives on: the links of the cards, RAM, the drives.
int report_computer(const std::string& what, const std::vector<std::string>& words);

// --plan <words as for a start> [--instead-of <pid>]: what a start would take, from the head of the model file and what is free now.
int report_plan(const std::vector<std::string>& words);

// What --vram may say for a start with these words, in bytes; false: nothing that it could say helps.
bool vram_limits(const config::EngineConfig& c, uint64_t& least, uint64_t& most);

}  // namespace bfuzed
