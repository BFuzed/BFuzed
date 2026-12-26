#pragma once
// What the program does with a file of Muse Glimmer (main.cpp asks the file's header first).
#include "config/engine_config.hpp"

namespace bfuzed::muse {
int run(const config::EngineConfig& c);                       // the process' exit code
// What a server starts a reply from: the creators' settings, or --generation-config's, then the command line's.
bool sampling_of(const config::EngineConfig& c, SamplingParams& out, std::string& err);

}  // namespace bfuzed::muse
