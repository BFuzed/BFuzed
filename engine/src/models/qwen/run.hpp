#pragma once
// The program for Qwen4-35B-A3B: one reply, a chat or the server, as the command line says. Returns the exit code.
#include "config/engine_config.hpp"

namespace bfuzed::qwen {
int run(config::EngineConfig& c);
// What a server starts a reply from: what the model's makers recommend, then the command line.
bool sampling_of(const config::EngineConfig& c, SamplingParams& out, std::string& err);

}  // namespace bfuzed::qwen
