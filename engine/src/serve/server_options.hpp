#pragma once
// From the command line to the server's options: what every model shares. The program adds what its engine decides (max_seq, slots) and the services of this model (pictures, documents).
#include <string>

#include "config/engine_config.hpp"
#include "serve/api.hpp"

namespace bfuzed {
// Where a picture, video or document named by URL or path may come from. False with `err`, which names the option.
bool media_policy_of(const config::EngineConfig& c, MediaPolicy& out, std::string& err);
ServerOptions server_options(const config::EngineConfig& c, const ChatDialect& lang, const SamplingParams& sampling);
// The same from the words of a command line, for a server that runs and gets new settings. `sampling_of`: the model's own way from the command line to the sampling.
using SamplingOf = bool (*)(const config::EngineConfig& c, SamplingParams& out, std::string& err);
bool read_server_options(const std::vector<std::string>& words, const ChatDialect& lang, SamplingOf sampling_of, ServerOptions& out, std::string& err);

}  // namespace bfuzed
