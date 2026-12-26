#pragma once
// The server's sampling defaults from the checkpoint's Hugging Face generation_config.json (temperature, top_p, top_k; do_sample).
// Precedence, lowest first: the file, the command line (--sampling / --temp / --top-p / --top-k), the request's own fields.
#include <string>

#include "config/engine_config.hpp"
#include "sampler.hpp"

namespace bfuzed::config {
struct GenerationDefaults {
    bool has_temp = false, has_top_p = false, has_top_k = false;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
};

// Reads the file. Returns false with `err` set when it cannot be read or holds an invalid value (the server then does not start).
// A field the file does not have stays unset; `do_sample: false` is a temperature of 0.
bool parse_generation_defaults(const std::string& json_text, GenerationDefaults& out, std::string& err);

// Reads `path`. `loaded` is false when the file is absent (or `path` is "none"/empty): the server then keeps today's defaults.
// A file that exists but is unreadable or invalid returns false.
bool read_generation_defaults(const std::string& path, GenerationDefaults& out, bool& loaded, std::string& err);

// The sampling parameters the server starts from: `flags` (the command line's result) with every field the command line did not
// set taken from the file.
SamplingParams merge_generation_defaults(const SamplingParams& flags, const SamplingGiven& given, const GenerationDefaults& file);

}  // namespace bfuzed::config
