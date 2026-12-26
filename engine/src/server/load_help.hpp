#pragma once
// A model did not load. What the engine says of it is for the terminal and the log: every figure, every option. Whoever sits in front of the screen gets one short sentence, and the key that solves it.
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed {
struct LoadTrouble {
    std::string message;                                      // the engine's own words
    std::string id, level;                                    // "qwen4-35b/BFuzed8.88", "BFuzed8.88"
    std::vector<std::string> custom;                          // what was set by hand and takes memory: "max-seq", "kv", "parallel", "vram", "ram", "ram-reserve"
    std::string smaller, smaller_name;                        // the next smaller level of this model that is here: its id, "BFuzed6.59"
    std::optional<std::pair<std::string, double>> holder;     // the other program that holds most of the VRAM: its name, GB
};
struct LoadHelp {
    std::string text;                                         // "11.8 GB of VRAM are needed, 9.2 GB are free. ComfyUI uses 6.2 GB."
    std::string keys;                                         // JSON, as the keys of a note; "[]": there is nothing that a key could do
    std::string line;                                         // for the terminal, behind the model's name: "needs 11.8 GB of VRAM, 9.2 of 31.8 GB free"; empty: there is nothing shorter than the engine's own words
};
LoadHelp load_help(const LoadTrouble& t);
std::string ways_text(const std::string& options);            // "close other GPU programs, a shorter --ctx-size, or --kv int8" out of EngineEnd::ways

}  // namespace bfuzed
