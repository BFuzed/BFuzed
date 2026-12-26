#pragma once
// From the command line to what the engine is told: which cards, which drafter, how much of the computer. Nothing is loaded, applied or said here: the start (run.cpp) and the plan of a start (plan.cpp) both
// begin with it.
#include "config/engine_config.hpp"
#include "config/gpu_select.hpp"
#include "engine.hpp"
#include "runtime/spec_stack.hpp"

#include <string>
#include <vector>

namespace bfuzed::qwen {
struct ChosenCards {
    gpu::GpuSpec spec;
    std::vector<gpu::GpuCard> visible;
    bool known = false;                                       // whether that list can be trusted
    gpu::GpuChoice choice;                                    // to be applied before the first CUDA call: the process then sees these cards alone, the main one as device 0 and the one that takes experts as device 1
};
bool choose_cards(const config::EngineConfig& c, EngineConfig& cfg, ChosenCards& out, std::string& err);

// The drafter: with --spec auto its files decide here; whether it pays is known after the memory plan, so the engine takes that last step itself. Returns a line for the log when that leaves none.
std::string engine_settings(const config::EngineConfig& c, EngineConfig& cfg, SpecOptions& spec);

}  // namespace bfuzed::qwen
