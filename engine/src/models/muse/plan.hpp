#pragma once
// What a start of Muse Glimmer would come to (memory/forecast.hpp).
#include "memory/forecast.hpp"

#include <memory>

namespace bfuzed::muse {
// Null with `err`: the file or the words are no good. Reads the tables of the model file.
std::unique_ptr<Forecaster> forecaster(const config::EngineConfig& c, const PlanFacts& facts, std::string& err);

}  // namespace bfuzed::muse
