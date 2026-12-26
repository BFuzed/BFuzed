#pragma once
// What the CLI and the server hold to decode: the drafter of the run and the runner, built on an initialised
// BFuzedEngine (its window engine). One object for --spec none | dflash2 | mtp.
#include "drafters.hpp"
#include "runner.hpp"

#include <string>

namespace bfuzed {
class BFuzedEngine;

// the tokens BpeTokenizer::is_eos accepts (<|endoftext|>, <|im_end|>): the device accept kernel stops on them
inline constexpr int32_t kStopTokens[2] = {248044, 248046};

struct SpecStack {
    Drafters drafters;
    SpecRunner runner;
    // opt.kind picks the drafter (it must be the one the engine was initialised for: it decides which taps the window engine
    // writes). Attaches the drafter to the engine's prefill.
    bool create(BFuzedEngine& engine, const SpecOptions& opt, std::string& err);
};

}  // namespace bfuzed
