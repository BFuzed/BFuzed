// The sizes that the shared runtime (accept / sample, the generation loop, the window controller, prompt lookup) is compiled for: the vocabulary and the rows of one window.
// One source, three instances: namespace bfuzed at the MoE model's sizes, and at Muse Glimmer's bfuzed::muse::rt and, for windows of up to 64 rows, bfuzed::muse::rt64, built by
// models/muse/runtime.hpp and runtime_wide.hpp, which rename the namespace.
// A guard per instance instead of #pragma once: a file may hold two (config/ and serve/ headers with the first, the runtime with another).
#if defined(BFUZED_SIZES_MUSE_WIDE)
#ifndef BFUZED_MODEL_SIZES_MUSE_WIDE_HPP
#define BFUZED_MODEL_SIZES_MUSE_WIDE_HPP
namespace bfuzed {
inline constexpr int kVocabSize = 202048;
inline constexpr int kMaxWindowRows = 64;
inline constexpr int kMaxTreeRows = 32;
inline constexpr bool kRaceDraw = true;
}  // namespace bfuzed
#endif
#elif defined(BFUZED_SIZES_MUSE)
#ifndef BFUZED_MODEL_SIZES_MUSE_HPP
#define BFUZED_MODEL_SIZES_MUSE_HPP
namespace bfuzed {
inline constexpr int kVocabSize = 202048;
inline constexpr int kMaxWindowRows = 16;                      // the token and 15 drafts
inline constexpr int kMaxTreeRows = 32;                        // a window that checks a tree of drafts has more rows than it can keep (models/muse/draft_tree.hpp); 0: no such windows
inline constexpr bool kRaceDraw = true;                        // how a row's random bits choose its token: f16_race (sampler.hpp)
}  // namespace bfuzed
#endif
#elif !defined(BFUZED_MODEL_SIZES_HPP)
#define BFUZED_MODEL_SIZES_HPP
namespace bfuzed {
inline constexpr int kVocabSize = 248320;
inline constexpr int kMaxWindowRows = 8;                       // the token and 7 drafts
inline constexpr int kMaxTreeRows = 0;
inline constexpr bool kRaceDraw = false;                       // the place of a uniform number in the running sums, likeliest token first
}  // namespace bfuzed
#endif
