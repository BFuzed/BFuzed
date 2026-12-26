#pragma once
// The shared runtime at 64 rows and Muse Glimmer's vocabulary, in namespace bfuzed::muse::rt64: what runtime.hpp is at 16 rows, for the exact passes of two_clock.hpp. The same sources, compiled once
// more by runtime_wide_kernels.cu and runtime_wide_host.cpp. A file includes one of the instances: of two a compiler sees the first only (the checks at the end stop the other case).
#include "models/muse/geometry.hpp"

#include "f16_math.hpp"
#include "runtime/logprobs.hpp"
#include "runtime/suffix_drafter.hpp"
#include "sampler.hpp"
#include "serve/token_guard.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define BFUZED_SIZES_MUSE_WIDE
#define bfuzed bfuzed::muse::rt64
#include "model_sizes.hpp"
#include "runtime/accept_sample.hpp"
#include "runtime/controller.hpp"
#include "runtime/gen_loop.hpp"
#include "runtime/guarded_accept.hpp"
#undef bfuzed
#undef BFUZED_SIZES_MUSE_WIDE

namespace bfuzed::muse {
static_assert(rt64::kVocabSize == kVocab && rt64::kAccMaxT == 64 && rt64::kGenMaxRows == 64 && sizeof(rt64::AcceptOut) == 280, "a header of runtime/ was already included at other sizes");

struct StatePart { uint32_t at = 0, bytes = 0; };             // of a sampling state, multiples of 16
struct StateParts { StatePart part[3]; };
// What a commit changes in the state of a request with these parameters: with a copy of it a second state goes on from the same place.
StateParts accept_state_parts(const SamplingParams& sp);

}  // namespace bfuzed::muse
