#pragma once
// The shared runtime at Muse Glimmer's sizes (16 rows, 202,048 tokens), in namespace bfuzed::muse::rt: accept / sample (accept_state_*, launch_accept_*, AcceptOut), the guarded
// accept of a grammar and the log-probability ring (GuardedAccept, accept_plain, LpRing), the generation loop (run_generation, GenRequest, GenStats), the window controller and prompt
// lookup. The headers below are the ones of runtime/, read a second time with the sizes of model_sizes.hpp and the namespace renamed; runtime_kernels.cu and runtime_host.cpp
// compile their sources the same way. What does not depend on the sizes is brought in first and stays bfuzed's own, one type for both models: SamplingParams, TokenGuard,
// SuffixDrafter, row_logprobs.
//
// A file includes either this header or the MoE engine's runtime/ headers: of the two instances of a header a compiler sees the first only (the checks at the end stop the other case).
#include "models/muse/draft_tree.hpp"
#include "models/muse/geometry.hpp"
#include "models/muse/request.hpp"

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

#define BFUZED_SIZES_MUSE
#define bfuzed bfuzed::muse::rt
#include "model_sizes.hpp"
#include "runtime/accept_sample.hpp"
#include "runtime/controller.hpp"
#include "runtime/gen_loop.hpp"
#include "runtime/guarded_accept.hpp"
#include "runtime/prompt_lookup.hpp"
#include "runtime/spec_runner.hpp"
#undef bfuzed
#undef BFUZED_SIZES_MUSE

namespace bfuzed::muse {
static_assert(rt::kVocabSize == kVocab && rt::kMaxWindowRows == 16);
static_assert(rt::kAccMaxT == 16 && rt::kGenMaxRows == 16 && rt::kCtlMaxT == 16 && sizeof(rt::AcceptOut) == 88,
              "a header of runtime/ was already included at the MoE model's sizes");
static_assert(sizeof(rt::AcceptArgs) > 0 && sizeof(rt::GenRequest) > 0 && sizeof(rt::PromptLookup) > 0);

static_assert(rt::kMaxTreeRows == kTreeRows && rt::kAccMaxT == kTreeWay && sizeof(KeptWay) == 4 * (1 + kTreeWay));

// The accept of a window that checks a tree of drafts, its first a.T rows. Every row draws its token with the random bits of its depth; from the anchor's row the reply goes on to the
// child that holds the token drawn, and so on. `kept` (on the card) gets the rows it went through; the accept's record and the state are those of a plain window of that way. a.draft
// is not read.
inline void accept_tree(const rt::AcceptArgs& a, const DraftTree* tree, KeptWay* kept) {
    const int32_t* const pick = rt::launch_accept_select(a.logits, nullptr, nullptr, a.T, a.sp, a.state, a.s, 0u, 0u, tree->depth);
    rt::launch_accept_commit_tree(pick, tree->token, tree->parent, a.T, a.sp, a.state, a.d_out, a.mapped_out, &kept->rows, a.s);
}

// The accept of many requests of one window, in three launches for all of them instead of three for each: what rt::accept_plain does for each one, bit for bit. What it needs to know of a
// request lies on the card, written once when the request begins. Whatever draws from at most rt::kAccSmallK candidates can take part: accept_joins().
bool accept_joins(const SamplingParams& sp);
size_t accept_seat_bytes();
void accept_seat(void* seat, const SamplingParams& sp, uint64_t* state, rt::AcceptOut* d_out, rt::AcceptOut* mapped_out, cudaStream_t s);
struct AcceptJoint {
    const float* logits = nullptr;                            // of the window [rows][kVocab]
    const void* seats = nullptr;                              // [request] accept_seat_bytes() each
    const int32_t* token = nullptr;                           // on the card, of each row: what it computed. The rows of a request behind its first one are its drafts
    void* scratch = nullptr;                                  // on the card, accept_joint_bytes()
    const int32_t *of = nullptr, *place = nullptr;            // on the card, of each row: its request, its number among the request's rows
    const int32_t* request = nullptr;                         // on the card, of each share of the window
    int rows = 0, shares = 0;
    uint64_t row_in = 0, share_in = 0;                        // the rows and the shares that take part
    uint8_t row[64] = {}, keep[64] = {};                      // [share]: its first row; rows the accept looks at. Its record says how many tokens it keeps and which one is the last; of more than 16 it names
};                                                            // the first 16: all but the last one are the drafts
size_t accept_joint_bytes();
void launch_accept_joint(const AcceptJoint& a, cudaStream_t s);

}  // namespace bfuzed::muse
