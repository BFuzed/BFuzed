#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "f16_exact_sum.hpp"
#include "f16_math.hpp"
#include "list_sampler.hpp"

namespace bfuzed {
inline constexpr int kPenaltyWindowMax = 4096;

// One request's token biases (OpenAI `logit_bias`): sorted by token id, ids unique and inside the vocabulary. A bias of
// kLogitBanBias bans the token (see logit_bias_apply).
using LogitBiasList = std::vector<std::pair<int32_t, float>>;
inline constexpr float kLogitBanBias = -100.0f;
inline constexpr float kLogitBanned = -1.0e30f;   // what a banned token's logit becomes (finite: no arithmetic step meets an infinity)

// The biased logit of one token: l + bias, or kLogitBanned for a ban (bias <= -100). Single IEEE operations only.
F16_HD float logit_bias_apply(float l, float bias) { return bias <= kLogitBanBias ? kLogitBanned : f16_fadd(l, bias); }

// l - (count * freq + pres): the presence / frequency subtraction of a token generated `count` (> 0) times. Separate IEEE operations
// (no fused multiply-add), the same bits on the host and on the device.
F16_HD float f16_penalty_count(float l, uint32_t count, float freq, float pres) {
    return f16_fsub(l, f16_fadd(f16_fmul(static_cast<float>(count), freq), pres));
}

// Sampling parameters. Order of operations (the arithmetic is shared by the CPU sampler and the device accept kernels):
//   0. logit_bias (added to the raw logits; a ban replaces the logit),
//   1. repetition penalty (HF style, over prompt + generated tokens),
//   2. presence and frequency penalties (generated tokens only, one subtraction):
//        l -= count * frequency_penalty + (count > 0 ? presence_penalty : 0), as llama.cpp,
//   3. temperature,
//   4. min_p and top_k (pure thresholds, order between them is irrelevant),
//   5. top_p on the renormalised survivors,
//   then a draw. temp <= 0 is exact greedy argmax (taken after the penalties).
// A request that sets one of the list-scoped samplers (list_scoped()) runs koboldcpp's chain instead (list_sampler.hpp):
//   0-2 as above, top_k (1..kListMax), top_a, tfs, typical, top_p, min_p, the temperature stage (temperature, or dynamic temperature,
//   then smoothing), xtc, then the draw. Every other request keeps the chain above, bit for bit.
// penalty_last_n >= 0 restricts all three penalties to the last penalty_last_n tokens of the history (prompt + generated).
struct SamplingParams {
    float temp = 0.0f;               // 0.0 = greedy
    float top_p = 0.95f;             // <= 0 or >= 1: off
    int top_k = 20;                  // <= 0: off
    float min_p = 0.0f;              // 0: off; keeps tokens with p >= min_p * p_max
    float presence_penalty = 0.0f;   // 0: off
    float frequency_penalty = 0.0f;  // 0: off
    float repetition_penalty = 1.0f; // 1: off
    uint64_t seed = 42;
    std::shared_ptr<const LogitBiasList> logit_bias;   // null or empty: off
    // Per-phase temperature (`thinking_temperature`): the rows of a reply that come before its closing tag are sampled at think_temp, the
    // rest at temp. Only a reply that starts inside a think block has a thinking phase (think_close >= 0: the token id of the closing tag).
    float think_temp = -1.0f;        // < 0: off
    int32_t think_close = -1;        // the closing tag's token id; < 0: off
    // List-scoped samplers (they run on the top_k survivors and need top_k 1..64), koboldcpp's definitions.
    float top_a = 0.0f;              // 0: off; keeps tokens with p >= top_a * p_max^2
    float tfs = 0.0f;                // tail-free sampling z; 0 or 1: off
    float typical = 0.0f;            // locally typical sampling mass; 0 or 1: off
    float xtc_probability = 0.0f;    // 0: off; chance per row that the XTC cut is applied
    float xtc_threshold = 0.1f;      // XTC: tokens with p >= threshold are cut, except the least likely of them
    float dynatemp_min = 0.0f;       // dynamic temperature range; min == max: off
    float dynatemp_max = 0.0f;
    float dynatemp_exponent = 1.0f;
    float smoothing_factor = 0.0f;   // 0: off (quadratic / cubic logit smoothing)
    float smoothing_curve = 1.0f;
    // Penalty window over the most recent tokens of the row's history (0..4096); -1: absent = repetition over prompt + generated,
    // presence / frequency over the generated tokens (OpenAI semantics).
    int penalty_last_n = -1;         // 0: no penalties at all; above kPenaltyWindowMax: the window is kPenaltyWindowMax

    bool has_penalties() const {
        return penalty_last_n != 0 && (presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f);
    }
    // The penalty window in tokens, 0 when the penalties count the whole history (penalty_last_n absent).
    int penalty_window() const { return penalty_last_n < 0 ? 0 : (penalty_last_n < kPenaltyWindowMax ? penalty_last_n : kPenaltyWindowMax); }
    // The list-scoped chain's parameters; the chain's list is the top_k survivors, so top_k must be in 1..kListMax (the request
    // front end refuses anything else; the sampler clamps the list to kListMax).
    ListChain list_chain() const {
        return ListChain{top_a, tfs, typical, top_p, min_p, xtc_probability, xtc_threshold, dynatemp_min, dynatemp_max, dynatemp_exponent,
                         smoothing_factor, smoothing_curve};
    }
    bool has_logit_bias() const { return logit_bias && !logit_bias->empty(); }
    // Any of the list-scoped samplers is on: the request runs the list-scoped chain.
    bool list_scoped() const {
        return top_a > 0.0f || (tfs > 0.0f && tfs < 1.0f) || (typical > 0.0f && typical < 1.0f) || xtc_probability > 0.0f ||
               dynatemp_min != dynatemp_max || smoothing_factor > 0.0f;
    }
    bool has_think_phase() const { return think_temp >= 0.0f && think_close >= 0; }

    // Official Qwen4-35B-A3B README presets.
    static SamplingParams thinking() {
        SamplingParams p; p.temp = 1.0f; p.top_p = 0.95f; p.top_k = 20; p.min_p = 0.0f;
        p.presence_penalty = 0.0f; p.repetition_penalty = 1.0f; return p;
    }
    static SamplingParams non_thinking() {
        SamplingParams p; p.temp = 0.7f; p.top_p = 0.80f; p.top_k = 20; p.min_p = 0.0f;
        p.presence_penalty = 1.5f; p.repetition_penalty = 1.0f; return p;
    }
    // "thinking" | "nonthinking" | "non-thinking" | "greedy"; returns false for unknown names. Keeps the seed.
    bool apply_preset(const std::string& name) {
        const uint64_t keep_seed = seed;
        if (name == "thinking") *this = thinking();
        else if (name == "nonthinking" || name == "non-thinking" || name == "non_thinking") *this = non_thinking();
        else if (name == "greedy") *this = SamplingParams();
        else return false;
        seed = keep_seed;
        return true;
    }
};

// A draw as a race: every candidate that is left (p: its probability up to a common factor) starts at 0 and arrives at -ln(v) / p, v a uniform number of its own made from the row's 64 random bits
// and its token id; the first one home is the token. That is a draw from the distribution, like the place of one uniform number in the running sums. The difference: when the
// probabilities move a little (a compressed copy of the model, or its high planes alone), the same bits nearly always choose the same token. The sums are ordered by probability, so there two
// tokens of nearly equal probability change places at the slightest move, and everything between their borders with them: 3 to 9 times as many different tokens.
F16_HD uint64_t f16_race_bits(uint64_t bits, int32_t id) {     // the token's own random bits
    uint64_t x = bits + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(static_cast<uint32_t>(id)) + 1ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
F16_HD double f16_race(uint64_t bits, int32_t id, double p) {
    if (f16_fix_term(p) == 0ull) return f16_double_from_bits(0x7FF0000000000000ull);   // too small to count in the sums: it never arrives
    const uint64_t x = f16_race_bits(bits, id);
    return f16_ddiv(-f16_log(f16_dmul(f16_dadd(static_cast<double>(x >> 11), 0.5), 1.1102230246251565404e-16)), p);
}

}  // namespace bfuzed
