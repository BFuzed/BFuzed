#pragma once
// One step-cost model for the automatic choices made at start-up (pure host code).
//
// The time of one decode step (one row per sequence) or of one drafted cycle on this machine, from the rates measured at start
// (memory/machine_rates.hpp) and the memory plan:
//   compute      a plain step of the reference card scaled to this card by memory bandwidth and SM count; a batch step grows by
//                the distinct experts its sequences touch, a drafted cycle by a constant factor;
//   host link    the RAM misses of the experts that are not on the card(s) (and the RAM KV blocks) over the measured host -> card rate,
//                overlapped with the compute as a roofline;
//   write-back   an exclusive tier writes an evicted expert that has no copy in RAM back over the card -> host rate;
//   model file   the experts kept in the model file are read on demand: a layer waits for its reads (depth-1 price per read, the
//                depth-8 rate once several reads of one layer are in flight).
// The runtime controller stays the final judge of drafting; this model only chooses the starting point.
#include <cstdint>

#include "memory/machine_rates.hpp"

namespace bfuzed {
enum class StepDraft : uint8_t { None = 0, Dflash2 = 1, Mtp = 2 };

struct StepCostIn {
    MachineRates rates;              // measured at start; a 0 field takes the fallback (card: the reference card)
    int total_experts = 10240;       // routed experts of the run (every expert layer)
    int layers = 40;                 // expert layers one token routes through
    double resident_experts = 0.0;   // experts on the card(s): the main card's plan plus the second card's
    double expert_bytes = 0.0;       // mean bytes of one expert record (0 = 4.3 MiB, the lossless level)
    double kv_bytes_per_tok = 0.0;   // host-link bytes of the RAM KV blocks per token (the plan's est_kv_bytes_per_tok)
    double file_mass = 0.0;          // share (0..1) of the routing that lands on experts kept in the model file
    double writeback_share = 0.0;    // share (0..1) of RAM misses whose evicted expert has no copy in RAM and is written back
    // A long-running server load (the --parallel choice) instead of a short run (the command line, --spec auto):
    double ctx_tokens = 0.0;         // the context every decoded sequence is priced at (kCtxMsPerSeq; 0: short prompts)
    bool steady = false;             // a request alone has decoded long enough for the expert cache to follow its text (kSteadySoloMissShare)
};

struct StepCost {
    double ms_step = 0.0;        // one step (plain) or one drafted cycle
    double ms_tok = 0.0;         // per token of one sequence: ms_step / committed tokens of the step for that sequence
    double tok_s = 0.0;          // aggregate tokens per second of all sequences
    double comp_ms = 0.0;        // compute of the step
    double link_ms = 0.0;        // host -> card traffic of the step
    double wb_ms = 0.0;          // card -> host write-backs of the step
    double file_ms = 0.0;        // model-file reads the step waits for
    double misses = 0.0;         // RAM misses of the step (all sequences)
    double file_reads = 0.0;     // model-file reads of the step
};

// RAM misses per plain token as a function of the experts E that stay on the card(s), of N.
double gate_misses_per_tok(double E, double N);

// How much slower than the reference card a plain step of this card computes (>= 1; 1 when the card is not known).
double card_compute_scale(const MachineRates& r);

// Time (ms) one layer waits for `reads` model-file reads of `bytes` each, posted at once.
double file_layer_ms(double reads, double bytes, const MachineRates& r);

// The model-file footprint of drafting: with part of the routing in the model file, a drafted run reads this many times the file reads of a plain
// token per committed token, at the prior committed tokens per cycle (the start-up choice does not know the text). The drafting planner cuts a
// window before the rows whose file reads cost more than they are expected to give, so the committed rows read about what plain decoding reads;
// what is left is fewer committed tokens per cycle where the file is read often.
inline constexpr double kDraftFileFootprint = 1.2;

// The part of a RAM miss that is not the copy over the host link: the fill's setup, the victim's tables and the layer that waits for its fills.
// It is not hidden under the compute.
inline constexpr double kMissFixedMs = 0.035;

// A request alone in a long-running load: the expert cache has followed its text, and the misses of its drafted cycles are this share of what
// the miss curve and the drafted multiplier give, which are those of short runs.
inline constexpr double kSteadySoloMissShare = 0.15;

// The context price of a sequence: every step of a batch (each of its rows) and every drafted cycle (its rows share the sequence's KV) reads the
// sequence's context once: the indexer over all of it, its selected KV blocks, the tiered staging of a divided hot budget. Scaled by the card like the
// compute and linearly by the context.
inline constexpr double kCtxMsPerSeq = 0.25;        // ms at kServeCtxTokens
inline constexpr double kServeCtxTokens = 8192.0;   // the context a long-running server load is priced at

// One plain row per sequence, `seqs` sequences in the step (1..8).
StepCost step_cost_plain(const StepCostIn& in, int seqs);

// One sequence, drafted cycles: per committed token. `tok_per_cycle` 0 = the prior (the drafter's typical committed tokens per cycle).
StepCost step_cost_drafted(const StepCostIn& in, StepDraft d, double tok_per_cycle = 0.0);

// Drafting is chosen only when it is predicted faster than plain decoding by at least this share.
inline constexpr double kDraftMinGain = 0.02;
inline bool draft_predicted_faster(double ms_draft, double ms_plain) { return ms_draft > 0.0 && ms_draft * (1.0 + kDraftMinGain) <= ms_plain; }

}  // namespace bfuzed
