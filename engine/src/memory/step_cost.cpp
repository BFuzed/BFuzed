#include "memory/step_cost.hpp"

#include <algorithm>
#include <cmath>

namespace bfuzed {
namespace {
// ---- the reference card and the shapes the model is built from --------------------------------------------------------
constexpr double kRefGbps = 1792.0, kRefSms = 170.0;   // memory bandwidth and SMs of the reference card
constexpr double kCompPlainRef = 4.8;                  // ms, plain step on it
constexpr double kOverlap = 0.35;                      // the smaller of compute and host-link time that is not hidden under the larger one
constexpr double kDefaultExpertBytes = 4513280.0;      // the lossless level's expert slot

// A batch step computes every distinct expert its sequences route to: the mean distinct experts per layer U(N) of N different sequences (40 layers, top-8
// of 256), and what one more distinct expert of one layer takes on the reference card. Index = sequences - 1.
constexpr double kUnion[8] = {8.00, 15.26, 21.83, 27.76, 32.71, 37.66, 42.22, 46.77};
constexpr double kUnionUsRef = 8.9;
// The RAM misses per sequence of a batch step over those of one sequence alone: the union of the sequences' experts does not fit what one sequence keeps
// resident.
constexpr double kMissPerSeq[8] = {1.00, 1.33, 1.55, 1.65, 1.685, 1.72, 1.785, 1.85};

// Drafted cycles (one sequence): a DFlash2 cycle (the draft and the window of the drafted rows) costs about 1.6 x a plain step in compute, an MTP cycle about
// 1.5 x. How many tokens it commits depends on the text, which is not known at the start: typical values are the prior. A committed token of a drafted
// cycle has about 1.25 x the misses of a plain one.
constexpr double kDflashCycleComp = 1.6, kDflashTokPerCycle = 2.4, kDflashMissMult = 1.25;
constexpr double kMtpCycleComp = 1.5, kMtpTokPerCycle = 2.0, kMtpMissMult = 1.25;

// The share of the file-only routing that is still read from the drive after the RAM tier kept the experts read last (the SSD tier gives a freed
// RAM slot to the expert it just read): about half.
constexpr double kFileReadShare = 0.5;
constexpr int kTopK = 8;

double roofline(double comp_ms, double link_ms) { return std::max(comp_ms, link_ms) + kOverlap * std::min(comp_ms, link_ms); }

double h2d_b_per_ms(const MachineRates& r) { return (r.h2d_gbps > 1.0 ? r.h2d_gbps : kFallbackH2dGbps) * 1e6; }
double d2h_b_per_ms(const MachineRates& r) { return (r.d2h_gbps > 1.0 ? r.d2h_gbps : kFallbackD2hGbps) * 1e6; }

double expert_bytes_of(const StepCostIn& in) { return in.expert_bytes > 0.0 ? in.expert_bytes : kDefaultExpertBytes; }

// Model-file reads of one token of one sequence.
double file_reads_per_tok(const StepCostIn& in) {
    const double mass = std::clamp(in.file_mass, 0.0, 1.0);
    return static_cast<double>(std::max(1, in.layers)) * kTopK * mass * kFileReadShare;
}

double file_step_ms(const StepCostIn& in, double reads_in_step) {
    if (reads_in_step <= 0.0) return 0.0;
    const double L = static_cast<double>(std::max(1, in.layers));
    return L * file_layer_ms(reads_in_step / L, expert_bytes_of(in), in.rates);
}

}  // namespace

double gate_misses_per_tok(double E, double N) {
    // expert_misses_per_tok() of the planner is its KV/expert trade-off curve, for cards that hold few of the experts; once more than a third of them are
    // resident the engine misses far less than that curve says, about 33 * (1 - E/N)^0.94 a token. In between the two are joined log-linearly.
    if (N <= 0.0 || E >= N) return 0.0;
    auto few = [&](double e) { return 320.0 * std::pow(1.0 - e / N, 3.8); };
    auto most = [&](double e) { return 33.0 * std::pow(1.0 - e / N, 0.94); };
    const double e_lo = 0.244 * N, e_hi = 0.385 * N;
    if (E <= e_lo) return few(std::max(0.0, E));
    if (E >= e_hi) return most(E);
    const double t = (E - e_lo) / (e_hi - e_lo);
    return std::exp(std::log(few(e_lo)) * (1.0 - t) + std::log(most(e_hi)) * t);
}

double card_compute_scale(const MachineRates& r) {
    if (r.card_gbps <= 1.0 || r.card_sms <= 0) return 1.0;
    return std::max(1.0, std::max(kRefGbps / r.card_gbps, kRefSms / static_cast<double>(r.card_sms)));
}

double file_layer_ms(double reads, double bytes, const MachineRates& r) {
    if (reads <= 0.0) return 0.0;
    const double qd1 = r.file_qd1_ms > 0.0 ? r.file_qd1_ms : kFallbackFileQd1Ms;
    const double b8 = (r.file_qd8_gbps > 0.0 ? r.file_qd8_gbps : kFallbackFileQd8Gbps) * 1e6;   // bytes per ms
    // One read in flight costs its depth-1 time; several reads of one layer overlap and are bound by the drive's rate (980 PRO, 4.46 MB records:
    // depth 2 1.50 ms, depth 8 5.68 ms; this gives 1.42 and 5.66). A fraction below one is the expected time of a layer that may read nothing.
    if (reads <= 1.0) return reads * qd1;
    return std::max(qd1, reads * bytes / b8);
}

StepCost step_cost_plain(const StepCostIn& in, int seqs) {
    const int n = std::clamp(seqs, 1, 8);
    const double hw = card_compute_scale(in.rates);
    const double N = static_cast<double>(in.total_experts > 0 ? in.total_experts : 10240);
    const double L = static_cast<double>(std::max(1, in.layers));
    const double e_bytes = expert_bytes_of(in);
    StepCost c;
    c.comp_ms = kCompPlainRef * hw + kUnionUsRef * 1e-3 * hw * L * (kUnion[n - 1] - kUnion[0]);
    c.comp_ms += kCtxMsPerSeq * hw * static_cast<double>(n) * std::max(0.0, in.ctx_tokens) / kServeCtxTokens;
    c.misses = gate_misses_per_tok(in.resident_experts, N) * static_cast<double>(n) * kMissPerSeq[n - 1];
    c.link_ms = (c.misses * e_bytes + static_cast<double>(n) * in.kv_bytes_per_tok) / h2d_b_per_ms(in.rates) + c.misses * kMissFixedMs;
    c.wb_ms = c.misses * std::clamp(in.writeback_share, 0.0, 1.0) * e_bytes / d2h_b_per_ms(in.rates);
    // the file-only experts are the cold ones: sequences share them about as little as any expert (U(4) = 27.8 of 32)
    c.file_reads = file_reads_per_tok(in) * kUnion[n - 1] / kUnion[0];
    c.file_ms = file_step_ms(in, c.file_reads);
    c.ms_step = roofline(c.comp_ms, c.link_ms) + c.wb_ms + c.file_ms;
    c.ms_tok = c.ms_step;
    c.tok_s = c.ms_step > 0.0 ? 1000.0 * static_cast<double>(n) / c.ms_step : 0.0;
    return c;
}

StepCost step_cost_drafted(const StepCostIn& in, StepDraft d, double tok_per_cycle) {
    if (d == StepDraft::None) return step_cost_plain(in, 1);
    const bool df = d == StepDraft::Dflash2;
    const double cf = df ? kDflashCycleComp : kMtpCycleComp;
    const double tpc = tok_per_cycle > 0.0 ? tok_per_cycle : (df ? kDflashTokPerCycle : kMtpTokPerCycle);
    const double mm = df ? kDflashMissMult : kMtpMissMult;
    const double N = static_cast<double>(in.total_experts > 0 ? in.total_experts : 10240);
    const double e_bytes = expert_bytes_of(in);
    StepCost c;
    c.comp_ms = kCompPlainRef * card_compute_scale(in.rates) * cf + kCtxMsPerSeq * card_compute_scale(in.rates) * std::max(0.0, in.ctx_tokens) / kServeCtxTokens;
    c.misses = tpc * mm * gate_misses_per_tok(in.resident_experts, N) * (in.steady ? kSteadySoloMissShare : 1.0);
    c.link_ms = (c.misses * e_bytes + tpc * in.kv_bytes_per_tok) / h2d_b_per_ms(in.rates) + c.misses * kMissFixedMs;
    c.wb_ms = c.misses * std::clamp(in.writeback_share, 0.0, 1.0) * e_bytes / d2h_b_per_ms(in.rates);
    c.file_reads = kDraftFileFootprint * tpc * file_reads_per_tok(in);
    c.file_ms = file_step_ms(in, c.file_reads);
    c.ms_step = roofline(c.comp_ms, c.link_ms) + c.wb_ms + c.file_ms;
    c.ms_tok = c.ms_step / tpc;
    c.tok_s = c.ms_tok > 0.0 ? 1000.0 / c.ms_tok : 0.0;
    return c;
}

}  // namespace bfuzed
