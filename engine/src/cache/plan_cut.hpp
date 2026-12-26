#pragma once
// The planner's speculative-row cut (dead_from) as pure functions of the device planner (cache/plan_body.cuh).
//
// A drafted row r >= 1 is charged for the misses it ADDS: a miss whose expert no earlier row of the window asked for (r is its first row;
// without row r that miss would not exist). Those misses are counted per row over the layers planned so far, split by where the expert is:
//   RAM-resident: one copy over the host link. Priced as it always was: their per-layer rate so far times the layers still to come
//     (this one included), at the planner's miss price.
//   only in the model file: one read from the drive, then the same copy (the file-read price plus the miss price). The reads this layer
//     needs are certain and charged exactly; the layers after it are projected from the rate so far. Reads of earlier layers are paid
//     already (sunk): they only inform the rate.
// That cost is weighed against what the rows >= d are expected to give back (lambda x P(row kept) x token time); the cut point ends the
// window for the rest of its layers: rows d .. live-1 are not planned any more, so they claim no RAM slot, post no read from the file and
// take no RAM expert's slot. Row 0 is never charged: it is always kept.
// The cut point: in a window with a file-only miss, the d that keeps the most net value (the rows d .. live-1 that, as a whole, give back
// the least against what they cost go; a free row before an expensive one stays, since one read from the drive can cost more than several
// rows are worth). In a window with RAM misses only, the smallest d whose rows cost more than they give back, as it always was.
// Nothing here changes a computed value: only which rows of a window are verified.
#include <cstdint>

#if defined(__CUDACC__)
#define BFUZED_CUT_HD __host__ __device__ __forceinline__
#else
#define BFUZED_CUT_HD inline
#endif
#if defined(__CUDA_ARCH__)
#define BFUZED_CUT_SERIAL _Pragma("unroll 1")   // thread 0 of the planner: short loops stay loops (registers)
#else
#define BFUZED_CUT_SERIAL
#endif

namespace bfuzed {
// The first row of a row mask (the lowest set bit), -1 for an empty mask.
BFUZED_CUT_HD int cut_first_row(uint32_t m) {
#if defined(__CUDA_ARCH__)
    return __ffs(static_cast<int>(m)) - 1;
#else
    for (int r = 0; r < 32; ++r)
        if ((m >> r) & 1u) return r;
    return -1;
#endif
}

// Adds this layer's first-row misses to the per-row counts. A leader p (lead[p] == p) that is neither resident (slot[p] >= 0) nor served by
// the peer card (peer[p] >= 0) is a miss. split = false (no SSD tier): every miss counts as RAM-resident; file[], cum_file[] and now_file[]
// are not touched. split = true: file[p] != 0 marks a miss whose expert lives only in the model file; it is added to cum_file (all layers so
// far) and to now_file (this layer, zeroed by the caller).
BFUZED_CUT_HD void cut_count(int n, bool split, const int* lead, const int* slot, const int* peer, const uint32_t* mask, const uint8_t* file,
                             int* cum_ram, int* cum_file, int* now_file) {
    if (!split) {
        BFUZED_CUT_SERIAL
        for (int p = 0; p < n; ++p) {
            if (lead[p] != p || slot[p] >= 0 || peer[p] >= 0) continue;
            const int r = cut_first_row(mask[p]);
            if (r >= 1) ++cum_ram[r];
        }
        return;
    }
    BFUZED_CUT_SERIAL
    for (int p = 0; p < n; ++p) {
        if (lead[p] != p || slot[p] >= 0 || peer[p] >= 0) continue;
        const int r = cut_first_row(mask[p]);
        if (r < 1) continue;
        if (file[p] != 0) {
            ++cum_file[r];
            ++now_file[r];
        } else {
            ++cum_ram[r];
        }
    }
}

// The cut point in [1, live] (`live`: no cut). net(d) = what rows d .. live-1 are expected to give back minus what they cost. A window with
// a file-only miss: the d with the lowest net(d) < 0 (ties: the largest such d, more rows kept), i.e. the cut that keeps the most net value;
// it never cuts deeper than the rule below. A window with RAM misses only: the smallest d with net(d) < 0 (the rule the cut always had).
// cum_ram / cum_file: the counts of cut_count for layers 0 .. layer, now_file: this layer's file-only ones; layers_total: the layers of a
// window; miss_ms / file_ms: the planner's prices of one miss / of one extra read from the file (planner milliseconds); t_tok_ms: the value
// of one committed token in the same units. split = false reads only cum_ram (the cut as it always was). With split = true the RAM term is
// the same expression and the file term is added only when the suffix has a file-only miss, so a window without one gets the same
// decision, bit for bit.
BFUZED_CUT_HD int cut_pick(int live, int layer, int layers_total, bool split, const int* cum_ram, const int* cum_file, const int* now_file,
                           const float* row_p, float miss_ms, float file_ms, float lambda, float t_tok_ms) {
    const float per_layer = 1.0f / static_cast<float>(layer + 1);
    const float to_go = static_cast<float>(layers_total - layer);
    float suf_m = 0.0f, suf_p = 0.0f;
    int pick = live;
    if (!split) {
        BFUZED_CUT_SERIAL
        for (int d = live - 1; d >= 1; --d) {
            suf_m += static_cast<float>(cum_ram[d]);
            suf_p += row_p[d];
            const float proj_miss_ms = suf_m * per_layer * to_go * miss_ms;
            const float rem_val_ms = lambda * suf_p * t_tok_ms;
            if (proj_miss_ms > rem_val_ms) pick = d;   // ends at the smallest d that qualifies
        }
        return pick;
    }
    const float after = static_cast<float>(layers_total - layer - 1);   // the layers after this one
    const float read_ms = miss_ms + file_ms;                             // a file-only miss: the read, then the copy
    float suf_f = 0.0f, suf_n = 0.0f;
    float best_net = 0.0f;   // net value of rows best_d .. live-1 (0: rows kept, no cut)
    int best_d = live;
    BFUZED_CUT_SERIAL
    for (int d = live - 1; d >= 1; --d) {
        suf_m += static_cast<float>(cum_ram[d]);
        suf_f += static_cast<float>(cum_file[d]);
        suf_n += static_cast<float>(now_file[d]);
        suf_p += row_p[d];
        float proj_miss_ms = suf_m * per_layer * to_go * miss_ms;
        if (suf_f > 0.0f) proj_miss_ms += (suf_n + suf_f * per_layer * after) * read_ms;
        const float rem_val_ms = lambda * suf_p * t_tok_ms;
        if (proj_miss_ms > rem_val_ms) pick = d;   // the smallest d that qualifies (a window with RAM misses only)
        const float net = rem_val_ms - proj_miss_ms;
        if (net < best_net) {                      // the cut that keeps the most net value (a window with a file-only miss)
            best_net = net;
            best_d = d;
        }
    }
    return suf_f > 0.0f ? best_d : pick;   // suf_f now covers every live row >= 1
}

// Ends the window at row `pick` (1 <= pick): every leader keeps only its rows < pick. A leader left without a row is no group any more
// (lead = -1: not logged, not counted, never a miss of this plan, so it claims and reads nothing); the returned mask holds those leaders
// (their pins are the caller's to release).
BFUZED_CUT_HD unsigned long long cut_apply(int n, int pick, int* lead, uint32_t* mask) {
    const uint32_t keep = (1u << pick) - 1u;
    unsigned long long dropped = 0ull;
    BFUZED_CUT_SERIAL
    for (int p = 0; p < n; ++p) {
        if (lead[p] != p) continue;
        const uint32_t m = mask[p] & keep;
        mask[p] = m;
        if (m == 0u) {
            lead[p] = -1;
            dropped |= 1ull << p;
        }
    }
    return dropped;
}

}  // namespace bfuzed
