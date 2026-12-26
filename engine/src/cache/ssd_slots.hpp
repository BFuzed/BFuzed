#pragma once
// Pure decisions of the SSD expert tier's RAM slots (no CUDA, no OS calls): when a trim is due and how many reclaimable slots it leaves, which RAM
// chunks may go back to the system, and which RAM-tier experts give their slot up when a read has no free one. The expert cache applies them.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define BFUZED_SSD_HD __host__ __device__ __forceinline__
#else
#define BFUZED_SSD_HD inline
#endif

namespace bfuzed {
// ---- trimming reclaimable slots (quiescent point) ---------------------------------------------------------------------------
// The planner takes a reclaimable RAM slot for every expert it reads from the model file and does not give it back while the expert stays
// in RAM; a trim at a quiescent point returns the slots of the coldest RAM-tier experts (they live in the file anyway). Every trim stops the
// decode (every stream drained, the tables copied to the host and back), so a trim refills each FIFO to a level that lasts: its low-water mark
// (the planner's alarm level, or the read floor) plus a burst reserve, the slots the FIFO gave out per second over the last second or two.
// The reserve decays with time, never with the number of trims: when it decayed at every trim, frequent trims made it collapse toward the
// alarm level, each trim returned a few slots and the next window asked again. Between two trims the reads of a burst take the in-graph
// sacrificial list (ssd_sac_next), which every quiescent point refills; a trim comes once per horizon while the planner keeps flagging, sooner only
// when a list could run dry (ssd_trim_due).

// The constants of the trim policy.
struct SsdTrimConfig {
    double horizon_s = 1.5;       // the burst reserve holds this many seconds of the peak consumption (a batch of requests that starts together);
                                  // while the planner keeps flagging, a trim comes once per horizon (a refill lasts about that long)
    double half_life_s = 2.0;     // the peak halves after this many seconds without a new one (it outlives the quiet gap between two bursts)
    double min_spacing_s = 0.25;  // the least time between two trims, unless a list could run dry (it matters when the horizon is set shorter)
    double budget_margin = 1.5;   // the read budget assumes a FIFO serves up to this many times its measured share of the reads (below the
                                  // alarm level the installs give slots back, which the budget does not count: a margin of its own)
    double share_floor = 0.02;    // ... and at least this share (a quiet class can become busy)
    int recent_steps = 8;         // an expert used within this many decode steps (a few windows) is being read now: returning its slot means
                                  // reading it again
};

// One FIFO's levels at a trim.
struct SsdTrimPolicy {
    int keep = 0;         // the planner's alarm level (it flags "few left" below it and then drops VRAM victims to the file instead of writing them back)
    int slots = 0;        // RAM slots of the FIFO's size class now: RAM-tier experts + reclaimable (chunks given back to the system are not counted)
    int read_floor = 0;   // the slots the widest window can take from this FIFO (ssd_read_floor)
    int base = 0;         // the quiet level (ssd_trim_base): a refill never aims lower, so one request alone does not trim every second or two
    // A quarter of the slots always stays with RAM-tier experts (the ones that are read often).
    int max_free() const { return std::max(0, slots - slots / 4); }
    // The low-water mark: the alarm level or the read floor, whichever is higher.
    int low_water() const { return std::max(0, std::min(std::max(keep, read_floor), max_free())); }
    // What a trim refills the FIFO to: the low-water mark plus the peak consumption (slots per second) over the horizon, at least the quiet level.
    int high_water(double peak_rate, double horizon_s) const {
        const int lw = low_water(), top = std::max(lw, max_free());
        const double reserve = std::ceil(std::max(0.0, peak_rate) * std::max(0.0, horizon_s));
        const double hw = std::max(static_cast<double>(lw) + reserve, static_cast<double>(std::min(base, top)));
        return static_cast<int>(std::min(hw, static_cast<double>(top)));
    }
    // A FIFO above its alarm level and within a sixteenth of its high-water mark is left alone: the sacrificial list takes so small a shortfall.
    bool worth_trimming(int len, int target) const { return target - len > std::max(1, target / 16) || (len < keep && len < target); }
};

// The quiet level of a FIFO: 512 slots, at most four alarm levels when the pool has several size classes (each class' FIFO is small then), at
// most the class' slots.
inline int ssd_trim_base(int keep, int slots, int classes) { return std::max(0, std::min({512, slots, classes == 1 ? slots : 4 * keep})); }

// What one FIFO gave out between two trims, and the peak it sets.
struct SsdFifoTrack {
    int base = -1;            // the FIFO's length after the last trim (-1: not looked at yet)
    int sac_taken = 0;        // listed experts whose RAM slot is of this class and that gave it up to a read since then
    double peak_rate = 0.0;   // peak consumption in slots per second (ssd_rate_update)
    double demand = 0.0;      // the slots given out, summed with the same decay (the read budget's share of this FIFO)
};

// The peak consumption of a FIFO in slots per second: what it gave out (`consumed`) over the `dt_s` seconds since the last look, or the old peak
// decayed by the time that passed, whichever is higher. The interval counts at least `min_dt_s`: a trim right after another one must not turn a
// handful of slots into a burst.
inline double ssd_rate_update(double peak, int consumed, double dt_s, double half_life_s, double min_dt_s) {
    const double dt = std::max(0.0, dt_s);
    const double decayed = half_life_s > 0.0 ? std::max(0.0, peak) * std::exp2(-dt / half_life_s) : 0.0;
    const double rate = static_cast<double>(std::max(0, consumed)) / std::max({dt, min_dt_s, 1e-3});
    return std::max(rate, decayed);
}

// The slots a FIFO gave out, summed with the same decay.
inline double ssd_demand_update(double sum, int consumed, double dt_s, double half_life_s) {
    const double decayed = half_life_s > 0.0 ? std::max(0.0, sum) * std::exp2(-std::max(0.0, dt_s) / half_life_s) : 0.0;
    return decayed + static_cast<double>(std::max(0, consumed));
}

// One FIFO at a trim: books what it gave out since the last trim, `dt_s` seconds ago (slots it lost + listed experts of its class that gave their
// slot up), unless `rebase` (a RAM give-back or take-back changed the FIFO in between: the difference is not consumption), and returns the level to
// refill it to: its high-water mark, or `len` when that is not worth a refill. The caller sets `base` to the length the refill reached.
inline int ssd_trim_target(SsdFifoTrack& t, const SsdTrimPolicy& pol, int len, double dt_s, bool rebase, const SsdTrimConfig& cfg) {
    if (!rebase && t.base >= 0) {
        const int consumed = std::max(0, t.base - len) + std::max(0, t.sac_taken);
        t.peak_rate = ssd_rate_update(t.peak_rate, consumed, dt_s, cfg.half_life_s, cfg.min_spacing_s);
        t.demand = ssd_demand_update(t.demand, consumed, dt_s, cfg.half_life_s);
    }
    t.sac_taken = 0;
    const int target = pol.high_water(t.peak_rate, cfg.horizon_s);
    return pol.worth_trimming(len, target) ? target : len;
}

// A RAM-tier expert a trim may send back to the file.
struct TrimCandidate {
    int gid = -1;
    float score = 0.0f;
    bool recent = false;   // used within the last SsdTrimConfig::recent_steps decode steps
};

// The experts a trim returns: the `need` lowest scores (ties: the lower gid) among the ones not used recently; fewer when not enough are cold.
inline std::vector<int> ssd_pick_returns(std::vector<TrimCandidate> cand, int need) {
    std::vector<int> out;
    if (need <= 0) return out;
    cand.erase(std::remove_if(cand.begin(), cand.end(), [](const TrimCandidate& c) { return c.recent; }), cand.end());
    const size_t n = std::min(cand.size(), static_cast<size_t>(need));
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(n), cand.end(),
                      [](const TrimCandidate& a, const TrimCandidate& b) { return a.score != b.score ? a.score < b.score : a.gid < b.gid; });
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(cand[i].gid);
    return out;
}

// The slots the lists can give out after a refill before any of them may run dry. A read of an expert whose RAM slot class is e takes a reclaimable
// slot of class e or a larger one (FIFO e, then e-1 .. 0), and only then the slot of a listed cold expert of class e .. 0 (ssd_sac_next). So what
// needs class e or a larger one draws on the FIFOs and the listed experts of classes 0..e. Per prefix 0..e: what it holds over `margin` times its
// share of what all FIFOs and lists give out (each FIFO's share at least `share_floor`; a share is measured per FIFO, so it already holds what the
// reads of smaller classes take there once their own FIFO ran empty); the smallest prefix decides. `share` is per FIFO on any scale (all zero:
// even shares).
inline long long ssd_read_budget(const int* fifo_len, const int* listed, const double* share, int classes, double margin, double share_floor) {
    if (classes <= 0) return 0;
    double tot = 0.0;
    for (int k = 0; k < classes; ++k) tot += std::max(0.0, share[k]);
    double have = 0.0, need = 0.0, best = -1.0;
    for (int e = 0; e < classes; ++e) {
        have += static_cast<double>(std::max(0, listed[e])) + static_cast<double>(std::max(0, fifo_len[e]));
        const double s = tot > 0.0 ? std::max(0.0, share[e]) / tot : 1.0 / static_cast<double>(classes);
        need += std::max(s, std::max(0.0, share_floor));
        const double b = have / (std::max(1.0, margin) * std::max(need, 1e-9));
        if (best < 0.0 || b < best) best = b;
    }
    return static_cast<long long>(std::floor(best));
}

// What the FIFOs and the lists give out per read posted: a read takes a slot, an install gives the expert's RAM slot back (the VRAM victim takes one
// again only while its FIFO is above the alarm level). The decayed sums of both, between 0.5 and 1 (1 before anything was measured): a burst of reads
// that are not installed takes a slot each.
inline double ssd_drain_per_read(double given_out, double reads) {
    if (reads <= 0.0) return 1.0;
    return std::clamp(given_out / reads, 0.5, 1.0);
}

// Whether a trim is due, decided at every window enqueue from the mapped status word and read counter (no device access). Only after the planner
// flagged that a FIFO fell below its alarm level or that a read took a listed expert's slot (`few`). Under a steady load the flag is up almost all
// the time (above the alarm level the write-backs of VRAM victims take the free slots, below it the victims go to the file and the installs give
// slots back, so a busy FIFO sits near its alarm level), so the flag alone does not decide: a trim is due once per horizon (the refill lasts about
// that long; never sooner than `min_spacing_s`), and at once when what the lists gave out since they were refilled (`used`: the reads posted since,
// plus what the windows in flight may still post, times the drain per read) reaches the budget: a list could run dry, and a read with no slot at all
// fails its request.
inline bool ssd_trim_due(bool few, double since_trim_s, long long used, long long budget, const SsdTrimConfig& cfg) {
    if (!few) return false;
    if (used >= budget) return true;
    return since_trim_s >= std::max(cfg.min_spacing_s, cfg.horizon_s);
}

// The reads one decode window can post: every layer routes at most min(experts, rows * top_k) distinct experts, and `file_share` of them (the plan's
// estimate of the routing that is read from the model file, doubled for a burst and at least a tenth) live in the file only.
inline int ssd_window_reads(int layers, int rows, double file_share, int experts = 256, int top_k = 8) {
    const double share = std::min(1.0, std::max(0.10, 2.0 * file_share));
    const int per_layer = std::min(experts, std::max(1, rows) * top_k);
    return static_cast<int>(std::ceil(share * static_cast<double>(std::max(0, layers)) * static_cast<double>(per_layer)));
}

// The slots of one FIFO that a trim leaves free: two widest windows' worth of its share of `window_reads` (the experts of the class over all experts;
// two windows so a burst of requests does not need a trim at every window), at least the alarm level and at most three quarters of the FIFO. A window
// that needs more finds the cold experts that give their slot up (ssd_sac_next): the floor is the performance level, the sacrificial list the guarantee.
inline int ssd_read_floor(int window_reads, int class_experts, int all_experts, int keep, int cap) {
    const double share = all_experts > 0 ? static_cast<double>(class_experts) / static_cast<double>(all_experts) : 1.0;
    const int need = static_cast<int>(std::ceil(2.0 * static_cast<double>(window_reads) * share));
    return std::max(0, std::min(std::max(need, keep), cap - cap / 4));
}

// ---- waiting for reads ------------------------------------------------------------------------------------------------------------
// A wait for the reads the host has posted ends when they are done; it fails only when no read has completed for `limit` (a drive that stopped), never
// because the reads of a busy drive take long in all: every completion restarts the clock. Times are in any unit (the device uses its nanosecond timer).
struct SsdWait {
    uint32_t done = 0;                    // completed reads seen last
    unsigned long long since = 0;         // when that count last changed
};
BFUZED_SSD_HD void ssd_wait_start(SsdWait& w, uint32_t done_now, unsigned long long now) {
    w.done = done_now;
    w.since = now;
}
// True when the wait has stalled: the completed count did not change for longer than `limit`.
BFUZED_SSD_HD bool ssd_wait_stalled(SsdWait& w, uint32_t done_now, unsigned long long now, unsigned long long limit) {
    if (done_now != w.done) {
        w.done = done_now;
        w.since = now;
        return false;
    }
    return now - w.since > limit;
}

// ---- RAM chunks going back to the system (--dynamic-ram) ----------------------------------------------------------------------
struct RetireChunk {
    int index = 0;        // chunk number
    int n_live = 0;       // experts that live only in this chunk's slots
    double heat = 0.0;    // summed score of those experts
    int n_home = 0;       // stale copies (homes of experts that sit in VRAM) in the chunk
    int n_inflight = 0;   // slots an SSD read is still filling, or that a window has claimed and not published: the chunk cannot go
};

// The chunks that may be given back, cheapest first: no live expert at all, then the coldest, then the fewest homes; a chunk with a slot in
// flight is never listed (a read that lands in memory the system took back, or a window that finds its slot gone, is the failure to prevent).
inline std::vector<int> ssd_retire_order(const std::vector<RetireChunk>& chunks) {
    std::vector<const RetireChunk*> v;
    for (const RetireChunk& c : chunks)
        if (c.n_inflight == 0) v.push_back(&c);
    std::stable_sort(v.begin(), v.end(), [](const RetireChunk* a, const RetireChunk* b) {
        if ((a->n_live > 0) != (b->n_live > 0)) return a->n_live == 0;
        if (a->n_live > 0 && a->heat != b->heat) return a->heat < b->heat;
        return a->n_home < b->n_home;
    });
    std::vector<int> out;
    for (const RetireChunk* c : v) out.push_back(c->index);
    return out;
}

// ---- RAM-tier experts that give their slot up when a read finds no reclaimable one -----------------------------------------------
struct SacCandidate {
    int gid = -1;
    int slot = -1;
    float score = 0.0f;
    int slot_class = 0;   // size class of the RAM slot (0 = the largest)
    bool recent = false;  // used within the last few decode steps (SsdTrimConfig::recent_steps): listed after every other one
};

// Per size class of the slot, the `per_class` coldest candidates, coldest first (ties: lowest slot); the ones used recently come after all the
// others (they are being read now: they give their slot up only when nothing else is left). A slot of class k holds every expert of class >= k,
// so the planner asks the class of the expert it reads and the larger ones.
inline std::vector<std::vector<SacCandidate>> ssd_pick_sacrificial(const std::vector<SacCandidate>& live, int classes, int per_class) {
    std::vector<std::vector<SacCandidate>> out(static_cast<size_t>(std::max(1, classes)));
    for (const SacCandidate& c : live) {
        const size_t k = static_cast<size_t>(std::clamp(c.slot_class, 0, static_cast<int>(out.size()) - 1));
        out[k].push_back(c);
    }
    for (auto& v : out) {
        std::stable_sort(v.begin(), v.end(), [](const SacCandidate& a, const SacCandidate& b) {
            if (a.recent != b.recent) return !a.recent;
            return a.score != b.score ? a.score < b.score : a.slot < b.slot;
        });
        if (static_cast<int>(v.size()) > per_class) v.resize(static_cast<size_t>(per_class));
    }
    return out;
}

// The planner's side of the list. `rec` is one slot class' record: rec[0] = entries, rec[1] = next
// to try, then (gid, slot) pairs. The next entry that is still the live, published copy of its expert (ramix / holder agree), not busy, and not an
// expert the layer being planned routes is handed out; entries passed over are not looked at again. Nothing but rec[1] changes: the caller moves the
// expert to the model file (ramix = -1, loc = null, holder[slot] = -1).
template <class Busy>
BFUZED_SSD_HD bool ssd_sac_next(int32_t* rec, const int32_t* ramix, const int32_t* holder, int layer, const int32_t* routed, int n_routed, Busy&& busy,
                                int& gid_out, int& slot_out) {
    const int len = rec[0];
    int i = rec[1];
    for (; i < len; ++i) {
        const int g = rec[2 + 2 * i];
        const int sp = rec[3 + 2 * i];
        if (g < 0 || sp < 0 || ramix[g] != sp || holder[sp] != g) continue;   // gone, or its bytes are not (yet) published
        if (busy(sp)) continue;
        bool in_use = false;
        if (g / 256 == layer)
            for (int q = 0; q < n_routed && !in_use; ++q) in_use = (g % 256) == routed[q];
        if (in_use) continue;
        rec[1] = i + 1;
        gid_out = g;
        slot_out = sp;
        return true;
    }
    rec[1] = i;
    return false;
}

// The planner's last resort when the lists ran dry: from `*cursor` on, once round the RAM slots [0, n), the
// first slot that holds the live, published copy of a RAM-tier expert (ramix / holder agree), is not busy and does not hold an expert the layer being
// planned routes. `*cursor` moves past it. Nothing else changes: the caller moves the expert to the model file (ramix = -1, loc = null, holder = -1).
template <class Busy>
BFUZED_SSD_HD bool ssd_scan_next(int32_t* cursor, int n, const int32_t* ramix, const int32_t* holder, int layer, const int32_t* routed, int n_routed,
                                 Busy&& busy, int& gid_out, int& slot_out) {
    if (n <= 0) return false;
    int sp = (*cursor >= 0 && *cursor < n) ? *cursor : 0;
    for (int i = 0; i < n; ++i, sp = sp + 1 < n ? sp + 1 : 0) {
        const int g = holder[sp];
        if (g < 0 || ramix[g] != sp) continue;   // free, a stale copy of a VRAM resident, a read in flight
        if (busy(sp)) continue;
        bool in_use = false;
        if (g / 256 == layer)
            for (int q = 0; q < n_routed && !in_use; ++q) in_use = (g % 256) == routed[q];
        if (in_use) continue;
        *cursor = sp + 1 < n ? sp + 1 : 0;
        gid_out = g;
        slot_out = sp;
        return true;
    }
    return false;
}

}  // namespace bfuzed
