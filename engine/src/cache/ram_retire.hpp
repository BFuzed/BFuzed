#pragma once
// Pure decisions of a RAM give-back (no CUDA, no OS calls): which chunks of the expert cache's RAM pool go back to the system, where the experts
// that live only in those chunks go (into a reclaimable slot of the pool that stays, or, with the SSD tier armed, to the model file: every
// expert's lossless home), and the floor the reclaimable slots of the pool never go below (the places a prompt's workspace lease, KV pages and the
// cold KV the running requests were promised count on). The expert cache applies the plan at a quiescent point.
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

namespace bfuzed {
// An expert that lives only in RAM slot `slot` (not in VRAM, not in the file).
struct RetireLive {
    int gid = -1;
    int slot = -1;
    int cls = 0;          // its size class: a slot of class <= cls holds it (classes largest first)
    float score = 0.0f;   // its decayed use: the coldest go to the file first
};

// The RAM pool as a give-back sees it.
struct RetirePool {
    int classes = 1;                       // slot size classes, largest first
    std::vector<int> class_first;          // [classes + 1]: slots [class_first[k], class_first[k + 1]) are of class k
    std::vector<uint64_t> class_bytes;     // [classes]: bytes of one slot of class k
    std::vector<int> chunk_lo;             // [chunks + 1]: chunk c = slots [chunk_lo[c], chunk_lo[c + 1]) (one class each)
    std::vector<std::vector<int>> fifo;    // [classes]: the reclaimable slots of class k, oldest first
    std::vector<RetireLive> live;          // the experts that live only in RAM, in gid order
};

// What the reclaimable slots that stay must still hold. Each part is a floor only where the pool is above it now: a give-back never takes a part
// below its floor, nor further below where it already is (so a pool that is short already can still give back chunks that hold no reclaimable slot).
struct RetireFloor {
    std::vector<int> prefix;   // [k]: reclaimable slots of classes 0..k (a slot of class j <= k holds any expert of class k)
    int total = 0;             // reclaimable slots of every class
    uint64_t bytes = 0;        // their bytes
};

struct RetireMove {
    int gid = -1;
    int from = -1;   // its RAM slot in a chunk that goes back
    int to = -1;     // the reclaimable slot it is copied to; -1: it stays in the model file
};

struct RetirePlan {
    std::vector<int> chunks;          // the chunks that go back, in the order they were taken
    std::vector<RetireMove> moves;    // every expert that lived only in them
    std::vector<int> take_front;      // [classes]: relocation targets taken from the front of FIFO k (once the slots of the chunks are out of it)
    int relocated = 0, dropped = 0;
};

namespace retire_detail {
// Reclaimable slots per class that stay -> do they meet the floor (each part: min(floor, now))?
inline bool floors_ok(const RetirePool& p, const RetireFloor& f, const std::vector<int>& stay, const std::vector<int>& pre_now, int total_now,
                      uint64_t bytes_now) {
    int pre = 0;
    uint64_t bytes = 0;
    for (int k = 0; k < p.classes; ++k) {
        pre += stay[static_cast<size_t>(k)];
        bytes += static_cast<uint64_t>(stay[static_cast<size_t>(k)]) * p.class_bytes[static_cast<size_t>(k)];
        const int need = k < static_cast<int>(f.prefix.size()) ? f.prefix[static_cast<size_t>(k)] : 0;
        if (pre < std::min(need, pre_now[static_cast<size_t>(k)])) return false;
    }
    return pre >= std::min(f.total, total_now) && bytes >= std::min(f.bytes, bytes_now);
}

// Every expert of `lv` finds a reclaimable slot among `avail` (per class), in the given order, each the slot class closest to its own (its own,
// else the next larger): the targets the copy takes. False when one finds none.
inline bool relocate_all(const RetirePool& p, const std::vector<int>& avail, const std::vector<int>& lv, std::vector<int>& take, std::vector<int>* to_class) {
    take.assign(static_cast<size_t>(p.classes), 0);
    if (to_class) to_class->clear();
    for (const int i : lv) {
        int k = p.live[static_cast<size_t>(i)].cls;
        k = std::min(k, p.classes - 1);
        while (k >= 0 && take[static_cast<size_t>(k)] >= avail[static_cast<size_t>(k)]) --k;
        if (k < 0) return false;
        ++take[static_cast<size_t>(k)];
        if (to_class) to_class->push_back(k);
    }
    return true;
}

}  // namespace retire_detail

// Where the experts that live only in the chunks that go back are sent.
enum class RetireMode {
    Copy,         // into reclaimable slots that stay; a chunk whose experts do not all fit there (above the floor) does not go (no SSD tier)
    CopyOrFile,   // as Copy when they all fit; else the hottest are copied while the floor holds and the others stay in the model file (an armed, empty tier)
    File,         // they all stay in the model file (experts already live there: the reclaimable slots are the reads' places)
};

// The give-back of up to `want` chunks, tried cheapest first (`order`: chunk indices, ssd_retire_order; chunks with a slot in flight are not in it). A
// chunk is taken when the pool that stays still meets the floor:
//  - (Copy, CopyOrFile) its experts and those of the chunks taken before it all find a reclaimable slot that stays, and the floor holds after those
//    copies: they are copied (the plan the pool always had without the file); else,
//  - (CopyOrFile, File) the reclaimable slots that stay meet the floor without any copy: in CopyOrFile the hottest experts are copied while the floor
//    allows and the others stay in the model file (a cold expert is read from the drive again when it is used); in File none is copied.
// A chunk that does not fit is passed over (a later, costlier one may), so a give-back is refused only when no chunk can go.
inline RetirePlan plan_ram_retire(const RetirePool& p, const std::vector<int>& order, int want, const RetireFloor& f, RetireMode mode) {
    RetirePlan plan;
    plan.take_front.assign(static_cast<size_t>(p.classes), 0);
    const int n_ch = static_cast<int>(p.chunk_lo.size()) - 1;
    if (want <= 0 || n_ch <= 0 || p.classes <= 0) return plan;
    // per chunk: its reclaimable slots per class and the experts that live in it
    std::vector<int> chunk_of_slot(static_cast<size_t>(std::max(0, p.chunk_lo.back())), -1);
    for (int c = 0; c < n_ch; ++c)
        for (int s = p.chunk_lo[static_cast<size_t>(c)]; s < p.chunk_lo[static_cast<size_t>(c) + 1]; ++s) chunk_of_slot[static_cast<size_t>(s)] = c;
    std::vector<std::vector<int>> ch_fifo(static_cast<size_t>(n_ch), std::vector<int>(static_cast<size_t>(p.classes), 0));
    std::vector<std::vector<int>> ch_live(static_cast<size_t>(n_ch));
    std::vector<int> now(static_cast<size_t>(p.classes), 0);
    for (int k = 0; k < p.classes; ++k) {
        now[static_cast<size_t>(k)] = static_cast<int>(p.fifo[static_cast<size_t>(k)].size());
        for (const int s : p.fifo[static_cast<size_t>(k)])
            if (s >= 0 && s < static_cast<int>(chunk_of_slot.size()) && chunk_of_slot[static_cast<size_t>(s)] >= 0) ++ch_fifo[static_cast<size_t>(chunk_of_slot[static_cast<size_t>(s)])][static_cast<size_t>(k)];
    }
    for (int i = 0; i < static_cast<int>(p.live.size()); ++i) {
        const int s = p.live[static_cast<size_t>(i)].slot;
        if (s >= 0 && s < static_cast<int>(chunk_of_slot.size()) && chunk_of_slot[static_cast<size_t>(s)] >= 0) ch_live[static_cast<size_t>(chunk_of_slot[static_cast<size_t>(s)])].push_back(i);
    }
    std::vector<int> pre_now(static_cast<size_t>(p.classes), 0);
    int total_now = 0;
    uint64_t bytes_now = 0;
    for (int k = 0; k < p.classes; ++k) {
        total_now += now[static_cast<size_t>(k)];
        pre_now[static_cast<size_t>(k)] = total_now;
        bytes_now += static_cast<uint64_t>(now[static_cast<size_t>(k)]) * p.class_bytes[static_cast<size_t>(k)];
    }

    // the greedy pass: feasibility of the chunks chosen so far plus the next one
    std::vector<int> chosen, gone(static_cast<size_t>(p.classes), 0), lv, take;
    std::vector<char> is_chosen(static_cast<size_t>(n_ch), 0);
    for (const int c : order) {
        if (static_cast<int>(chosen.size()) >= want) break;
        if (c < 0 || c >= n_ch || is_chosen[static_cast<size_t>(c)]) continue;
        std::vector<int> avail(static_cast<size_t>(p.classes));
        for (int k = 0; k < p.classes; ++k) avail[static_cast<size_t>(k)] = now[static_cast<size_t>(k)] - gone[static_cast<size_t>(k)] - ch_fifo[static_cast<size_t>(c)][static_cast<size_t>(k)];
        std::vector<int> trial;   // the experts of the chosen chunks and of this one, in gid order (live is in gid order)
        trial.reserve(lv.size() + ch_live[static_cast<size_t>(c)].size());
        std::merge(lv.begin(), lv.end(), ch_live[static_cast<size_t>(c)].begin(), ch_live[static_cast<size_t>(c)].end(), std::back_inserter(trial));
        bool ok = false;
        if (mode != RetireMode::File && retire_detail::relocate_all(p, avail, trial, take, nullptr)) {
            std::vector<int> stay(avail);
            for (int k = 0; k < p.classes; ++k) stay[static_cast<size_t>(k)] -= take[static_cast<size_t>(k)];
            ok = retire_detail::floors_ok(p, f, stay, pre_now, total_now, bytes_now);
        }
        if (!ok && mode != RetireMode::Copy) ok = retire_detail::floors_ok(p, f, avail, pre_now, total_now, bytes_now);
        if (!ok) continue;
        chosen.push_back(c);
        is_chosen[static_cast<size_t>(c)] = 1;
        for (int k = 0; k < p.classes; ++k) gone[static_cast<size_t>(k)] += ch_fifo[static_cast<size_t>(c)][static_cast<size_t>(k)];
        lv.swap(trial);
    }
    if (chosen.empty()) return plan;
    plan.chunks = chosen;

    // the experts of the chosen chunks: all copied when they fit above the floor, else the hottest copied while it holds and the rest left in the file
    std::vector<char> slot_gone(chunk_of_slot.size(), 0);
    for (const int c : chosen)
        for (int s = p.chunk_lo[static_cast<size_t>(c)]; s < p.chunk_lo[static_cast<size_t>(c) + 1]; ++s) slot_gone[static_cast<size_t>(s)] = 1;
    std::vector<std::vector<int>> rem(static_cast<size_t>(p.classes));   // the reclaimable slots that stay, in FIFO order
    std::vector<int> avail(static_cast<size_t>(p.classes), 0);
    for (int k = 0; k < p.classes; ++k) {
        for (const int s : p.fifo[static_cast<size_t>(k)])
            if (!(s >= 0 && s < static_cast<int>(slot_gone.size()) && slot_gone[static_cast<size_t>(s)])) rem[static_cast<size_t>(k)].push_back(s);
        avail[static_cast<size_t>(k)] = static_cast<int>(rem[static_cast<size_t>(k)].size());
    }
    std::vector<int> to_class;
    bool all = mode != RetireMode::File && retire_detail::relocate_all(p, avail, lv, take, &to_class);
    if (all) {
        std::vector<int> stay(avail);
        for (int k = 0; k < p.classes; ++k) stay[static_cast<size_t>(k)] -= take[static_cast<size_t>(k)];
        all = retire_detail::floors_ok(p, f, stay, pre_now, total_now, bytes_now);
    }
    std::vector<int> next(static_cast<size_t>(p.classes), 0);
    if (mode == RetireMode::File) {
        for (const int i : lv) {
            plan.moves.push_back(RetireMove{p.live[static_cast<size_t>(i)].gid, p.live[static_cast<size_t>(i)].slot, -1});
            ++plan.dropped;
        }
    } else if (all) {
        for (size_t j = 0; j < lv.size(); ++j) {
            const RetireLive& e = p.live[static_cast<size_t>(lv[j])];
            const int k = to_class[j];
            plan.moves.push_back(RetireMove{e.gid, e.slot, rem[static_cast<size_t>(k)][static_cast<size_t>(next[static_cast<size_t>(k)]++)]});
            ++plan.relocated;
        }
    } else {   // CopyOrFile (with Copy the greedy pass took only chunks whose experts all fit)
        std::vector<int> by_heat(lv);
        std::stable_sort(by_heat.begin(), by_heat.end(), [&](int a, int b) { return p.live[static_cast<size_t>(a)].score > p.live[static_cast<size_t>(b)].score; });
        std::vector<int> stay(avail);
        for (const int i : by_heat) {
            const RetireLive& e = p.live[static_cast<size_t>(i)];
            int to = -1;
            for (int k = std::min(e.cls, p.classes - 1); k >= 0 && to < 0; --k) {
                if (stay[static_cast<size_t>(k)] <= 0) continue;
                --stay[static_cast<size_t>(k)];
                if (retire_detail::floors_ok(p, f, stay, pre_now, total_now, bytes_now)) {
                    to = rem[static_cast<size_t>(k)][static_cast<size_t>(next[static_cast<size_t>(k)]++)];
                } else {
                    ++stay[static_cast<size_t>(k)];
                }
            }
            plan.moves.push_back(RetireMove{e.gid, e.slot, to});
            if (to >= 0) ++plan.relocated; else ++plan.dropped;
        }
        std::sort(plan.moves.begin(), plan.moves.end(), [](const RetireMove& a, const RetireMove& b) { return a.gid < b.gid; });
    }
    plan.take_front = next;
    return plan;
}

// The floor a workspace lease adds (the reclaimable slots per class prefix it takes): every expert of the tail slots it borrows needs one place, a
// clean one the stale copy it takes back (that copy's class), a dirty one a place of its own class or a larger one; `keys` holds that class per
// expert. `margin` more stay in every case (the lease's own check keeps 16).
inline std::vector<int> lease_floor_prefix(const std::vector<int>& keys, int classes, int margin) {
    std::vector<int> pre(static_cast<size_t>(std::max(1, classes)), 0);
    for (const int key : keys) ++pre[static_cast<size_t>(std::clamp(key, 0, static_cast<int>(pre.size()) - 1))];
    for (size_t k = 1; k < pre.size(); ++k) pre[k] += pre[k - 1];
    pre.back() += margin;
    return pre;
}

// The bytes a prefix floor stands for, at the cheapest slot class that meets it (the part of a class prefix not met by the larger classes is
// counted at that class' size), plus `extra` bytes on top.
inline uint64_t floor_bytes(const std::vector<int>& prefix, const std::vector<uint64_t>& class_bytes, uint64_t extra) {
    uint64_t b = extra;
    int below = 0;
    for (size_t k = 0; k < prefix.size() && k < class_bytes.size(); ++k) {
        const int part = std::max(0, prefix[k] - below);
        b += static_cast<uint64_t>(part) * class_bytes[k];
        below = std::max(below, prefix[k]);
    }
    return b;
}

}  // namespace bfuzed
