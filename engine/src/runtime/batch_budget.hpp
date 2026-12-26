#pragma once
// The rows of a drafted batch window: how the requests of one window share its rows. Pure host code, no CUDA.
//
//   batch_confident_shares   each slot verifies its leading drafts while the chance that all of them are kept stays above half the busy share of the
//                            slots, at least kBatchSpecMin and at most kBatchSpecMax of them; past the window's rows the least likely drafts beyond each
//                            slot's first kBatchSpecMin come off first, then a row at a time from the slot with the most.
// The rows of a round:
//   batch_round_rows         with every expert resident a round fills the whole window; otherwise drafts fill a round up to the rows
//                            the expert side plans on the device, past them a slot takes one row
//   batch_rows_class         a round's rows are trimmed down to a row count that has a graph (batch_graph_bucket), the longest windows giving up
//                            their last drafts first
// In the batch windows a segment holds at most WindowEngine::kBatchSegMaxRows = 8 rows (the anchor and DFlash2's 7 drafts) and a slot that drafts
// verifies at least one draft (2 rows); the window holds the rows of every slot up to the round's rows.
// Nothing here changes a token: only how many drafted rows a window verifies.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace bfuzed {
inline constexpr double kBatchConfident = 0.5;
inline constexpr int kBatchSpecMin = 1;   // drafts a drafting slot verifies at least (2 rows) ...
inline constexpr int kBatchSpecMax = 7;   // ... and at most (8 rows = WindowEngine::kBatchSegMaxRows: the anchor and DFlash2's 7 drafts)
inline constexpr int kBatchSegRows = kBatchSpecMax + 1;
inline constexpr int kBatchRoundMaxRows = 64;   // = kBatchMaxRows (kv/kv_batch.hpp): 8 slots x 8 rows
inline constexpr int kBatchGraphDense = 32;     // the 64-row window has a graph for every row count up to 32 ...
inline constexpr int kBatchGraphStep = 8;       // ... then every 8 rows
inline constexpr int kBatchGraphMidStep = 4;    // a window of up to 32 rows: one for every row count of a single request's window, then every 4 rows (they take most of its memory)
// The window of an engine whose experts start in RAM (engine.cpp engine_batch_rows): wider rounds are slower there, for every row past 8 brings misses over
// PCIe. Such an engine keeps the 8-row window's buffers, so its rounds have 8 rows (batch_round_rows never exceeds the window).
inline constexpr int kBatchSpillRows = 8;
// The window of an engine on whose card every expert has a place beside it and a conversation of kBatchRoomyTokens, but not beside the whole window and a full KV cache (a long context). The 8-row window would leave
// five to eight requests without drafts; a wider one than this takes the room that the states of eight requests need, and experts would leave VRAM for them.
inline constexpr int kBatchRoomyRows = 16;
inline constexpr int kBatchRoomyTokens = 32768;

// batch_window_rows(slots, window, cap): every slot's whole window side by side, at most `cap`; never fewer than one window.
inline int batch_window_rows(int slots, int window, int cap) { return std::max(window, std::min(cap, std::max(1, slots) * window)); }

// The rows of a round for a window of `window_rows` rows (the engine's widest) whose expert side plans `moe_rows` rows in one window
// (WindowEngine::moe_rows: every expert resident -> its widest window, else its device-planned rows): every expert resident -> up to moe_rows, else drafts
// fill the round up to the device-planned rows and past them a slot takes one row. An engine planned with every expert on the card (its window holds
// 8 rows a slot) whose experts leave the card for a while (the KV of several requests takes the tail of their slots) runs rounds of the device-planned
// rows (32) until every expert is back; an engine whose experts start in RAM has an 8-row window (kBatchSpillRows): 8-row rounds.
inline int batch_round_rows(int slots, int window_rows, bool all_resident, int moe_rows) {
    if (all_resident) return std::min(window_rows, moe_rows);
    return std::min(window_rows, std::max(slots, moe_rows));
}

// A chain drafter (MTP: every draft is a pass of its own) drafts what a slot's next window can verify. batch_drafts_ahead(T, most):
// after a window of T rows a slot drafts T (one more than it verified, at least 2), for windows of at most `most` rows; batch_full_window_rows(cap, slots):
// the rows each slot's whole window may take in a round of `cap` rows (an even split, one row more when that leaves every slot a draft). The drafts of
// a slot in the next round: batch_chain_drafts.
inline int batch_drafts_ahead(int T, int most) { return most <= 1 ? 0 : std::clamp(std::max(T, 2), 1, most - 1); }
inline int batch_full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}
inline int batch_chain_drafts(int last_rows, int round_rows, int slots) {
    return std::clamp(std::min(batch_drafts_ahead(last_rows, kBatchSegRows), batch_full_window_rows(round_rows, slots) - 1), 1, kBatchSpecMax);
}

// batch_block: the block a batch draft of `count` slots runs = the rows a slot's window
// takes in a full round (the anchor and its drafts: an even split, one more when the split leaves a remainder and gives every slot a draft), plus
// the anchor's own row, never more than the drafter's block nor fewer than 2. The full round is the round's
// rows (batch_round_rows): the whole window with every expert on the card (8 rows a slot: the full block), the device-planned 32 rows while some of
// them are off the card (up to 5 slots the full block, 8 slots 5 rows), 8 rows in an engine with an 8-row window (2 slots 5, 3 slots 4, 4 slots 3).
inline int batch_block(int count, int round_rows, int block = kBatchSegRows) {
    const int c = std::max(1, count);
    const int rows = round_rows / c;
    const int per = rows >= 2 && round_rows % c != 0 ? rows + 1 : rows;
    return std::max(2, std::min(block, 1 + per));
}

// The bucket a round of `rows` rows is trimmed down to in an engine whose widest window has `widest` rows.
inline int batch_rows_class(int rows, int widest) {
    if (rows <= (widest > kBatchGraphDense ? kBatchGraphDense : kBatchSegRows)) return rows;
    const int step = widest > kBatchGraphDense ? kBatchGraphStep : kBatchGraphMidStep;
    return rows / step * step;
}
// The row counts it has a graph for.
inline bool batch_graph_bucket(int rows, int widest) { return rows >= 1 && rows <= std::min(widest, kBatchRoundMaxRows) && batch_rows_class(rows, widest) == rows; }
// The trim of a round: the rows of each slot's window down to a bucket, a row at a time from the slot with the most (the later slot on a
// tie); a slot keeps its anchor row.
inline void batch_trim_to_class(std::vector<int>& rows, int widest) {
    int total = 0;
    for (const int r : rows) total += r;
    for (int over = total - batch_rows_class(total, widest); over > 0; --over) {
        size_t best = rows.size();
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i] > 1 && (best == rows.size() || rows[i] >= rows[best])) best = i;
        if (best == rows.size()) break;
        --rows[best];
    }
}

// joint[i][k]: the chance that slot i's drafts 0..k are all kept (falling in k; as many entries as it has drafts). `slots`: the batch slots there are
// (--parallel), `active_slots`: the busy ones (0: joint.size()). Returns the rows of each slot's window (1 + its drafts) within `cap` rows in all.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap, int active_slots = 0) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if (static_cast<int>(n) > cap) return std::vector<int>(n, 1);   // (the window then holds one row a slot)
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, static_cast<size_t>(active_slots)) : n;
    const double theta = std::max(0.05, kBatchConfident * static_cast<double>(busy) / static_cast<double>(std::max<size_t>(busy, static_cast<size_t>(slots))));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kBatchSpecMax && k < static_cast<int>(joint[i].size()) && (joint[i][static_cast<size_t>(k)] > theta || k < kBatchSpecMin)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kBatchSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kBatchSpecMin &&
                (worst == n || joint[i][static_cast<size_t>(rows[i]) - 2] <= joint[worst][static_cast<size_t>(rows[worst]) - 2]))
                worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {   // a row at a time from the slot with the most, the later slot on a tie
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

}  // namespace bfuzed
