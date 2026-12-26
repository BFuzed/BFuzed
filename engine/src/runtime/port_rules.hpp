#pragma once
// Rules of the engine port that decide WHEN a request's state is read (pure host code, no CUDA).
//
// 1. The first token. The engine has ONE logits row. A prefill ends with the final norm + LM head of its last row, written into that row, and the first
//    token of the request is sampled from it; every prefill piece of any request (a long prompt is prefilled in slices between the decode bursts of the
//    others) and every decode window writes the same row. So a request whose prefill is complete and whose first token is not sampled yet owns the row
//    until it is started, and nothing may write the row before that:
//      * when a prefill completes and any other request is live (decoding, or still being prefilled), the request is started at once;
//      * before a prefill piece of another request runs, every request that waits for its start is started first;
//      * only a request that is alone in the port keeps waiting (the solo path samples its first token from the row right away).
//
// 2. A resumable point. A sequence's point is the tokens [0, snap_pos) with the snapshot taken at snap_pos during a prefill of exactly those tokens, plus
//    the KV pages below snap_pos. While a prefill of the sequence is in progress (or was abandoned half way) snap_pos and the cached tokens come from two
//    different prompts: that state is no point and is never handed to a cache.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bfuzed {
// What the rules need to know about one request of the port.
struct SeqView {
    bool ended = false;        // finished or cancelled (it is only waiting to be removed)
    bool prefilling = false;   // its prompt is being prefilled in slices
    bool batch = false;        // a batch member: its first token is sampled
};

// A request that finished its prefill and has not been started: its first token still has to be sampled from the logits row.
inline bool awaits_start(const SeqView& v) { return !v.ended && !v.prefilling && !v.batch; }

// The prefill of request `self` just completed: it must be started now when any other request is live.
inline bool start_at_prefill_end(const std::vector<SeqView>& port, size_t self) {
    for (size_t i = 0; i < port.size(); ++i)
        if (i != self && !port[i].ended) return true;
    return false;
}

// A prefill piece of request `self` is about to run (self = port.size() when the request is not in the port yet): the requests whose first token must be
// sampled before it writes the logits row, in the port's order.
inline std::vector<size_t> awaiting_before_prefill(const std::vector<SeqView>& port, size_t self) {
    std::vector<size_t> out;
    for (size_t i = 0; i < port.size(); ++i)
        if (i != self && awaits_start(port[i])) out.push_back(i);
    return out;
}

// A sequence's latest resumable point may be captured only when a prefill produced it completely.
//   snap_pos / cached_tokens : the sequence's snapshot position and the number of tokens it holds
//   filling                  : a prefill of the sequence started and did not complete
//   min_tokens               : the cache's smallest point
inline bool point_is_capturable(int snap_pos, size_t cached_tokens, bool filling, int min_tokens) {
    return !filling && snap_pos > 0 && snap_pos >= min_tokens && cached_tokens >= static_cast<size_t>(snap_pos);
}

// 3. A lone survivor. The solo graphs (and the drafter that runs beside them) read the primary slot's addresses, so a request left alone on another slot
//    runs the batch graph of one row, without drafts. It moves to the primary slot (its state is copied there, its KV pages are handed over, every token
//    stays the one it would have produced alone) when:
//      * it is the only live request, it is a batch member on a secondary slot and its prompt is prefilled;
//      * nothing waits to start (an arrival would batch with it again at once);
//      * the run drafts with a drafter that gains from the solo path (the move buys the drafts; without them the batch graph of one row is as fast);
//      * it moved fewer than kMaxPromotions times: a request that keeps meeting new ones (one ends, the next arrives) cannot pay the move more often
//        than the drafts can repay it;
//      * the last attempt did not fail since the requests last changed (a move the memory cannot make now is not tried at every step).
inline constexpr int kMaxPromotions = 2;
struct LoneView {
    int live = 0;              // live requests in the port (not ended)
    int slot = 0;              // the slot of the one live request
    bool batch = false;        // it is a batch member (its first token is sampled)
    bool prefilling = false;
    int promotions = 0;        // moves to the primary slot it made so far
    bool blocked = false;      // its last move failed and no request came or went since
};
inline bool promote_lone(const LoneView& v, bool arrival_waiting, bool drafts_gain) {
    return v.live == 1 && v.slot != 0 && v.batch && !v.prefilling && !arrival_waiting && drafts_gain && v.promotions < kMaxPromotions && !v.blocked;
}

}  // namespace bfuzed
