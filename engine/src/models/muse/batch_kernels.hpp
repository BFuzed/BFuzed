#pragma once
// Several conversations in one window, the part on the card. A conversation is a slot: a record on the card that says where it stands. For every window the host names the slots that
// run and the rows each of them gets (Composition); the tokens, the positions, the caches and what was accepted the kernels find in the records. So a captured window serves any
// composition, and no token travels from the host to the card but those of prompts, whose rows may fill what the replies leave of a window.
#include "models/muse/attention.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/runtime.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::muse {
inline constexpr int kMaxSlots = dense::kMaxRows;

struct SlotRecord {                                           // on the card
    int32_t pos, anchor;                                      // the last chosen token, which no window has computed yet, and its position: the first row of the slot's next window
    uint8_t* base[2];                                         // its cache (KvTable::base)
    DraftDraw draw;                                           // how its drafts are chosen
    DraftOut draft;                                           // the tokens proposed after the anchor: its other rows,
    DraftTree tree;                                           // or the first ones of a tree of them
    rt::AcceptOut out;                                        // what the accept stage decided last
};

struct alignas(16) Composition {                              // of one window, in mapped memory; the host writes it, seq last
    uint8_t slot[kMaxSlots], rows[kMaxSlots];                 // of segment i; the segments lie one behind the other
    int32_t from[kMaxSlots];                                  // kFromPath, kFromTree: the slot's anchor and drafts; kFromHost: its anchor, and drafts that the host has; else rows of its
    int32_t token[dense::kMaxRows];                           // prompt from this position on. The tokens the host has, by the row of the window
    int32_t n, pad[2];
    uint32_t seq;                                             // the window's number, from 1 on
};
static_assert(sizeof(Composition) == 656);
inline constexpr int32_t kFromPath = -1, kFromTree = -2, kFromHost = -3;
inline constexpr int kCompositions = 32;                      // window k reads ring[(k - 1) % kCompositions]; more than are ever on their way

struct Segments {                                             // of the window that runs, on the card
    int32_t n;
    int32_t slot[kMaxSlots];                                  // -1: rows of a prompt, nothing is accepted
    int32_t of[dense::kMaxRows];                              // of each row: the slot whose drafter's context it joins. -1: nobody uses it, or it lies behind the longest way of a tree
    int32_t place[dense::kMaxRows];                           // of each row: its number among the rows of its segment,
    int32_t token[dense::kMaxRows];                           // and its token
};

// The first kernel of a window of `rows` rows: waits for the window's composition, which the host may still be deciding, and writes the rows. Rows that no segment uses compute token 0
// on a scrap cache. A host that does not come within kHostLimit leaves the window empty, and its number in *late. run_rows: KvRows::run_rows.
inline constexpr double kHostLimit = 0.7;                     // seconds. Over several cards the later ones wait for this window's rows meanwhile, one second at most (dense/link.hpp)
struct BatchStage {
    const Composition* ring = nullptr;
    uint32_t* turn = nullptr;                                 // on the card: windows so far
    const SlotRecord* slots = nullptr;
    uint8_t* scrap = nullptr;                                 // KvCache::kRingRow bytes on the card
    Segments* segments = nullptr;
    KvTable* table = nullptr;
    int32_t *tokens = nullptr, *pos = nullptr;
    uint32_t* late = nullptr;                                 // mapped
    RowWay* way = nullptr;                                    // null: no segment is a tree. Else a record a row; one that is of no tree finds every key in its own cell
};
void launch_batch_stage(const BatchStage& a, int rows, int run_rows, cudaStream_t s);

// After the accept stage of all segments: their positions and anchors move on.
void launch_batch_advance(const Segments* g, SlotRecord* slots, cudaStream_t s);

// The slot's next window starts with this token at this position: the last one of its prompt. Its drafts are drawn as the reply is (temperature 0: the likeliest ones).
void launch_slot_start(int32_t pos, int32_t token, float temperature, float top_p, SlotRecord* slot, cudaStream_t s);

}  // namespace bfuzed::muse
