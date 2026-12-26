#pragma once
// The kernels of a batch cycle that are not window ops: the gather (token embeddings of the window rows, the per-cycle table, the record the PLE
// feeder reads) and the advance (per-slot committed length and previous tokens). They are the batch twins of wen_gather_kernel /
// wen_advance_kernel (runtime/window_engine_kernels.cu); the arithmetic of the embedding broadcast is the same.
//
// Per cycle the host writes a BatchCycleRec into a mapped ring BEFORE enqueueing the cycle; the gather (a plain launch, not part of the graph)
// turns it into the device table (kv/kv_batch.hpp QsaBatchTab) that every kernel of the cycle's graph reads. The composition can therefore
// change on every cycle without a drain.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/kv_batch.hpp"
#include "runtime/window_engine_kernels.hpp"

namespace bfuzed {
// kBatchMaxRows (kv/kv_batch.hpp): the rows of one batch window, every slot's segment side by side (8 slots x 8 rows); a segment holds at most
// kWinMaxT = 8 rows (its anchor and up to 7 drafts).

// What a cycle holds: S segments, segment s = n[s] consecutive rows of slot slot[s] (phase 1: one row each). Host-written, mapped.
// host_mask bit s: segment s verifies drafts the host wrote (prompt lookup, runtime/prompt_lookup.hpp) - its row j > 0 is host_draft[s][j - 1] -
// instead of its slot's drafter's.
struct BatchCycleRec {
    int32_t n_seg = 0;
    int32_t slot[kBatchMaxSeg] = {};
    int32_t n[kBatchMaxSeg] = {};
    int32_t host_mask = 0;
    int32_t host_draft[kBatchMaxSeg][7] = {};
};

// Committed state per slot that the cycle chain advances (device array [kBatchMaxSeg]).
struct BatchSlotCtl {
    int32_t kv_len;      // committed length = position of the slot's next window row 0
    int32_t prev0, prev1;// the two committed tokens before it (-1 = none): the PLE n-gram context
    int32_t pos0;        // start position of the slot's latest window (written by the gather): what its drafter's commit appends at
};

// Device pointers of a slot the gather / advance read (device array [kBatchMaxSeg]; static after the slot is created).
struct BatchSlotRef {
    const int32_t* next_anchor = nullptr;   // &AcceptOut::next_anchor of the slot (device)
    const int32_t* n_keep = nullptr;        // &AcceptOut::n_keep of the slot (device)
    const int32_t* draft = nullptr;         // the slot's drafter's draft tokens [7] (device; null: no drafter): row j > 0 of a segment is draft[j - 1]
};

// Mapped record of the window just gathered; the PLE feeder polls `cycle` and issues the rows of every row independently (each row has its own
// two previous tokens).
struct BatchWindowRec {
    int32_t R;
    int32_t tok[kBatchMaxRows];
    int32_t prev0[kBatchMaxRows], prev1[kBatchMaxRows];
    int32_t cycle;                // written last
};

// Window rows: embeddings R[r][4][2048] of the row's token (row j of a segment: the slot's anchor for j == 0, its drafter's draft token j - 1 after
// it, or the record's host draft j - 1 when the segment's host_mask bit is set), the window's token table tok[r] (device [kBatchMaxRows]: the drafts a segment's accept compares are tok[row0 + 1 ..]; rows < 8 also go to
// WenCtl::tok), WenCtl::cycle / rowp / dead_from, d_tab (the table), the mapped record, BatchSlotCtl::pos0 of every slot in the window (slot 0: also
// WenCtl::pos0, the solo drafter's binding). status: 2 = token out of range.
void launch_batch_gather(const uint16_t* embed_mapped, const BatchCycleRec* rec, const BatchSlotRef* slot_ref, BatchSlotCtl* slot_ctl, int n_rows,
                         float* R, WenCtl* ctl, int32_t* tok, QsaBatchTab* d_tab, BatchWindowRec* rec_mapped, int32_t* status_mapped, cudaStream_t s);
// After the accept kernels of the cycle: per segment kv_len += n_keep and the two-token history of the kept rows (read from the window's token table
// `tok`; slot 0: also WenCtl::kv_len, the committed length the solo path's drafter reads). seg_keep (optional, device [8]): the rows each segment keeps,
// for the segmented commits.
void launch_batch_advance(const QsaBatchTab* d_tab, const BatchSlotRef* slot_ref, BatchSlotCtl* slot_ctl, WenCtl* ctl, const int32_t* tok, int n_seg,
                          cudaStream_t s, int32_t* seg_keep = nullptr);
// DFlash2 aux taps of a batch window (draft/dflash_tap.hpp, tap mode 1): row r of `mixed` -> aux_of_slot[slot(r)][j(r)][layer_slot * 2048 + d] (BF16, row
// stride 5 * 2048), j = the row's index inside its segment. A slot without an aux region (null) is skipped.
void launch_batch_capture_aux(const float* mixed, uint16_t* const* aux_of_slot, const QsaBatchTab* d_tab, int n_rows, int layer_slot, cudaStream_t s);

}  // namespace bfuzed
