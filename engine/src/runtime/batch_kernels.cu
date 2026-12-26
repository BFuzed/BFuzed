// Gather and advance of a batch cycle (runtime/batch_kernels.hpp).
#include "runtime/batch_kernels.hpp"

#include <cuda_bf16.h>
#include <cstring>

namespace bfuzed {
namespace {
constexpr int kBVocab = 248320;
constexpr int kBHidden = 2048;
constexpr int kBStreams = 4;

__device__ __forceinline__ int32_t b_ld(const int32_t* p) { return *reinterpret_cast<const volatile int32_t*>(p); }
__device__ __forceinline__ void b_st(int32_t* p, int32_t v) { *reinterpret_cast<volatile int32_t*>(p) = v; }
__device__ __forceinline__ unsigned long long b_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Segment of a window row: segments are consecutive in the record's order.
__device__ __forceinline__ int seg_of_row(const BatchCycleRec* rec, int row, int* j) {
    int r0 = 0;
    for (int s = 0; s < rec->n_seg; ++s) {
        if (row < r0 + rec->n[s]) {
            *j = row - r0;
            return s;
        }
        r0 += rec->n[s];
    }
    *j = 0;
    return 0;
}

// The input token of row j of segment `sg` (slot `slot`): its anchor, then its drafter's drafts (the solo gather's rows: anchor, draft[0..T-2]) or
// the drafts the host wrote into the record for it (prompt lookup).
__device__ __forceinline__ int32_t row_token(const BatchCycleRec* __restrict__ rec, int sg, const BatchSlotRef* __restrict__ slot_ref, int slot, int j) {
    const int32_t* d = slot_ref[slot].draft;
    if (j > 0 && ((rec->host_mask >> sg) & 1)) return rec->host_draft[sg][j - 1];
    return (j == 0 || d == nullptr) ? b_ld(slot_ref[slot].next_anchor) : b_ld(d + (j - 1));
}

// Same arithmetic as wen_gather_kernel (bf16 -> fp32 into every hyper-connection stream); the token of row r is row j of its slot's window.
__global__ void __launch_bounds__(256) batch_gather_kernel(const uint16_t* __restrict__ table, const BatchCycleRec* __restrict__ rec,
                                                           const BatchSlotRef* __restrict__ slot_ref, BatchSlotCtl* __restrict__ slot_ctl,
                                                           float* __restrict__ R, WenCtl* __restrict__ ctl, int32_t* __restrict__ tokt,
                                                           QsaBatchTab* __restrict__ tab, BatchWindowRec* __restrict__ out, int32_t* __restrict__ status,
                                                           int n_rows) {
    const int row = blockIdx.y;
    int j = 0;
    const int sg = seg_of_row(rec, row, &j);
    const int slot = rec->slot[sg];
    int tok = row_token(rec, sg, slot_ref, slot, j);
    if (tok < 0 || tok >= kBVocab) {
        if (blockIdx.x == 0 && threadIdx.x == 0) b_st(status, 2);
        tok = 0;
    }
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = __uint_as_float(static_cast<uint32_t>(table[static_cast<size_t>(tok) * kBHidden + i]) << 16);
    float* r = R + static_cast<size_t>(row) * kBStreams * kBHidden;
#pragma unroll
    for (int c = 0; c < kBStreams; ++c) r[c * kBHidden + i] = v;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        tokt[row] = tok;
        if (row < 8) ctl->tok[row] = tok;
    }
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 2) {   // planner inputs: every row is a committed row of its own sequence
        for (int t = 0; t < 8; ++t) ctl->rowp[t] = 1.0f;
        ctl->dead_from = n_rows;
        for (int t = 0; t < 8; ++t) ctl->cum_marg_misses[t] = 0;
    }
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 3) {   // the table of this cycle
        tab->n_rows = n_rows;
        tab->n_seg = rec->n_seg;
        int r0 = 0;
        for (int s = 0; s < rec->n_seg; ++s) {
            const int sl = rec->slot[s];
            const int32_t p0 = slot_ctl[sl].kv_len;
            tab->seg_slot[s] = sl;
            tab->seg_row0[s] = r0;
            tab->seg_n[s] = rec->n[s];
            tab->seg_pos0[s] = p0;
            slot_ctl[sl].pos0 = p0;            // the slot's drafter appends its kept rows' taps at these positions
            if (sl == 0) ctl->pos0 = p0;       // the primary slot's drafter is the solo path's: it reads the solo control block
            for (int t = 0; t < rec->n[s]; ++t) tab->row_seg[r0 + t] = s;
            r0 += rec->n[s];
        }
    }
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 1) {   // the record of the PLE feeder
        const int32_t cycle = ctl->cycle + 1;
        ctl->cycle = cycle;
        out->R = n_rows;
        for (int t = 0; t < n_rows; ++t) {
            int jj = 0;
            const int s2 = seg_of_row(rec, t, &jj);
            const int sl = rec->slot[s2];
            const int32_t x = row_token(rec, s2, slot_ref, sl, jj);
            out->tok[t] = (x < 0 || x >= kBVocab) ? 0 : x;
            // the two tokens before the row: the slot's committed history, then the earlier rows of the segment
            int32_t p0 = slot_ctl[sl].prev0, p1 = slot_ctl[sl].prev1;
            for (int q = 0; q < jj; ++q) {
                p0 = p1;
                p1 = out->tok[t - jj + q];
            }
            out->prev0[t] = p0;
            out->prev1[t] = p1;
        }
        ctl->t_pub = b_timer();
        __threadfence_system();
        b_st(&out->cycle, cycle);
    }
}

// Per segment: kv_len = pos0 + n_keep and the two-token history of the kept rows (wen_advance_kernel, per slot).
__global__ void batch_advance_kernel(const QsaBatchTab* __restrict__ tab, const BatchSlotRef* __restrict__ slot_ref, BatchSlotCtl* __restrict__ slot_ctl,
                                     WenCtl* __restrict__ ctl, const int32_t* __restrict__ tokt, int32_t* __restrict__ seg_keep) {
    const int s = threadIdx.x;
    if (seg_keep != nullptr && s < kBatchMaxSeg) seg_keep[s] = s < tab->n_seg ? *slot_ref[tab->seg_slot[s]].n_keep : 0;
    if (s >= tab->n_seg) return;
    const int slot = tab->seg_slot[s];
    const int n = *slot_ref[slot].n_keep;
    int32_t p0 = slot_ctl[slot].prev0, p1 = slot_ctl[slot].prev1;
    const int row0 = tab->seg_row0[s];
    for (int t = 0; t < n; ++t) {
        p0 = p1;
        p1 = tokt[row0 + t];
    }
    slot_ctl[slot].prev0 = p0;
    slot_ctl[slot].prev1 = p1;
    slot_ctl[slot].kv_len = tab->seg_pos0[s] + n;
    if (slot == 0) ctl->kv_len = tab->seg_pos0[s] + n;   // the solo path's drafter reads the primary slot's committed length here
}

__device__ __forceinline__ uint16_t aux_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

// capture_dflash_aux_kernel (draft/dflash_tap.cu, tap mode 1) with the destination of row t taken from the row's slot.
__global__ void batch_capture_aux_kernel(const float* __restrict__ mixed, uint16_t* const* __restrict__ aux_of_slot, const QsaBatchTab* __restrict__ tab,
                                         int n_rows, int layer_slot) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * 2048) return;
    const int t = idx / 2048;
    const int d = idx % 2048;
    const int sg = tab->row_seg[t];
    uint16_t* aux = aux_of_slot[tab->seg_slot[sg]];
    if (aux == nullptr) return;
    const int j = t - tab->seg_row0[sg];
    aux[static_cast<size_t>(j) * 10240 + layer_slot * 2048 + d] = aux_bf16(mixed[idx]);
}

}  // namespace

void launch_batch_gather(const uint16_t* embed_mapped, const BatchCycleRec* rec, const BatchSlotRef* slot_ref, BatchSlotCtl* slot_ctl, int n_rows,
                         float* R, WenCtl* ctl, int32_t* tok, QsaBatchTab* d_tab, BatchWindowRec* rec_mapped, int32_t* status_mapped, cudaStream_t s) {
    batch_gather_kernel<<<dim3(kBHidden / 256, n_rows), 256, 0, s>>>(embed_mapped, rec, slot_ref, slot_ctl, R, ctl, tok, d_tab, rec_mapped, status_mapped,
                                                                    n_rows);
}

void launch_batch_advance(const QsaBatchTab* d_tab, const BatchSlotRef* slot_ref, BatchSlotCtl* slot_ctl, WenCtl* ctl, const int32_t* tok, int n_seg,
                          cudaStream_t s, int32_t* seg_keep) {
    (void)n_seg;
    batch_advance_kernel<<<1, kBatchMaxSeg, 0, s>>>(d_tab, slot_ref, slot_ctl, ctl, tok, seg_keep);
}

void launch_batch_capture_aux(const float* mixed, uint16_t* const* aux_of_slot, const QsaBatchTab* d_tab, int n_rows, int layer_slot, cudaStream_t s) {
    batch_capture_aux_kernel<<<(n_rows * 2048 + 255) / 256, 256, 0, s>>>(mixed, aux_of_slot, d_tab, n_rows, layer_slot);
}

}  // namespace bfuzed
