#pragma once
// Internal launchers of dflash2_gpu.cu (used only by dflash2_gpu.cpp).
#include "dflash2_gpu.hpp"

namespace bfuzed {
namespace dfg {
constexpr int kAttnChunks = 33;   // ceil((2047 context + 8 block positions) / 64)

struct KNormPtrs {
    const uint16_t* w[5];
};

void launch_init_block(const uint16_t* embed, const int32_t* d_anchor, const int32_t* d_ctx_len, const uint16_t* mask_row,
                       uint16_t* out, float2* rope, const double* inv_freq, cudaStream_t s);
void launch_rmsnorm_bf16(const uint16_t* in, const uint16_t* w, uint16_t* out, int T, int dim, float eps, cudaStream_t s);
void launch_rmsnorm_f32_round(const float* in, const uint16_t* w, float* out, int T, int dim, float eps, cudaStream_t s);
void launch_bf16_to_f32(const uint16_t* in, float* out, int n, cudaStream_t s);   // n multiple of 8
void launch_conv_prepare(const uint16_t* proj_c, const uint16_t* h_in, const uint16_t* base0, uint16_t* out_h, uint16_t* d1_out,
                         cudaStream_t s);
void launch_conv_finish_add_norm(const uint16_t* sub_out, const uint16_t* d1, const uint16_t* base1, uint16_t* residual,
                                 const uint16_t* norm_w, uint16_t* norm_out, float eps, cudaStream_t s);
void launch_blk_qk_norm_rope(uint16_t* q, uint16_t* k, const uint16_t* q_norm_w, const uint16_t* k_norm_w,
                             const float2* rope, float eps, cudaStream_t s);
void set_attention_limits();   // raises the dynamic shared memory limit of the attention kernel (once, outside capture)
void launch_blk_attend(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ring_k, const uint16_t* ring_v,
                       uint16_t* out, const int32_t* d_ctx_len, int window, float4* part_acc, float2* part_ml,   // [128][kAttnChunks][32], [128][kAttnChunks]
                       cudaStream_t s);
void launch_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int n, cudaStream_t s);
void launch_topk16(const float* logits, int rows, int vocab, int32_t* tmp_ids, float* tmp_vals, int32_t* out_ids,
                   float* out_vals, cudaStream_t s);
void launch_cb_gather(const uint16_t* succ_cb, const uint16_t* pred_cb, const int32_t* cand_local, const int32_t* head_ids,
                      const int32_t* d_anchor, int32_t* cand_global, uint16_t* out_succ, uint16_t* out_pred, cudaStream_t s);
void launch_lattice(const float* unary, const float* proj_h, const uint16_t* succ, const uint16_t* pred, int32_t* best_c,
                    float* conf, cudaStream_t s);   // best_c, conf: [7 slots][16 predecessors]
void launch_walk(const int32_t* best_c, const float* conf, const int32_t* cand_global, const int32_t* d_anchor,
                 DFlash2DraftOut* d_out, DFlash2DraftOut* mapped, cudaStream_t s);
void launch_ctx_store(const float* kv_in, const KNormPtrs& k_norm, uint16_t* ring_k, uint16_t* ring_v, const int32_t* d_pos0,
                      int pos_off, const int32_t* d_n_keep, int T, int window, float theta, float eps, cudaStream_t s);

// ---- The batched pass (DFlash2Gpu::enqueue_draft_batch): the blocks of m sequences, B rows each, packed (rows Bi .. Bi + B - 1 = block i); block i's
// anchor, committed length, context and record are those of table entry slots[list[i]]. Each kernel runs its solo kernel's body per block.
// The pass list holds the slots, then B (2..8: a round whose slots verify fewer drafts drafts fewer) and the rows B * m: the
// launches are sized for 8-row blocks (T = 8 * m) and read B from the list, so one graph serves every B; the GEMVs' row groups past B * m return at
// once. The row-wise kernels (rmsnorm, conv, q/k norm) are the solo kernels on more rows (a row's predecessor is in its own block). A block of B rows
// gives the first B - 1 drafts of its 8-row block bitwise (a row depends only on the rows before it).
void launch_init_block_batch(const uint16_t* embed, const DFlash2SlotRefs* slots, const int32_t* list, int m, const uint16_t* mask_row,
                             uint16_t* out, float2* rope, const double* inv_freq, cudaStream_t s);
void launch_conv_prepare_rows(const uint16_t* proj_c, const uint16_t* h_in, const uint16_t* base0, uint16_t* out_h, uint16_t* d1_out, int T,
                              cudaStream_t s, const int32_t* d_block = nullptr);   // d_block: the rows of a block (null: 8)
void launch_conv_finish_add_norm_rows(const uint16_t* sub_out, const uint16_t* d1, const uint16_t* base1, uint16_t* residual,
                                      const uint16_t* norm_w, uint16_t* norm_out, float eps, int T, cudaStream_t s,
                                      const int32_t* d_block = nullptr);
void launch_blk_qk_norm_rope_rows(uint16_t* q, uint16_t* k, const uint16_t* q_norm_w, const uint16_t* k_norm_w, const float2* rope, float eps,
                                  int T, cudaStream_t s);
void launch_blk_attend_batch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const DFlash2SlotRefs* slots, const int32_t* list, int m,
                             int layer, uint16_t* out, int window, float4* part_acc, float2* part_ml, cudaStream_t s);   // partials per block
void launch_topk16_blocks(const float* logits, int m, int vocab, int32_t* tmp_ids, float* tmp_vals, int32_t* out_ids, float* out_vals,
                          const int32_t* list, cudaStream_t s);   // logits [Bm][vocab]: rows 1..B-1 of each block
void launch_cb_gather_batch(const uint16_t* succ_cb, const uint16_t* pred_cb, const int32_t* cand_local, const int32_t* head_ids,
                            const DFlash2SlotRefs* slots, const int32_t* list, int m, int32_t* cand_global, uint16_t* out_succ,
                            uint16_t* out_pred, cudaStream_t s);
void launch_lattice_batch(const float* unary, const float* proj_h_rows, const uint16_t* succ, const uint16_t* pred, int32_t* best_c,
                          float* conf, const int32_t* list, int m, cudaStream_t s);   // proj_h_rows [Bm][256]: rows 1..B-1 of each block
void launch_walk_batch(const int32_t* best_c, const float* conf, const int32_t* cand_global, const DFlash2SlotRefs* slots, const int32_t* list,
                       int m, cudaStream_t s);
// A context's append through its table entry (the ring is read there; a null ring writes nothing).
void launch_ctx_store_refs(const float* kv_in, const KNormPtrs& k_norm, const DFlash2SlotRefs* refs, const int32_t* d_pos0, int pos_off,
                           const int32_t* d_n_keep, int T, int window, float theta, float eps, cudaStream_t s);
void launch_set_slot_refs(DFlash2SlotRefs* dst, const DFlash2SlotRefs& value, cudaStream_t s);   // stream-ordered table write
struct PassList {   // DFlash2Gpu::kPassListWords words on the device
    int32_t slot[DFlash2Gpu::kPassSlots];
    int32_t block;     // B: the rows of each block of the pass (2..8)
    int32_t rows;      // B * m: the pass's rows
};
static_assert(sizeof(PassList) == sizeof(int32_t) * DFlash2Gpu::kPassListWords, "the pass list's device layout");
void launch_set_pass_list(int32_t* dst, const PassList& list, int m, cudaStream_t s);
// the fused FP8 GEMVs on T = 8, 16, 24 or 32 rows (one accumulator a row: a row's result does not depend on T); d_rows (optional, device): the rows in
// use - a row group of 8 past them returns at once
void launch_fp8_qkv_fused_rows(const uint8_t* W_qkv, const float* sc_qkv, const uint16_t* X_bf16, uint16_t* Q_out, uint16_t* K_out,
                               uint16_t* V_out, int K, int T, cudaStream_t s, const int32_t* d_rows = nullptr);
void launch_fp8_gate_up_silu_rows(const uint8_t* W_gate, const float* sc_gate, const uint8_t* W_up, const float* sc_up,
                                  const uint16_t* X_bf16, uint16_t* mid_out, int N, int K, int T, cudaStream_t s, const int32_t* d_rows = nullptr);

// W8A16 FP8 E4M3 DFlash2 kernels (sm_86/89/120 safe, zero cuBLAS, zero activation quantization).
void launch_quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16, int rows, int cols, uint8_t* dst_fp8,
                                         float* dst_scale, cudaStream_t s);
void launch_fp8_gemv_bf16_out(const uint8_t* W_fp8, const float* W_scale, const uint16_t* X_bf16, uint16_t* Y_bf16,
                              int T, int N, int K, cudaStream_t s, const int32_t* d_rows = nullptr);   // d_rows: as the fused GEMVs (T >= 16)
void launch_fp8_gemv_f32_out(const uint8_t* W_fp8, const float* W_scale, const uint16_t* X_bf16, float* Y_f32,
                             int T, int N, int K, cudaStream_t s, const int32_t* d_rows = nullptr);
void launch_fp8_gemv_f32_in_out(const uint8_t* W_fp8, const float* W_scale, const float* X_f32, float* Y_f32,
                                int T, int N, int K, cudaStream_t s);
void launch_fp8_qkv_fused(const uint8_t* W_qkv, const float* sc_qkv, const uint16_t* X_bf16,
                          uint16_t* Q_out, uint16_t* K_out, uint16_t* V_out, int K, cudaStream_t s);
void launch_fp8_gate_up_silu(const uint8_t* W_gate, const float* sc_gate, const uint8_t* W_up, const float* sc_up,
                             const uint16_t* X_bf16, uint16_t* mid_out, int N, int K, cudaStream_t s);

}  // namespace dfg
}  // namespace bfuzed
