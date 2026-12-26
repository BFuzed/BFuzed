#pragma once

#include "prefill_moe.hpp"
#include "prefill_gemm.hpp"
#include "prefill_gdn.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <utility>
#include <string>
#include <vector>

namespace bfuzed {
constexpr int kPfProjStride = 12352;   // merged GDN projection: qkv 8192 | z 4096 | a 32 | b 32

// BF16 x BF16 -> FP32 GEMM through cublasLt with a *fixed accumulation order*: only algorithms with
// split-K == 1 and no reduction scheme are used (any such tile config gives bit-identical
// results for every M), so a row's result never depends on the chunk size / expert row count.
// Y[M,N] (row-major) = X[M,K] (row-major) * W[N,K]^T.
class PfLtGemm {
public:
    ~PfLtGemm() { destroy(); }
    bool init(std::string& err);
    void destroy();
    bool gemm(const uint16_t* W, const uint16_t* X, float* Y, int M, int N, int K, cudaStream_t stream);
    void warmup_shape(const uint16_t* W, const uint16_t* X, int N, int K, const int* buckets, int n_buckets, cudaStream_t stream);

private:
    struct Shape {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t A = nullptr;
        bool have_canon = false;
        bool dflt = false;   // no split-K=1 algorithm available: canonical fallback = cublasLt's default heuristic choice
        cublasLtMatmulAlgo_t canon{};
        std::map<int, cublasLtMatmulAlgo_t> algo_by_bucket;
        std::map<int, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // per-M B / C layouts
    };
    Shape* shape(int N, int K);
    bool layouts(Shape& s, int M, int N, int K, cublasLtMatrixLayout_t*& B, cublasLtMatrixLayout_t*& C);
    void candidates(Shape& s, int N, int K, int bucket, std::vector<cublasLtMatmulAlgo_t>& out);
    bool run(Shape& s, const cublasLtMatmulAlgo_t* algo, const uint16_t* W, const uint16_t* X, float* Y, int M, int N,
             int K, cudaStream_t stream);
    bool select_algo(Shape& s, int M, int N, int K, int bucket, const uint16_t* W, const uint16_t* X, cudaStream_t stream,
                     cublasLtMatmulAlgo_t& out);

    cublasLtHandle_t lt_ = nullptr;
    void* ws_ = nullptr;
    size_t ws_bytes_ = 32u << 20;
    float* d_test_a_ = nullptr;   // [kTestFloats] verification scratch
    float* d_test_b_ = nullptr;
    static constexpr size_t kTestFloats = 64u * 8192u;
    std::map<uint64_t, Shape> shapes_;
};
constexpr int kPfmRing = 3;

// Where one expert's compressed bytes live for prefill (read-only view; see BFuzedEngine::pf_expert_src).
struct PfExpertSrc {
    const uint8_t* vram_base = nullptr;   // VRAM cache slot base (gu at +gu_off, dn at +dn_off), or null
    const uint8_t* host = nullptr;        // pinned host copy (DMA source) when not in VRAM
    size_t host_bytes = 0;
    uint32_t gu_off = 0, dn_off = 0;
    bool peer = false;                    // the bytes are in the second card's arena (host is a device pointer of that card)
    bool file = false;                    // SSD tier: the bytes are only in the model file; pf_take_file reads them (into a bounce slot) right before the copy
    int bounce = -1;                      // SSD tier: the pinned bounce slot `host` points into (release it after the copy), else -1
};

// Typed view of the prefill workspace: one leased device region, rows = chunk tokens (see pfv2_workspace_acquire).
struct PfWs {
    float* R = nullptr;               // [C][8192] residual streams (also published as d_pf_R_: MTP reads it after the chunk)
    uint16_t* mixed_bf16 = nullptr;   // [C][2048]
    float* mixed_f32 = nullptr;       // [C][2048] only for the DFlash2 tap mode 1
    uint16_t* xn_bf16 = nullptr;      // [C][8192]
    float* lo = nullptr;              // [C][260] HC down + inject projection
    uint16_t* lo_bf16 = nullptr;      // [C][256]
    float* inv_rms = nullptr;         // [C][4]
    float* inject = nullptr;          // [C][4]
    float* proj = nullptr;            // [C][12352] merged block projections (GDN qkv|z|a|b, QSA q)
    float* act = nullptr;             // [C][8192] GDN qkv_act / QSA rotated q
    float* gdn_o = nullptr;           // [C][4096]
    uint16_t* attn_bf16 = nullptr;    // [C][4096] block output before out_proj (also the embedding upload)
    float* block_out = nullptr;       // [C][2048]
    float* gate = nullptr;            // [C][32]
    float* beta = nullptr;            // [C][32]
    float* router = nullptr;          // [C][256]
    int32_t* top_ids = nullptr;       // [C][8]
    float* top_w = nullptr;           // [C][8]
    float* sh_gu = nullptr;           // [C][1024]
    uint16_t* sh_mid = nullptr;       // [C][512]
    float* sh_out = nullptr;          // [C][2048]
    float* sh_router = nullptr;       // [C]
    float* parts = nullptr;           // [C*8][2048] routed expert outputs of the layer (expert-major rows)
    uint16_t* mid = nullptr;          // [C][512] gate/up output of one expert pass
    int32_t* row_tok = nullptr;       // [C*8]
    float* row_w = nullptr;           // [C*8]
    int32_t* slot_of = nullptr;       // [C*8]
    float* qsa_k = nullptr;           // [C][512]
    float* qsa_v = nullptr;           // [C][512]
    float* idx_qk = nullptr;          // [C][640]
    float* idx_qrot = nullptr;        // [C][512]
    int32_t* idx_sel = nullptr;       // [C][512]
    float* ple_f32 = nullptr;         // [min(C,1024)][2048]
    uint16_t* ple_bf16 = nullptr;     // [min(C,1024)][2048]
    float* ple_ws = nullptr;          // [2*min(C,1024)][8192] layer-1 PLE gated + norm_gated scratch
    uint16_t* merged_w = nullptr;     // weight operand scratch (largest merged projection: 12352 x 2048 BF16)
    float* gdn_scratch = nullptr;     // chunked GDN
    float* idx_scores = nullptr;
    size_t idx_scores_floats = 0;
};

// Reads the PLE rows of the whole prompt ahead of the GPU into a pinned ring (the layer-1 stall of a chunk otherwise).
struct PlePrefetch {
    static constexpr int kCopyEvents = 32;
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    float* ring = nullptr;            // pinned [cap][2048]
    size_t cap = 0;                   // tokens
    const int32_t* tokens = nullptr;  // prompt (valid until stop())
    size_t n = 0, produced = 0, consumed = 0, pending_consume = 0;
    bool active = false, stop_req = false, failed = false;
    std::string err;
    cudaEvent_t copy_ev[kCopyEvents] = {};
    size_t copy_cnt[kCopyEvents] = {};
    int ev_head = 0, ev_tail = 0;
};

bool pf_ple_take(PlePrefetch& q, const int32_t* tokens, int T, float* dst, cudaStream_t s, std::string& err);

struct PrefillV2 {
    PfLtGemm lt;
    PfWs w;
    PlePrefetch ple;
    int chunk = 0;      // max tokens per chunk (rows of all dense workspace buffers)
    int rcap = 0;       // max packed expert rows per compute pass

    int32_t* d_counts = nullptr;    // [256]
    int32_t* d_offsets = nullptr;   // [257]
    int32_t* h_offsets = nullptr;   // pinned [257]
    cudaEvent_t ev_route = nullptr;

    struct Slot {
        uint16_t* gu = nullptr;     // [kPfmMaxGroup, 1024*2048] bf16
        uint16_t* dn = nullptr;     // [kPfmMaxGroup, 2048*512] bf16
        cudaEvent_t ev_dec = nullptr;    // decode finished (recorded on the DMA stream)
        cudaEvent_t ev_done = nullptr;   // compute finished with the slot (recorded on the compute stream)
        int group = -1;                  // group id currently decoded/being decoded in this slot (per layer)
    } ring[kPfmRing];
    size_t stage_stride = 0;
    bool ready = false;
    bool err = false;
    std::string file_err;                 // why a read of the model file failed (reported with `err`)
    bool ws_active = false;
    bool in_warmup = false;   // init warmup: do not seed expert frequencies or capture routing stats
    // cache warming: the prompt's hot experts are admitted from the staging ring; see pfv2_experts
    static constexpr int kLastTok = 32;
    static constexpr int kMaxLayers = 48;
    std::vector<std::vector<char>> staged;   // per group: expert j was staged from RAM (not VRAM-resident)
    int32_t* h_last = nullptr;               // pinned [kMaxLayers][kLastTok * 8]: routing of the last chunk's final tokens
    int last_k = 0;
    bool capture_last = false;
    int32_t* d_recent = nullptr;             // device [256] routed-token counts over the final window of the prompt (final chunk only)
    int32_t* h_recent = nullptr;             // pinned [kMaxLayers * 256]
    int recent_w = 0;
    std::vector<int> cnt_recent;             // [kMaxLayers * 256]
    bool have_last = false;
    int warm_x = 0;                          // admissions per layer from the staging ring in the final chunk (0 = off)
    bool warm_enabled_after = true;
    std::vector<int> cnt_total;              // [kMaxLayers * 256] routed-token counts of this prefill
    std::vector<int> cnt_last;               // ... of the most recent chunk
    int last_chunk_tokens = 0;
    int n_tokens = 0;
    int n_chunks = 1;
    int chunk_idx = -1;
    int tok_done = 0;
    int first_allowed = 0;                   // admission only in the chunks overlapping the final window of the prompt
    int n_allowed = 1;
    bool chunk_allowed = true;
    void* ws_temp = nullptr;                 // temporary allocation when the expert cache cannot lend slots
    float* saved_R = nullptr;                // engine buffers published into the lease while it is held
    uint16_t* saved_dflash_aux = nullptr;

    // Compressed experts are streamed over PCIe on their own stream into a deep staging ring that runs across layer
    // boundaries (group g of layer L+1 is copied while layer L computes); decode (3-slot ring) and compute follow.
    // Depth in decode groups. Half a layer is enough where reading a layer's missing experts takes a small part of the layer's work, and leaves more slots
    // to the experts; where the reading takes most of it (a large file on a card with a PCIe 4.0 link), the link would stand still in the dense half of
    // every layer: there a whole layer is read ahead (BFuzedEngine::pf_read_ahead).
    static constexpr int kStageRing = 16;
    int read_ahead = 8;
    static constexpr int kDenseGroups = 256 / kPfmMaxGroup;
    cudaStream_t copy_stream = nullptr;
    struct StageSlot {
        uint8_t* stage = nullptr;             // [kPfmMaxGroup, stage_stride]
        cudaEvent_t ev_copy = nullptr;        // all RAM->VRAM copies of the group finished
        cudaEvent_t ev_free = nullptr;        // compute finished with the group (stage bytes may be overwritten)
    } stg[kStageRing];
    struct GroupRec {
        PfExpertSrc src[kPfmMaxGroup];
        int eid[kPfmMaxGroup] = {};   // the member's expert id in its layer
        char staged[kPfmMaxGroup] = {};
        int n = 0;   // members (the experts the second card computes as rows are not members)
    } rec[kStageRing];
    int v3_next_copy = 0;
    int v3_next_dec = 0;
    bool dense3 = false;                      // this layer runs the cross-layer streaming schedule
    bool rows_on = false;                     // this chunk: the second card computes its experts' rows (prefill_peer_rows.cpp), nothing is staged for them
    std::future<bool> rows_fut;               // the queuing of the second card's layer work (worker thread)
    std::string rows_err;

    // pending decode groups of the current layer (dense mode: fixed groups of 16 consecutive expert ids)
    std::vector<std::vector<int>> groups;
    int next_decode = 0;             // next group index to issue
    int issued_layer = -1;
};

}  // namespace bfuzed
