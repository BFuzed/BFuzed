// Chunked prefill: grouped expert MoE for large prompt chunks (lossless: exact BF16 weights, FP32 accumulation).
//   per layer: device routing -> per-expert row lists; experts decoded (TENSOR_DICT_3B) into BF16 scratch in groups
//   of 16 on the DMA stream (RAM-resident experts are DMA'd into a staging buffer first), while the compute stream
//   runs grouped tensor-core GEMMs on the previous group. Dense GEMMs use cublasLt algorithms with split-K == 1 only,
//   so a row's result is independent of M (chunk size / expert row count / cache state).
#include "engine.hpp"
#include "prefill_ws.hpp"
#include "prefill/pf_attention.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace bfuzed {
// ----------------------------------------------------------------------------------------------
// PfLtGemm
// ----------------------------------------------------------------------------------------------
bool PfLtGemm::init(std::string& err) {
    if (cublasLtCreate(&lt_) != CUBLAS_STATUS_SUCCESS) { err = "cublasLtCreate failed"; return false; }
    if (cudaMalloc(&ws_, ws_bytes_) != cudaSuccess || cudaMalloc(&d_test_a_, kTestFloats * 4) != cudaSuccess ||
        cudaMalloc(&d_test_b_, kTestFloats * 4) != cudaSuccess) { err = "PfLtGemm scratch alloc failed"; return false; }
    return true;
}

void PfLtGemm::destroy() {
    for (auto& kv : shapes_) {
        if (kv.second.A) cublasLtMatrixLayoutDestroy(kv.second.A);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        for (auto& bc : kv.second.bc) {
            cublasLtMatrixLayoutDestroy(bc.second.first);
            cublasLtMatrixLayoutDestroy(bc.second.second);
        }
    }
    shapes_.clear();
    if (ws_) { cudaFree(ws_); ws_ = nullptr; }
    if (d_test_a_) { cudaFree(d_test_a_); d_test_a_ = nullptr; }
    if (d_test_b_) { cudaFree(d_test_b_); d_test_b_ = nullptr; }
    if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
}

PfLtGemm::Shape* PfLtGemm::shape(int N, int K) {
    const uint64_t key = (static_cast<uint64_t>(N) << 32) | static_cast<uint32_t>(K);
    auto it = shapes_.find(key);
    if (it != shapes_.end()) return &it->second;
    Shape s;
    if (cublasLtMatmulDescCreate(&s.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (cublasLtMatrixLayoutCreate(&s.A, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    return &shapes_.emplace(key, std::move(s)).first->second;
}

bool PfLtGemm::layouts(Shape& s, int M, int N, int K, cublasLtMatrixLayout_t*& B, cublasLtMatrixLayout_t*& C) {
    auto bi = s.bc.find(M);
    if (bi == s.bc.end()) {
        cublasLtMatrixLayout_t b = nullptr, c = nullptr;
        if (cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
        bi = s.bc.emplace(M, std::make_pair(b, c)).first;
    }
    B = &bi->second.first;
    C = &bi->second.second;
    return true;
}

// All algorithms with split-K == 1 / no reduction scheme usable for this shape at `bucket` rows: first the
// heuristic's picks (fast), then (if there are none) an enumeration of (algo id, tile, stages) combinations.
void PfLtGemm::candidates(Shape& s, int N, int K, int bucket, std::vector<cublasLtMatmulAlgo_t>& out) {
    cublasLtMatrixLayout_t *B = nullptr, *C = nullptr;
    if (!layouts(s, bucket, N, K, B, C)) return;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_));
    const uint32_t align = 16;   // weights inside the dense arena are only 16B-aligned
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align, sizeof(align));
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align, sizeof(align));
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align, sizeof(align));
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align, sizeof(align));
    cublasLtMatmulHeuristicResult_t res[64];
    int n = 0;
    cublasLtMatmulAlgoGetHeuristic(lt_, s.desc, s.A, *B, *C, *C, pref, 64, res, &n);
    cublasLtMatmulPreferenceDestroy(pref);
    for (int i = 0; i < n; ++i) {
        int sk = 0, red = 0;
        size_t sz = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
        if (sk <= 1 && red == 0 && res[i].workspaceSize <= ws_bytes_) out.push_back(res[i].algo);
    }
}

bool PfLtGemm::run(Shape& s, const cublasLtMatmulAlgo_t* algo, const uint16_t* W, const uint16_t* X, float* Y, int M,
                   int N, int K, cudaStream_t stream) {
    cublasLtMatrixLayout_t *B = nullptr, *C = nullptr;
    if (!layouts(s, M, N, K, B, C)) return false;
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t st = cublasLtMatmul(lt_, s.desc, &one, W, s.A, X, *B, &zero, Y, *C, Y, *C, algo, ws_, ws_bytes_, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

// Picks the algorithm for (N, K, bucket). The shape's canonical algorithm is the first split-K=1 algorithm the
// heuristic offers for a large M (1K..64K rows); a different (faster) algorithm for a smaller bucket is only adopted if
// it is bit-identical to the canonical one on the caller's real data, otherwise the canonical algorithm is used
// (every split-K=1 algorithm is valid for any M; small M merely wastes tile rows).
bool PfLtGemm::select_algo(Shape& s, int M, int N, int K, int bucket, const uint16_t* W, const uint16_t* X,
                           cudaStream_t stream, cublasLtMatmulAlgo_t& out) {
    const int mt_cap = static_cast<int>(kTestFloats / static_cast<size_t>(N));
    const int mt = std::max(1, std::min({M, 48, mt_cap}));
    if (s.dflt) { out = s.canon; return true; }
    if (!s.have_canon) {
        for (int b = 1024; b <= 65536 && !s.have_canon; b <<= 2) {
            std::vector<cublasLtMatmulAlgo_t> cand;
            candidates(s, N, K, b, cand);
            if (!cand.empty()) { s.canon = cand[0]; s.have_canon = true; }
        }
        if (!s.have_canon) {
            // Robustness: this GPU / cuBLAS offers no split-K == 1 algorithm for the shape. Fall back to ONE canonical algorithm
            // (cublasLt's default heuristic pick, used for every M of this shape) instead of failing; results stay
            // deterministic for a given M but are not guaranteed bit-identical across chunk sizes.
            static bool warned = false;
            if (!warned) { warned = true; console::detail("[prefill] no split-K=1 cublasLt algorithm for N=%d K=%d: using the default heuristic algorithm (chunk-size independence not guaranteed)\n", N, K); }
            s.dflt = true;
            s.have_canon = true;
            std::memset(&s.canon, 0, sizeof(s.canon));
            out = s.canon;
            return true;
        }
    }
    out = s.canon;
    std::vector<cublasLtMatmulAlgo_t> cand;
    candidates(s, N, K, bucket, cand);
    if (cand.empty()) return true;
    std::vector<float> ref(static_cast<size_t>(mt) * N), got(static_cast<size_t>(mt) * N);
    if (!run(s, &s.canon, W, X, d_test_a_, mt, N, K, stream)) return false;
    cudaMemcpyAsync(ref.data(), d_test_a_, ref.size() * 4, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int tried = 0;
    for (const auto& a : cand) {
        if (tried++ >= 8) break;
        if (!run(s, &a, W, X, d_test_b_, mt, N, K, stream)) continue;
        cudaMemcpyAsync(got.data(), d_test_b_, got.size() * 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0) { out = a; return true; }
    }
    return true;
}
bool PfLtGemm::gemm(const uint16_t* W, const uint16_t* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    Shape* s = shape(N, K);
    if (!s) return false;
    int bucket = 16;
    while (bucket < M) bucket <<= 1;
    auto ai = s->algo_by_bucket.find(bucket);
    if (ai == s->algo_by_bucket.end()) {
        cublasLtMatmulAlgo_t a;
        if (!select_algo(*s, M, N, K, bucket, W, X, stream, a)) {
            console::detail("[prefill-v2] no verified split-K=1 cublasLt algo for M<=%d N=%d K=%d\n", bucket, N, K);
            return false;
        }
        ai = s->algo_by_bucket.emplace(bucket, a).first;
    }
    if (!run(*s, s->dflt ? nullptr : &ai->second, W, X, Y, M, N, K, stream)) {
        console::detail("[prefill-v2] cublasLtMatmul failed (M=%d N=%d K=%d)\n", M, N, K);
        return false;
    }
    return true;
}

void PfLtGemm::warmup_shape(const uint16_t* W, const uint16_t* X, int N, int K, const int* buckets, int n_buckets, cudaStream_t stream) {
    Shape* s = shape(N, K);
    if (!s) return;
    for (int i = 0; i < n_buckets; ++i) {
        const int b = buckets[i];
        if (s->algo_by_bucket.find(b) != s->algo_by_bucket.end()) continue;
        cublasLtMatmulAlgo_t a;
        if (select_algo(*s, std::min(b, 48), N, K, b, W, X, stream, a)) {
            s->algo_by_bucket.emplace(b, a);
        }
    }
}
// Engine side: workspace lease, expert streaming / decode / grouped GEMMs, cache warming
// ----------------------------------------------------------------------------------------------
namespace {
float pf_seed_scale() { return 0.25f; }
}  // namespace

bool BFuzedEngine::prefill_v2_init(std::string& err) {
    auto p = std::make_unique<PrefillV2>();
    if (!p->lt.init(err)) return false;
    if (cudaMalloc(&p->d_counts, 256 * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&p->d_offsets, 257 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&p->d_recent, 256 * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&p->h_offsets), 257 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&p->h_recent), PrefillV2::kMaxLayers * 256 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&p->h_last), PrefillV2::kMaxLayers * PrefillV2::kLastTok * kTopK * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "prefill_v2: allocation failed";
        return false;
    }
    // a whole next chunk must fit while the current chunk's slice is still held (it is released at the next take)
    p->ple.cap = 2 * static_cast<size_t>(pf_chunk_) + 1024;
    if (cudaHostAlloc(reinterpret_cast<void**>(&p->ple.ring), p->ple.cap * kPleEmbedDim * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "prefill_v2: PLE ring allocation failed";
        return false;
    }
    for (int i = 0; i < PlePrefetch::kCopyEvents; ++i) {
        cudaEventCreateWithFlags(&p->ple.copy_ev[i], cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&p->ev_route, cudaEventDisableTiming);
    p->stage_stride = model_.max_expert_slot_bytes;
    cudaStreamCreateWithFlags(&p->copy_stream, cudaStreamNonBlocking);
    for (auto& g : p->stg) {
        cudaEventCreateWithFlags(&g.ev_copy, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g.ev_free, cudaEventDisableTiming);
    }
    for (auto& s : p->ring) {
        cudaEventCreateWithFlags(&s.ev_dec, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&s.ev_done, cudaEventDisableTiming);
    }
    p->ready = true;
    pfv2_ = std::move(p);
    return true;
}

void BFuzedEngine::prefill_v2_release() {
    if (!pfv2_) return;
    pfv2_workspace_release();
    auto& p = *pfv2_;
    cudaFree(p.d_counts); cudaFree(p.d_offsets);
    if (p.h_offsets) cudaFreeHost(p.h_offsets);
    if (p.h_last) cudaFreeHost(p.h_last);
    if (p.h_recent) cudaFreeHost(p.h_recent);
    if (p.d_recent) cudaFree(p.d_recent);
    if (p.ple.ring) cudaFreeHost(p.ple.ring);
    for (int i = 0; i < PlePrefetch::kCopyEvents; ++i) {
        if (p.ple.copy_ev[i]) cudaEventDestroy(p.ple.copy_ev[i]);
    }
    if (p.ev_route) cudaEventDestroy(p.ev_route);
    if (p.copy_stream) cudaStreamDestroy(p.copy_stream);
    for (auto& g : p.stg) {
        if (g.ev_copy) cudaEventDestroy(g.ev_copy);
        if (g.ev_free) cudaEventDestroy(g.ev_free);
    }
    for (auto& s : p.ring) {
        if (s.ev_dec) cudaEventDestroy(s.ev_dec);
        if (s.ev_done) cudaEventDestroy(s.ev_done);
    }
    pfv2_.reset();
}

// ---- PLE read-ahead: one worker fills the pinned ring in prompt order; each chunk takes its slice -----------------
void BFuzedEngine::pf_ple_prefetch(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1) {
    if (!pfv2_ || !pfv2_->ready || n_tokens <= 0) return;
    PlePrefetch& q = pfv2_->ple;
    if (q.active) return;
    q.tokens = tokens;
    q.n = static_cast<size_t>(n_tokens);
    q.produced = q.consumed = q.pending_consume = 0;
    q.ev_head = q.ev_tail = 0;
    q.stop_req = q.failed = false;
    q.err.clear();
    q.active = true;
    q.th = std::thread([this, &q, init_prev0, init_prev1]() {
        constexpr size_t kBatch = 1024;
        size_t done = 0;
        while (done < q.n) {
            const size_t ro = done % q.cap;
            const size_t len = std::min({kBatch, q.n - done, q.cap - ro});
            {
                std::unique_lock<std::mutex> lk(q.m);
                q.cv.wait(lk, [&] { return q.stop_req || done + len - q.consumed <= q.cap; });
                if (q.stop_req) return;
            }
            const int32_t p0 = done >= 2 ? q.tokens[done - 2] : (done == 1 ? init_prev1 : init_prev0);
            const int32_t p1 = done >= 1 ? q.tokens[done - 1] : init_prev1;
            std::string e;
            const bool ok = ple_.fetch_batch_sync(q.tokens + done, static_cast<int>(len), p0, p1, q.ring + ro * kPleEmbedDim, e);
            {
                std::lock_guard<std::mutex> lk(q.m);
                if (!ok) { q.failed = true; q.err = e; }
                done += len;
                q.produced = done;
            }
            q.cv.notify_all();
            if (!ok) return;
        }
    });
}

// Uploads a PLE slice (typically 1024 tokens) starting at `tokens` to dst (stream s), waiting for the reader as needed.
// Uses a ring of copy events so consecutive 1024-tok slices overlap GPU compute with SSD reads without stalling on GPU sync.
bool pf_ple_take(PlePrefetch& q, const int32_t* tokens, int T, float* dst, cudaStream_t s, std::string& err) {
    const size_t off = static_cast<size_t>(tokens - q.tokens);
    if (!q.active || off != q.consumed + q.pending_consume || off + static_cast<size_t>(T) > q.n) {
        err = "prefill: PLE read-ahead out of step with the chunk loop";
        return false;
    }
    auto retire = [&](bool block_one) {
        bool freed = false;
        while (q.ev_head != q.ev_tail) {
            const cudaError_t st = block_one ? cudaEventSynchronize(q.copy_ev[q.ev_head])
                                             : cudaEventQuery(q.copy_ev[q.ev_head]);
            if (st != cudaSuccess) break;
            const size_t c = q.copy_cnt[q.ev_head];
            q.ev_head = (q.ev_head + 1) % PlePrefetch::kCopyEvents;
            {
                std::lock_guard<std::mutex> lk(q.m);
                q.consumed += c;
                q.pending_consume -= c;
            }
            freed = true;
            if (block_one) break;
        }
        if (freed) q.cv.notify_all();
    };
    retire(false);
    // Ensure at least one event slot is free and the producer has ring space to reach off + T (no deadlock).
    while (((q.ev_tail + 1) % PlePrefetch::kCopyEvents == q.ev_head) ||
           (q.ev_head != q.ev_tail && off + static_cast<size_t>(T) - q.consumed > q.cap)) {
        retire(true);
    }
    {
        std::unique_lock<std::mutex> lk(q.m);
        q.cv.wait(lk, [&] { return q.failed || q.produced >= off + static_cast<size_t>(T); });
        if (q.failed) { err = q.err; return false; }
    }
    size_t done = 0;
    while (done < static_cast<size_t>(T)) {
        const size_t ro = (off + done) % q.cap;
        const size_t len = std::min(static_cast<size_t>(T) - done, q.cap - ro);
        cudaMemcpyAsync(dst + done * kPleEmbedDim, q.ring + ro * kPleEmbedDim, len * kPleEmbedDim * sizeof(float),
                        cudaMemcpyHostToDevice, s);
        done += len;
    }
    cudaEventRecord(q.copy_ev[q.ev_tail], s);
    q.copy_cnt[q.ev_tail] = static_cast<size_t>(T);
    q.ev_tail = (q.ev_tail + 1) % PlePrefetch::kCopyEvents;
    q.pending_consume += static_cast<size_t>(T);
    return true;
}

// ---- prefill workspace: leased only while a prefill runs, from the LAST slots of the expert cache's VRAM pool (the
// cache moves those experts out and takes the slots back at release), or a temporary allocation when it cannot lend.
namespace {
struct PfBufDesc {
    void** pp;
    size_t per_tok;   // bytes per token row
    size_t fixed;     // bytes independent of the chunk size
};
template <typename T>
void pf_add(std::vector<PfBufDesc>& t, T*& p, size_t per_tok, size_t fixed = 0) {
    t.push_back({reinterpret_cast<void**>(&p), per_tok * sizeof(T), fixed * sizeof(T)});
}
size_t pf_align(size_t v) { return (v + 255) & ~size_t(255); }
size_t pf_total(const std::vector<PfBufDesc>& t, int chunk) {
    size_t s = 0;
    for (const auto& d : t) s += pf_align(d.per_tok * static_cast<size_t>(chunk) + d.fixed);
    return s;
}
template <typename CacheT>
uint8_t* call_borrow_tail(CacheT& cache, int n, int min_experts) {
    if constexpr (requires { cache.borrow_tail(n, min_experts); }) {
        return cache.borrow_tail(n, min_experts);
    } else {
        (void)min_experts;
        return cache.borrow_tail(n);
    }
}
}  // namespace

// ---- one description of the lease layout (see prefill_ws.hpp) ------------------------------------------------------------------
namespace {
struct PfWsLists {
    std::vector<PfBufDesc> base, gdn, qsa, moe;   // base: always live; gdn / qsa / moe: disjoint phase overlays (see pf_ws_total)
    size_t idx_floats = 0;
};
// Pointer sinks of one description: the lease points them into its block, the planner's size query leaves them unused.
struct PfWsPtrs {
    PfWs w;
    uint16_t* aux = nullptr;
    uint8_t* stg[PrefillV2::kStageRing] = {};
    uint16_t* gu[kPfmRing] = {};
    uint16_t* dn[kPfmRing] = {};
};

void pf_ws_build(PfWsLists& L, PfWsPtrs& P, const PfWsShape& s) {
    PfWs& w = P.w;
    auto& t_base = L.base;
    auto& t_gdn = L.gdn;
    auto& t_qsa = L.qsa;
    auto& t_moe = L.moe;
    // Always-live buffers across a layer + fixed scratch.
    pf_add(t_base, w.R, kHcDim); pf_add(t_base, w.mixed_bf16, kHidden); pf_add(t_base, w.xn_bf16, kHcDim);
    pf_add(t_base, w.lo, 260); pf_add(t_base, w.lo_bf16, 256); pf_add(t_base, w.inv_rms, 4); pf_add(t_base, w.inject, 4);
    pf_add(t_base, w.attn_bf16, kGdnValDim); pf_add(t_base, w.block_out, kHidden);
    // Layer-1 PLE runs in 1024-token slices, so ple_f32 / ple_bf16 / ple_ws never need more than 1024 rows.
    const size_t ple_rows = static_cast<size_t>(std::max(1, std::min(s.tmax, 1024)));
    pf_add(t_base, w.ple_f32, 0, ple_rows * kPleEmbedDim);
    pf_add(t_base, w.ple_bf16, 0, ple_rows * kPleEmbedDim);
    pf_add(t_base, w.ple_ws, 0, 2 * ple_rows * kHcDim);
    if (s.dflash) {   // the DFlash2 aux taps are part of the leased workspace
        pf_add(t_base, P.aux, 10240);
        if (s.dflash_tap1) pf_add(t_base, w.mixed_f32, kHidden);
    }
    pf_add(t_base, w.merged_w, 0, static_cast<size_t>(kPfProjStride) * kHidden);
    pf_add(t_base, w.gdn_scratch, 0, gdn_chunked_scratch_floats());
    const size_t nb_max = static_cast<size_t>(s.max_seq / 4 + 8);
    const int c0 = std::min(s.tmax, s.chunk_cap);
    // L2-batched pf_indexer uses <=48 MiB waves (<=16M floats = 64 MiB covers 64 rows @ 1M and attn_union_words @ 16K).
    size_t idx_floats = std::min<size_t>(16u << 20, nb_max * static_cast<size_t>(c0));
    idx_floats = std::max<size_t>(idx_floats, nb_max * 48);
    idx_floats = std::max<size_t>(idx_floats, pf::attn_union_words(0, c0) + 2 * pf::kAttnUnionStride);
    L.idx_floats = idx_floats;
    pf_add(t_base, w.idx_scores, 0, idx_floats);
    const int n_stg = (s.tmax >= 1024) ? std::clamp(s.read_ahead, kPfmRing, PrefillV2::kStageRing) : kPfmRing;
    for (int gi = 0; gi < n_stg; ++gi) pf_add(t_base, P.stg[gi], 0, static_cast<size_t>(kPfmMaxGroup) * s.stage_stride);
    for (int gi = 0; gi < kPfmRing; ++gi) {
        pf_add(t_base, P.gu[gi], 0, static_cast<size_t>(kPfmMaxGroup) * 1024 * 2048);
        pf_add(t_base, P.dn[gi], 0, static_cast<size_t>(kPfmMaxGroup) * 2048 * 512);
    }

    // Disjoint phase overlays: Attention/GDN buffers and MoE buffers are never live at the same time (flush consumes pending
    // before the next phase starts), and QSA vs GDN buffers never overlap within Attention/GDN. Saves ~375 VRAM slots at C=16K!
    pf_add(t_gdn, w.proj, kPfProjStride); pf_add(t_gdn, w.act, kGdnQkvDim);
    pf_add(t_gdn, w.gdn_o, kGdnValDim); pf_add(t_gdn, w.gate, kGdnHv); pf_add(t_gdn, w.beta, kGdnHv);
    // QSA shares proj/act prefix with GDN, then aliases qsa_k/v/idx_* over gdn_o/gate/beta.
    pf_add(t_qsa, w.qsa_k, 512); pf_add(t_qsa, w.qsa_v, 512); pf_add(t_qsa, w.idx_qk, 640);
    pf_add(t_qsa, w.idx_qrot, 512); pf_add(t_qsa, w.idx_sel, 512);
    // MoE overlay: aliases the entire Attention/GDN region.
    pf_add(t_moe, w.parts, static_cast<size_t>(kTopK) * kHidden); pf_add(t_moe, w.mid, kMoeInter);
    pf_add(t_moe, w.router, kNumExperts); pf_add(t_moe, w.top_ids, kTopK); pf_add(t_moe, w.top_w, kTopK);
    pf_add(t_moe, w.sh_gu, 2 * kMoeInter); pf_add(t_moe, w.sh_mid, kMoeInter); pf_add(t_moe, w.sh_out, kHidden);
    pf_add(t_moe, w.sh_router, 1); pf_add(t_moe, w.row_tok, kTopK); pf_add(t_moe, w.row_w, kTopK); pf_add(t_moe, w.slot_of, kTopK);
}

size_t pf_ws_total(const PfWsLists& L, int chunk) {
    const size_t base_b = pf_total(L.base, chunk);
    const size_t pa_prefix = pf_align(L.gdn[0].per_tok * static_cast<size_t>(chunk)) +
                             pf_align(L.gdn[1].per_tok * static_cast<size_t>(chunk));
    const size_t gdn_tail = pf_total(L.gdn, chunk) - pa_prefix;
    const size_t qsa_tail = pf_total(L.qsa, chunk);
    const size_t attn_b = pa_prefix + std::max(gdn_tail, qsa_tail);
    const size_t moe_b = pf_total(L.moe, chunk);
    return base_b + std::max(attn_b, moe_b);
}
}  // namespace

size_t pf_workspace_bytes(const PfWsShape& s, int C) {
    PfWsLists L;
    PfWsPtrs P;
    pf_ws_build(L, P, s);
    return pf_ws_total(L, std::max(1, C));
}

// Decode groups read ahead for chunks of T tokens: a whole layer when the link needs more than half of a layer's own work for the experts it misses.
int BFuzedEngine::pf_read_ahead(int T) {
    if (T < 1024 || pf_calib_.h2d_bw_gbs <= 0 || pf_work_tps() <= 0) return 8;
    double bytes = 0;
    for (int gid = 0; gid < kNumLayers * kNumExperts; ++gid)
        if (!cache_.peek_slot_base(gid)) bytes += static_cast<double>(model_.expert_table[static_cast<size_t>(gid)].total_bytes);
    const double read_s = bytes / (pf_calib_.h2d_bw_gbs * 1e9), work_s = T / pf_work_tps();
    return read_s > 0.5 * work_s ? PrefillV2::kStageRing : 8;
}

int BFuzedEngine::pfv2_workspace_acquire(int tmax) {
    if (!pfv2_ || !pfv2_->ready) return 0;
    auto& p = *pfv2_;
    if (p.ws_active) return p.chunk;
    PfWs& w = p.w;
    w = PfWs{};
    // The layout is described once (pf_ws_build): the same description sizes the planner's spare RAM slots.
    PfWsShape shape;
    shape.tmax = tmax;
    shape.chunk_cap = pf_chunk_;
    shape.max_seq = cfg_.max_seq_len;
    shape.dflash = cfg_.draft_mode == SpecMode::DFLASH2;
    shape.dflash_tap1 = shape.dflash && cfg_.dflash_tap_mode == 1;
    shape.stage_stride = p.stage_stride;
    PfWsLists L;
    PfWsPtrs P;
    {   // reading a whole layer ahead takes 128 more expert slots: only when the card can lend them and the RAM can take their experts beside the full chunk
        const int C = std::max(1, std::min(tmax, pf_chunk_));
        shape.read_ahead = pf_read_ahead(C);
        if (shape.read_ahead > 8) {
            const int n = static_cast<int>((pf_workspace_bytes(shape, C) + cache_.slot_bytes() - 1) / cache_.slot_bytes());
            if (n > cache_.lendable_slots(cfg_.pf_expert_floor) || !cache_.can_borrow_tail(n, cfg_.pf_expert_floor)) shape.read_ahead = 8;
        }
        p.read_ahead = shape.read_ahead;
    }
    pf_ws_build(L, P, shape);
    const size_t idx_floats = L.idx_floats;
    auto total_bytes = [&](int chunk) -> size_t { return pf_ws_total(L, chunk); };

    int C = std::max(1, std::min(tmax, pf_chunk_));
    const int C_plan = C;
    const int min_C = std::min(C, 64);
    const int max_borrow = cache_.lendable_slots(cfg_.pf_expert_floor);
    uint8_t* base = nullptr;
    p.ws_temp = nullptr;
    // every layer expert in VRAM before the lease: the lease's displaced experts all come back afterwards (restore_displaced_experts), and the
    // prompt admission (which swaps prompt-hot experts into other experts' slots) would only tear holes into the resident set
    const bool resident_before = cache_.refresh_lm_resident();
    bool floor_limited = false;   // a chunk was too big for the slots the card can lend (the expert floor / a small VRAM cap), not refused by the RAM pool
    bool pool_refused = false;    // the RAM pool could not take the displaced experts
    while (C >= min_C) {   // exclusive mode: borrow_tail sends the experts of those slots back to RAM, nullptr if the pool cannot take them
        const size_t bytes = total_bytes(C);
        const int n = static_cast<int>((bytes + cache_.slot_bytes() - 1) / cache_.slot_bytes());
        if (n <= max_borrow) {
            base = call_borrow_tail(cache_, n, cfg_.pf_expert_floor);
            if (base) break;
            pool_refused = true;
        } else {
            floor_limited = true;
        }
        if (C == min_C) break;
        // the next try is the largest chunk whose lease the card can lend and the RAM pool can take (found without touching anything), not half of this one
        auto n_of = [&](int c) { return static_cast<int>((total_bytes(c) + cache_.slot_bytes() - 1) / cache_.slot_bytes()); };
        auto fits = [&](int c) { return n_of(c) <= max_borrow && cache_.can_borrow_tail(n_of(c), cfg_.pf_expert_floor); };
        int lo = min_C, hi = C - 1, best = -1;
        while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            if (fits(mid)) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
        }
        C = best >= 0 ? best : min_C;
    }
    if (base && C < C_plan) {
        // A somewhat smaller chunk slows only this piece. With several requests
        // the decode's expert exchanges may hold the places a full lease needs; the lease first moves such large tail experts into the slots of
        // cold small ones (ExpertCache::rebalance_lease_tail), so this line is left for a card that cannot lend more slots, or no RAM room at all.
        const char* why = pool_refused ? "not enough spare RAM slots to take the displaced experts"
                                       : floor_limited ? "the card cannot lend that many expert slots above the prefill expert floor" : "no reason recorded";
        const int pct = static_cast<int>(100.0 * static_cast<double>(C) / static_cast<double>(C_plan) + 0.5);
        console::detail("[prefill] %sworkspace lease for chunk %d (%d slots) was refused (%s); this piece runs with chunk %d (%d %% of it)\n",
                     C * 2 >= C_plan ? "" : "WARNING: ", C_plan, static_cast<int>((total_bytes(C_plan) + cache_.slot_bytes() - 1) / cache_.slot_bytes()), console::ours(why),
                     C, pct);
    }
    if (!base) {   // the cache cannot lend memory: temporary allocation sized to what is free
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t margin = 192ull << 20;
        C = std::max(1, std::min(tmax, pf_chunk_));
        while (C > 256 && total_bytes(C) + margin > free_b) C = C / 2;
        if (total_bytes(C) + margin > free_b) return 0;
        if (cudaMalloc(&p.ws_temp, total_bytes(C)) != cudaSuccess) { cudaGetLastError(); p.ws_temp = nullptr; return 0; }
        base = static_cast<uint8_t*>(p.ws_temp);
    }
    auto assign_list = [&](const std::vector<PfBufDesc>& list, size_t off) -> size_t {
        for (const auto& d : list) {
            *d.pp = base + off;
            off += pf_align(d.per_tok * static_cast<size_t>(C) + d.fixed);
        }
        return off;
    };
    const size_t phase_off = assign_list(L.base, 0);
    assign_list(L.gdn, phase_off);
    const size_t pa_prefix = pf_align(L.gdn[0].per_tok * static_cast<size_t>(C)) +
                             pf_align(L.gdn[1].per_tok * static_cast<size_t>(C));
    assign_list(L.qsa, phase_off + pa_prefix);
    assign_list(L.moe, phase_off);
    w = P.w;
    uint16_t* aux = P.aux;
    for (int gi = 0; gi < PrefillV2::kStageRing; ++gi) p.stg[gi].stage = P.stg[gi];
    for (int gi = 0; gi < kPfmRing; ++gi) { p.ring[gi].gu = P.gu[gi]; p.ring[gi].dn = P.dn[gi]; }
    w.idx_scores_floats = idx_floats;
    // prefill_chunk (engine.cpp) reads the chunk's residual rows (MTP) and DFlash2 taps after the forward
    p.saved_R = d_pf_R_;
    p.saved_dflash_aux = d_pf_dflash_aux_;
    d_pf_R_ = w.R;
    if (aux) d_pf_dflash_aux_ = aux;
    p.chunk = C;
    p.rcap = C;
    p.ws_active = true;
    // Admit the prompt's hot experts from the staging ring (nothing is read again), so many a layer: more of them save the replies nothing. Victims are clean slots only, which
    // costs the prompt next to nothing. The count is also bounded by the final window (pfv2_experts).
    constexpr int kAdmitPerLayer = 64;
    p.warm_x = p.ws_temp || p.in_warmup || resident_before ? 0 : kAdmitPerLayer;
    p.cnt_total.assign(static_cast<size_t>(PrefillV2::kMaxLayers) * kNumExperts, 0);
    p.cnt_last.assign(static_cast<size_t>(PrefillV2::kMaxLayers) * kNumExperts, 0);
    p.cnt_recent.assign(static_cast<size_t>(PrefillV2::kMaxLayers) * kNumExperts, 0);
    p.recent_w = 0;
    p.n_tokens = tmax;
    p.n_chunks = (tmax + C - 1) / C;
    p.chunk_idx = -1;
    p.tok_done = 0;
    p.first_allowed = p.n_chunks - 1;
    for (int c = 0; c < p.n_chunks; ++c) if (std::min((c + 1) * C, tmax) > tmax - 8192) { p.first_allowed = c; break; }
    p.n_allowed = p.n_chunks - p.first_allowed;
    p.have_last = false;
    p.capture_last = false;
    return C;
}

void BFuzedEngine::pfv2_workspace_release() {
    if (!pfv2_) return;
    auto& p = *pfv2_;
    if (p.ple.active) {
        {
            std::lock_guard<std::mutex> lk(p.ple.m);
            p.ple.stop_req = true;
        }
        p.ple.cv.notify_all();
        p.ple.th.join();
        p.ple.active = false;
    }
    cache_.file_post_clear();   // model-file reads announced and not taken are dropped (the decode's own reads go through the planner)
    if (!p.ws_active) return;   // (the reader runs without a lease when the lease failed)
    cudaStreamSynchronize(p.copy_stream);
    cudaStreamSynchronize(stream_dma_);
    cudaStreamSynchronize(stream_compute_);
    d_pf_R_ = p.saved_R;
    d_pf_dflash_aux_ = p.saved_dflash_aux;
    if (p.ws_temp) { cudaFree(p.ws_temp); p.ws_temp = nullptr; }
    cache_.end_borrow();
    {   // the lease displaced experts of a fully resident cache: they come back first (decode keeps its resident graphs, no misses)
        int restored = 0;
        std::string rerr;
        if (!cache_.restore_displaced_experts(stream_dma_, restored, rerr))
            console::detail("[prefill] WARNING: bringing the displaced experts back failed: %s\n", console::reason(rerr));
    }
    p.ws_active = false;
}

// The single place that decides where prefill reads an expert from. Prefill only READS: no insertion / eviction / LRU touch.
PfExpertSrc BFuzedEngine::pf_expert_src(int layer, int expert) {
    const int gid = layer * kNumExperts + expert;
    const auto& ent = model_.expert_table[gid];
    PfExpertSrc r{};
    r.gu_off = ent.gu_offset;
    r.dn_off = ent.dn_offset;
    if (const uint8_t* base = cache_.peek_slot_base(gid)) {   // resident in a VRAM slot: decode straight from it
        r.vram_base = base;
        return r;
    }
    if (peer_on_) {   // owned by the second card: the copy to this card's staging reads its slot there (a driver-staged copy between two cards)
        const int ps = peer_adapt_.placement().slot_of(gid);
        if (ps >= 0 && !peer_ram_.empty() && peer_ram_[static_cast<size_t>(gid)]) {   // its copy in RAM: as with one card
            r.host = peer_ram_[static_cast<size_t>(gid)];
            r.host_bytes = static_cast<size_t>(ent.dn_offset) + ent.dn_bytes;
            return r;
        }
        if (ps >= 0) {
            r.host = peer_.arena() + static_cast<size_t>(ps) * peer_.stride();
            r.host_bytes = static_cast<size_t>(ent.dn_offset) + ent.dn_bytes;
            r.peer = true;
            return r;
        }
    }
    r.host = cache_.location(gid);   // pinned RAM copy / RAM pool slot (UVA address: DMA source)
    r.file = !r.host && cache_.file_tier();   // only in the model file: read right before its copy (pf_take_file)
    r.host_bytes = static_cast<size_t>(ent.dn_offset) + ent.dn_bytes;
    return r;
}

namespace {
// SSD tier: the bytes of a file-only expert into a bounce slot. The layer's file-only experts were announced to the cache in this order
// (post_file_reads), so their reads are already in flight and this waits for this expert's read only. The caller copies from src.host
// and then releases src.bounce on the copy's stream. False (and the reason kept for the chunk's error) when the read failed.
bool pf_take_file(ExpertCache& cache, PrefillV2& p, int gid, PfExpertSrc& src) {
    if (!src.file) return true;
    std::string e;
    src.host = cache.file_stage(gid, src.bounce, e);
    if (!src.host && p.file_err.empty()) p.file_err = e;
    return src.host != nullptr;
}

// SSD tier: announces the experts of `layer` that the prefill will read from the model file, in the order it takes them: the routed experts
// of a sparse layer (`routed`: the layer's decode groups) or every expert of a dense layer that is staged here (`staged_here`), so their
// reads go out together. `file_only(e)`: where the prefill takes expert e of the layer from (pf_expert_src) is the model file.
template <class FileOnly, class StagedHere>
void post_file_reads(ExpertCache& cache, int layer, const std::vector<std::vector<int>>* routed, FileOnly&& file_only, StagedHere&& staged_here) {
    if (!cache.file_tier() || layer < 0 || layer >= kNumLayers) return;
    std::vector<int> gids;
    if (routed) {
        for (const auto& g : *routed)
            for (int e : g)
                if (file_only(e)) gids.push_back(layer * kNumExperts + e);
    } else {
        for (int e = 0; e < kNumExperts; ++e)
            if (staged_here(e) && file_only(e)) gids.push_back(layer * kNumExperts + e);
    }
    if (!gids.empty()) cache.file_post(gids.data(), static_cast<int>(gids.size()));
}
}  // namespace

// Sparse layers (small chunks): only the routed experts, copied and decoded on the DMA stream.
void BFuzedEngine::pfv2_issue_decode(int layer, int g) {
    auto& p = *pfv2_;
    auto& s = p.ring[g % kPfmRing];
    cudaStreamWaitEvent(stream_dma_, s.ev_done, 0);
    const auto& ex = p.groups[g];
    PfmDecodeJob job{};
    job.codec = static_cast<uint8_t>(model_.expert_codec());
    job.n = static_cast<int>(ex.size());
    if (p.staged.size() <= static_cast<size_t>(g)) p.staged.resize(g + 1);
    p.staged[g].assign(ex.size(), 0);
    for (int j = 0; j < job.n; ++j) {
        PfExpertSrc src = pf_expert_src(layer, ex[j]);
        if (src.vram_base) {
            job.gu[j] = src.vram_base + src.gu_off;
            job.dn[j] = src.vram_base + src.dn_off;
        } else {
            if (!pf_take_file(cache_, p, layer * kNumExperts + ex[j], src) || !src.host) { p.err = true; continue; }
            p.staged[g][j] = 1;
            uint8_t* dst = p.stg[g % kPfmRing].stage + static_cast<size_t>(j) * p.stage_stride;   // staging ring shared with the dense path
            cudaMemcpyAsync(dst, src.host, src.host_bytes, cudaMemcpyDefault, stream_dma_);
            if (src.bounce >= 0) cache_.file_release(src.bounce, stream_dma_);
            job.gu[j] = dst + src.gu_off;
            job.dn[j] = dst + src.dn_off;
        }
    }
    launch_pfm_decode(job, s.gu, s.dn, stream_dma_);
    cudaEventRecord(s.ev_dec, stream_dma_);
}

// Dense layers (large chunks, every expert active): compressed experts stream over PCIe on their own stream into a deep
// staging ring that runs across layer boundaries, so the copies overlap the dense work of the layer before.
void BFuzedEngine::pfv2_prefetch_layer(int layer, int T) {
    pf_layer_ = layer;
    if (pfv2_ && layer == 0) pfv2_->rows_on = peer_rows_choose(T, peer_owned_count());   // rows on the second card or staging, for the whole chunk
    if (layer == 0) cache_.file_post_clear();   // a new chunk: model-file reads announced for the last one and not taken are dropped
    if (!pfv2_ || !pfv2_->ready || pfv2_->in_warmup || T < 1024) return;
    // Every expert of a dense layer is streamed whatever the routing: the next layer's file-only experts are read while this layer computes
    // (at the first layer, this layer's own first).
    for (const int L : {layer == 0 ? 0 : -1, layer + 1})
        post_file_reads(cache_, L, nullptr, [&](int e) { return pf_expert_src(L, e).file; }, [&](int e) { return !pf_rows_excl(L, e); });
    auto& p = *pfv2_;
    p.groups.clear();
    for (int e0 = 0; e0 < kNumExperts; e0 += kPfmMaxGroup) {
        std::vector<int> g;
        for (int e = e0; e < e0 + kPfmMaxGroup; ++e) if (!pf_rows_excl(layer, e)) g.push_back(e);   // (the second card's rows-experts are not decoded here)
        p.groups.push_back(std::move(g));
    }
    p.next_decode = 0;
    const int total = kNumLayers * PrefillV2::kDenseGroups;
    if (layer == 0) {
        p.v3_next_copy = 0;
        p.v3_next_dec = 0;
        while (p.v3_next_copy < std::min(p.read_ahead, total)) pfv3_issue_copy(p.v3_next_copy++);
        while (p.v3_next_dec < std::min(kPfmRing, total)) pfv3_issue_dec(p.v3_next_dec++);
    }
    p.dense3 = true;
    p.issued_layer = layer;
}

void BFuzedEngine::pfv3_issue_copy(int gseq) {
    auto& p = *pfv2_;
    const int layer = gseq / PrefillV2::kDenseGroups, g = gseq % PrefillV2::kDenseGroups;
    auto& st = p.stg[gseq % p.read_ahead];
    auto& rec = p.rec[gseq % p.read_ahead];
    cudaStreamWaitEvent(p.copy_stream, st.ev_free, 0);   // compute of group gseq - read_ahead is done with these bytes
    int m = 0;   // members of the group: the experts the second card computes as rows (rows_on) are left out
    bool any_peer = false;
    for (int j = 0; j < kPfmMaxGroup; ++j) {
        const int e = g * kPfmMaxGroup + j;
        if (pf_rows_excl(layer, e)) continue;
        rec.src[m] = pf_expert_src(layer, e);
        rec.eid[m] = e;
        any_peer = any_peer || (rec.src[m].peer && peer_rows_ok_);
        ++m;
    }
    rec.n = m;
    // The second card's experts of the group go through pinned host memory in one piece: its card copies them out ahead of time (own stream, bounce ring),
    // this card's copy stream reads them from there.
    const uint8_t* hblob = any_peer ? peer_blob_prestage(gseq, rec.src, m) : nullptr;
    for (int mj = 0; mj < m; ++mj) {
        PfExpertSrc& src = rec.src[mj];
        rec.staged[mj] = 0;
        if (src.vram_base) continue;
        if (!pf_take_file(cache_, p, layer * kNumExperts + rec.eid[mj], src) || !src.host) { p.err = true; continue; }
        rec.staged[mj] = 1;
        const uint8_t* from = (hblob && src.peer) ? hblob + static_cast<size_t>(mj) * peer_rows_.blob_stride : src.host;
        cudaMemcpyAsync(st.stage + static_cast<size_t>(mj) * p.stage_stride, from, src.host_bytes, cudaMemcpyDefault, p.copy_stream);
        if (src.bounce >= 0) cache_.file_release(src.bounce, p.copy_stream);
    }
    if (hblob) peer_blob_release(gseq);
    cudaEventRecord(st.ev_copy, p.copy_stream);
}

void BFuzedEngine::pfv3_issue_dec(int gseq) {
    auto& p = *pfv2_;
    auto& s = p.ring[gseq % kPfmRing];
    auto& st = p.stg[gseq % p.read_ahead];
    auto& rec = p.rec[gseq % p.read_ahead];
    cudaStreamWaitEvent(stream_dma_, s.ev_done, 0);      // decoded slot free (compute of gseq - kPfmRing done)
    cudaStreamWaitEvent(stream_dma_, st.ev_copy, 0);     // compressed bytes arrived
    PfmDecodeJob job{};
    job.codec = static_cast<uint8_t>(model_.expert_codec());
    job.n = rec.n;
    for (int j = 0; j < rec.n; ++j) {
        const PfExpertSrc& src = rec.src[j];
        const uint8_t* b = src.vram_base ? src.vram_base : st.stage + static_cast<size_t>(j) * p.stage_stride;
        job.gu[j] = b + src.gu_off;
        job.dn[j] = b + src.dn_off;
    }
    if (job.n > 0) launch_pfm_decode(job, s.gu, s.dn, stream_dma_);
    cudaEventRecord(s.ev_dec, stream_dma_);
}

void BFuzedEngine::pfv2_route(int T) {
    auto& p = *pfv2_;
    PfWs& w = p.w;
    const int P = T * kTopK;
    launch_pfm_count(w.top_ids, P, p.d_counts, stream_compute_);
    launch_pfm_scan(p.d_counts, p.d_offsets, stream_compute_);
    launch_pfm_compact(w.top_ids, w.top_w, P, p.d_offsets, w.row_tok, w.row_w, w.slot_of, stream_compute_);
    cudaMemcpyAsync(p.h_offsets, p.d_offsets, 257 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_);
    if (p.capture_last && pf_layer_ >= 0 && pf_layer_ < PrefillV2::kMaxLayers) {
        const int K = std::min(T, PrefillV2::kLastTok);
        cudaMemcpyAsync(p.h_last + static_cast<size_t>(pf_layer_) * PrefillV2::kLastTok * kTopK, w.top_ids + static_cast<size_t>(T - K) * kTopK,
                        static_cast<size_t>(K) * kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_);
        p.last_k = K;
        p.have_last = true;
        const int W = std::min(T, 1024);   // routing counts of the final window of the prompt (what the first decode steps resemble)
        launch_pfm_count(w.top_ids + static_cast<size_t>(T - W) * kTopK, W * kTopK, p.d_recent, stream_compute_);
        cudaMemcpyAsync(p.h_recent + static_cast<size_t>(pf_layer_) * 256, p.d_recent, 256 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_compute_);
        p.recent_w = W;
    }
    cudaEventRecord(p.ev_route, stream_compute_);
    if (p.rows_on) pfv2_peer_rows_send(pf_layer_, T);   // the second card gets the mixed rows and the routing now and routes by itself
}

// All routed experts of the layer: per decode group, grouped gate/up then down GEMMs writing parts[row] (expert-major rows).
// The weighted sum over a token's 8 experts is part of the next residual write (pf_blocks).
bool BFuzedEngine::pfv2_experts(int layer, int T, std::string& err) {
    auto& p = *pfv2_;
    PfWs& w = p.w;
    cudaEventSynchronize(p.ev_route);
    const int32_t* off = p.h_offsets;
    auto cnt = [&](int e) { return off[e + 1] - off[e]; };
    peer_way_time(layer, T);
    peer_rows_learn(layer, T, off);
    const bool dense3 = p.dense3 && p.issued_layer == layer;
    p.dense3 = false;

    if (!dense3 && p.issued_layer != layer) {
        p.groups.clear();
        std::vector<int> cur;
        for (int e = 0; e < kNumExperts; ++e) {
            if (cnt(e) == 0 || pf_rows_excl(layer, e)) continue;
            cur.push_back(e);
            if (static_cast<int>(cur.size()) == kPfmMaxGroup) { p.groups.push_back(std::move(cur)); cur.clear(); }
        }
        if (!cur.empty()) p.groups.push_back(std::move(cur));
        p.next_decode = 0;
        // the routing is known: the layer's file-only experts are read together, in the order they are staged
        post_file_reads(cache_, layer, &p.groups, [&](int e) { return pf_expert_src(layer, e).file; }, [](int) { return true; });
    }
    p.issued_layer = -1;
    const int ng = static_cast<int>(p.groups.size());

    // Cache warming: the experts to admit from the staging ring are picked below; they are copied right after their GEMMs.
    std::vector<char> admit_flag(kNumExperts, 0);
    if (layer == 0) {
        ++p.chunk_idx;
        p.last_chunk_tokens = T;
        p.chunk_allowed = (p.chunk_idx >= p.first_allowed);
        p.tok_done += T;
    }
    if (!p.in_warmup) {
        for (int e = 0; e < kNumExperts; ++e) {   // routing statistics of the real prompt (also seeds the eviction scores)
            const int gid = layer * kNumExperts + e;
            if (layer < PrefillV2::kMaxLayers && !p.cnt_total.empty()) {
                p.cnt_last[gid] = cnt(e);
                p.cnt_total[gid] += cnt(e);
                if (p.capture_last) p.cnt_recent[gid] = p.h_recent[layer * 256 + e];
            }
            if (cnt(e) == 0) continue;
            cache_.seed_freq(gid, pf_seed_scale() * static_cast<float>(cnt(e)) / static_cast<float>(T));
        }
    }
    if (p.warm_x > 0 && p.capture_last && !p.in_warmup && layer > 0 && layer < PrefillV2::kMaxLayers) {
        // The final chunk's most-used non-resident experts of this layer (recent window first) replace the lowest-score residents of earlier layers
        std::vector<std::pair<int, int>> cand;
        for (int e = 0; e < kNumExperts; ++e) {
            if (cnt(e) == 0 || cache_.peek_slot_base(layer * kNumExperts + e)) continue;
            cand.push_back({p.h_recent[layer * 256 + e] * 65536 + std::min(cnt(e), 65535), e});
        }
        std::sort(cand.begin(), cand.end(), [](const std::pair<int, int>& a, const std::pair<int, int>& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        const int quota_l = std::min(p.warm_x, std::max(8, p.recent_w / 4));   // few tokens in the final window = few worth admitting
        for (size_t i = 0; i < cand.size() && static_cast<int>(i) < quota_l; ++i) admit_flag[cand[i].second] = 1;
        cache_.admit_prepare(layer, quota_l);
    }
    if (p.rows_on) {   // the second card's experts: queued on a worker thread, next to this thread's launches for the main card's own experts
        p.rows_err.clear();
        p.rows_fut = std::async(std::launch::async, [this, layer, off]() { return pfv2_peer_rows_run(layer, off, pfv2_->rows_err); });
    }
    if (!dense3) while (p.next_decode < std::min(ng, kPfmRing)) pfv2_issue_decode(layer, p.next_decode++);

    for (int g = 0; g < ng; ++g) {
        const int gseq = layer * PrefillV2::kDenseGroups + g;
        auto& s = p.ring[(dense3 ? gseq : g) % kPfmRing];
        cudaStreamWaitEvent(stream_compute_, s.ev_dec, 0);
        const auto& ex = p.groups[g];
        int i = 0;
        const int n = static_cast<int>(ex.size());
        while (i < n) {
            while (i < n && cnt(ex[i]) == 0) ++i;
            if (i >= n) break;
            int i1 = i;
            int rows = 0;
            const int r0c = off[ex[i]];
            while (i1 < n && rows + cnt(ex[i1]) <= p.rcap && off[ex[i1]] == r0c + rows) { rows += cnt(ex[i1]); ++i1; }   // (rows stay contiguous: the second card's experts can sit between)
            if (i1 == i) { err = "prefill: expert rows exceed row capacity"; return false; }
            const int r0 = off[ex[i]];   // rows of the group's experts are contiguous
            int counts[kPfgMaxExp];
            const uint16_t* wgu[kPfgMaxExp];
            const uint16_t* wdn[kPfgMaxExp];
            for (int q = i; q < i1; ++q) {
                counts[q - i] = cnt(ex[q]);
                wgu[q - i] = s.gu + static_cast<size_t>(q) * 1024 * 2048;
                wdn[q - i] = s.dn + static_cast<size_t>(q) * 2048 * 512;
            }
            PfgGroup gg, gd;
            pfg_build_group(gg, i1 - i, counts, wgu, 64);
            pfg_build_group(gd, i1 - i, counts, wdn, 64);
            launch_pfg_gate_up(gg, w.mixed_bf16, w.row_tok + r0, w.mid, stream_compute_);
            launch_pfg_down(gd, w.mid, w.parts + static_cast<size_t>(r0) * kHidden, stream_compute_);
            i = i1;
        }
        const char* stg_flags = dense3 ? p.rec[gseq % p.read_ahead].staged
                                       : (p.staged.size() > static_cast<size_t>(g) ? p.staged[g].data() : nullptr);
        const uint8_t* stg_base = dense3 ? p.stg[gseq % p.read_ahead].stage : p.stg[g % kPfmRing].stage;
        if (p.warm_x > 0 && stg_flags && p.capture_last) {
            for (int j = 0; j < n; ++j) {
                const int e = ex[j];
                if (!admit_flag[e] || !stg_flags[j]) continue;
                const int gid = layer * kNumExperts + e;
                if (peer_owns(gid)) continue;   // the second card keeps it: an expert is never in two places
                const auto& ent = model_.expert_table[gid];
                cache_.admit_swap(gid, pf_seed_scale() * static_cast<float>(cnt(e)) / static_cast<float>(T),
                                  stg_base + static_cast<size_t>(j) * p.stage_stride, static_cast<size_t>(ent.dn_offset) + ent.dn_bytes, stream_compute_);
            }
        }
        cudaEventRecord(s.ev_done, stream_compute_);
        if (dense3) {
            cudaEventRecord(p.stg[gseq % p.read_ahead].ev_free, stream_compute_);
            const int total = kNumLayers * PrefillV2::kDenseGroups;
            if (p.v3_next_copy < total) pfv3_issue_copy(p.v3_next_copy++);
            if (p.v3_next_dec < total) pfv3_issue_dec(p.v3_next_dec++);
        } else if (p.next_decode < ng) pfv2_issue_decode(layer, p.next_decode++);
    }
    if (p.rows_on) {
        if (!p.rows_fut.get()) { err = p.rows_err.empty() ? "prefill rows: the second card's work could not be queued" : p.rows_err; return false; }
        cudaStreamWaitEvent(stream_compute_, peer_rows_.m_ev_rows, 0);   // the combine reads the returned rows
    }
    if (p.err) {
        p.err = false;
        err = p.file_err.empty() ? std::string("prefill: expert location unavailable (needs pinned/pool RAM copies)") : "prefill: " + p.file_err;
        p.file_err.clear();
        return false;
    }
    return true;
}

// After the prefill (workspace released): make the experts the LAST tokens were routed to resident, so the first decode
// steps do not start from a cold cache. Missing ones are admitted through the normal host path (free slots first, then the
// lowest-frequency victims); at most kWarmPerLayer per layer, most recent token first.
void BFuzedEngine::pfv2_warm_last() {
    if (!pfv2_ || !pfv2_->warm_enabled_after) return;
    auto& p = *pfv2_;
    if (!p.have_last) return;
    const int nt = p.n_tokens;
    const int kWarmPerLayer = std::clamp(nt / 512, 1, 48);
    int total = 0;
    std::string err;
    for (int L = 0; L < kNumLayers; ++L) {
        const int32_t* ids = p.h_last + static_cast<size_t>(L) * PrefillV2::kLastTok * kTopK;
        int added = 0;
        for (int t = p.last_k - 1; t >= 0 && added < kWarmPerLayer; --t) {
            for (int k = 0; k < kTopK && added < kWarmPerLayer; ++k) {
                const int e = ids[t * kTopK + k];
                if (e < 0 || e >= kNumExperts) continue;
                if (cache_.peek_slot_base(L * kNumExperts + e) || peer_owns(L * kNumExperts + e)) continue;
                const uint8_t *gu = nullptr, *dn = nullptr;
                bool miss = false;
                if (!cache_.ensure_expert(L, e, stream_dma_, gu, dn, miss, err)) return;
                ++added;
                ++total;
            }
        }
    }
    // Phase C: fill the remaining EMPTY slots (the returned workspace) with the experts most used by the prompt
    int total_c = 0;
    {
        const int budget = std::min(cache_.empty_slots(), std::clamp(nt / 8, 0, 1536));
        std::vector<std::pair<int, int>> cand;   // (score, gid): prompt-wide use + use in the most recent chunk (closest to decode)
        const float wl = std::min(1.0f, static_cast<float>(p.last_chunk_tokens) / 4096.0f);
        for (int g = 0; g < kNumLayers * kNumExperts; ++g) {
            if (p.cnt_total[g] <= 0 || cache_.peek_slot_base(g) || peer_owns(g)) continue;
            const float sc = static_cast<float>(p.cnt_total[g]) / static_cast<float>(std::max(1, nt)) +
                             wl * static_cast<float>(p.cnt_last[g]) / static_cast<float>(std::max(1, p.last_chunk_tokens)) +
                             (p.recent_w > 0 ? 2.0f * static_cast<float>(p.cnt_recent[g]) / static_cast<float>(p.recent_w) : 0.0f);
            cand.push_back({static_cast<int>(sc * 1.0e6f), g});
        }
        if (budget > 0 && !cand.empty()) {
            const size_t k = std::min<size_t>(static_cast<size_t>(budget), cand.size());
            std::partial_sort(cand.begin(), cand.begin() + static_cast<long>(k), cand.end(),
                              [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                              });
            std::vector<int> pick;
            for (size_t i = 0; i < k; ++i) pick.push_back(cand[i].second);
            std::sort(pick.begin(), pick.end());   // layer order keeps the per-layer epochs of the cache intact
            for (int g : pick) {
                const uint8_t *gu = nullptr, *dn = nullptr;
                bool miss = false;
                if (!cache_.ensure_expert(g / kNumExperts, g % kNumExperts, stream_dma_, gu, dn, miss, err)) break;
                ++total_c;
            }
        }
    }
    cudaStreamSynchronize(stream_dma_);
    p.have_last = false;
}

}  // namespace bfuzed
