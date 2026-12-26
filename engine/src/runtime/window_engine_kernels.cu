// Gather / PLE-wait / advance of the window cycle (see window_engine_kernels.hpp).
#include "runtime/window_engine_kernels.hpp"

#include <cstdio>

namespace bfuzed {
namespace {
constexpr int kWenVocab = 248320;
constexpr int kWenHidden = 2048;
constexpr int kWenStreams = 4;
constexpr unsigned long long kPleWaitTimeoutNs = 1500ull * 1000ull * 1000ull;   // well under the WDDM 2 s TDR

__device__ __forceinline__ int32_t wen_ld(const int32_t* p) { return *reinterpret_cast<const volatile int32_t*>(p); }
__device__ __forceinline__ void wen_st(int32_t* p, int32_t v) { *reinterpret_cast<volatile int32_t*>(p) = v; }
__device__ __forceinline__ unsigned long long wen_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Embedding broadcast, bit-identical to the reference decode kernels (bf16 -> fp32 into every hyper-connection stream), the token id from device memory.
__global__ void __launch_bounds__(256) wen_gather_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ anchor,
                                                         const int32_t* __restrict__ draft, const float* __restrict__ conf, int T,
                                                         float* __restrict__ R,
                                                         WenCtl* __restrict__ ctl, WenWindowRec* __restrict__ rec,
                                                         int32_t* __restrict__ status, const float* __restrict__ c_miss_src,
                                                         const float* __restrict__ c_file_src) {
    const int row = blockIdx.y;
    int tok = wen_ld(row == 0 ? anchor : draft + (row - 1));
    if (tok < 0 || tok >= kWenVocab) {
        if (blockIdx.x == 0 && threadIdx.x == 0) wen_st(status, 2);
        tok = 0;
    }
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = __uint_as_float(static_cast<uint32_t>(table[static_cast<size_t>(tok) * kWenHidden + i]) << 16);
    float* r = R + static_cast<size_t>(row) * kWenStreams * kWenHidden;
#pragma unroll
    for (int c = 0; c < kWenStreams; ++c) r[c * kWenHidden + i] = v;
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->tok[row] = tok;
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 2) {
        float p = 1.0f;
        ctl->rowp[0] = 1.0f;
        for (int t = 1; t < 8; ++t) {
            if (t < T && conf) {
                const float c = *reinterpret_cast<const volatile float*>(conf + (t - 1));
                p *= fminf(fmaxf(c, 0.0f), 1.0f);
            }
            ctl->rowp[t] = p;
        }
    }
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 3) {   // dead_from state of this window (right next to rowp)
        ctl->dead_from = T;
#pragma unroll
        for (int r = 0; r < 8; ++r) ctl->cum_marg_misses[r] = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) ctl->cum_file_misses[r] = 0;
        if (c_miss_src) ctl->c_miss_us = *reinterpret_cast<const volatile float*>(c_miss_src);
        if (c_file_src) ctl->c_file_us = *reinterpret_cast<const volatile float*>(c_file_src);
    }
    if (blockIdx.x == 0 && row == 0 && threadIdx.x == 1) {
        const int32_t cycle = ctl->cycle + 1;
        ctl->cycle = cycle;
        ctl->pos0 = ctl->kv_len;
        rec->T = T;
        rec->prev0 = ctl->prev[0];
        rec->prev1 = ctl->prev[1];
        for (int t = 0; t < T; ++t) {
            const int32_t x = wen_ld(t == 0 ? anchor : draft + (t - 1));
            rec->tok[t] = (x < 0 || x >= kWenVocab) ? 0 : x;
        }
        ctl->t_pub = wen_timer();
        __threadfence_system();
        wen_st(&rec->cycle, cycle);
    }
}

__global__ void __launch_bounds__(256) wen_ple_wait_kernel(const WenCtl* __restrict__ ctl, const int32_t* __restrict__ flag,
                                                           const float* __restrict__ staging, float* __restrict__ ple_emb,
                                                           int32_t* __restrict__ status, WenPleStats* __restrict__ stats) {
    __shared__ int s_timeout;
    {   // L2 prefetch of the PLE projection weights (see WenCtl::pf_*): every thread issues its share of 128-byte lines
        const size_t tid = (static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total = static_cast<size_t>(gridDim.x) * gridDim.y * blockDim.x;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const char* base = static_cast<const char*>(ctl->pf_ptr[r]);
            const size_t bytes = ctl->pf_bytes[r];
            for (size_t off = tid * 128; off < bytes; off += total * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(base + off));
        }
    }
    if (threadIdx.x == 0) {
        s_timeout = 0;
        const int32_t target = ctl->cycle;
        const unsigned long long t0 = wen_timer();
        bool blocked = false;
        while (wen_ld(flag) < target) {
            blocked = true;
            __nanosleep(64);
            if (wen_timer() - t0 > kPleWaitTimeoutNs) { s_timeout = 1; break; }
        }
        if (stats && blockIdx.x == 0 && blockIdx.y == 0) {
            const unsigned long long t1 = wen_timer();
            const unsigned long long pub = ctl->t_pub;
            const int b = gridDim.y > 1 ? 1 : 0;
            const unsigned long long w = t1 - t0;
            stats->n[b] += 1;
            stats->blocked[b] += blocked ? 1 : 0;
            stats->wait_ns[b] += w;
            if (w > stats->wait_max_ns[b]) stats->wait_max_ns[b] = w;
            stats->lat_ns[b] += t1 > pub ? t1 - pub : 0;
            stats->lay0_ns[b] += t0 > pub ? t0 - pub : 0;
        }
        __threadfence_system();
        if (s_timeout) wen_st(status, 1);
    }
    __syncthreads();
    const size_t base = static_cast<size_t>(blockIdx.y) * kWenHidden;
    const int i = blockIdx.x * 256 + threadIdx.x;
    ple_emb[base + i] = s_timeout ? 0.0f : *reinterpret_cast<const volatile float*>(staging + base + i);
}

__global__ void wen_advance_kernel(WenCtl* __restrict__ ctl, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    int32_t p0 = ctl->prev[0], p1 = ctl->prev[1];
    for (int t = 0; t < n; ++t) { p0 = p1; p1 = ctl->tok[t]; }
    ctl->prev[0] = p0;
    ctl->prev[1] = p1;
    ctl->kv_len = ctl->pos0 + n;
}

}  // namespace

const int32_t* g_wen_dead_from = nullptr;

void launch_wen_gather(const uint16_t* embed_mapped, const int32_t* anchor, const int32_t* draft, const float* draft_conf, int T, float* R,
                       WenCtl* ctl, WenWindowRec* rec_mapped, int32_t* status_mapped, cudaStream_t s, const float* c_miss_src,
                       const float* c_file_src) {
    wen_gather_kernel<<<dim3(kWenHidden / 256, T), 256, 0, s>>>(embed_mapped, anchor, draft, draft_conf, T, R, ctl, rec_mapped, status_mapped,
                                                                c_miss_src, c_file_src);
}

void launch_wen_ple_wait(const WenCtl* ctl, const int32_t* flag_mapped, const float* staging_mapped, float* ple_emb, int T,
                         int32_t* status_mapped, WenPleStats* stats, cudaStream_t s) {
    wen_ple_wait_kernel<<<dim3(kWenHidden / 256, T), 256, 0, s>>>(ctl, flag_mapped, staging_mapped, ple_emb, status_mapped, stats);
}

void launch_wen_advance(WenCtl* ctl, const int32_t* n_keep, cudaStream_t s) {
    wen_advance_kernel<<<1, 1, 0, s>>>(ctl, n_keep);
}

}  // namespace bfuzed
