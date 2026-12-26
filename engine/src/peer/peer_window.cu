// The ring kernels: publish and combine on the main card, ingest and scatter on the peer card (protocol in peer_ring.hpp / peer_window.hpp).
//
// Rules every kernel here follows:
//  * a thread issues all its loads of host-mapped memory before it uses the first one (one PCIe round trip per batch), as 16-byte vectors;
//  * ring payload read on the consuming side bypasses the caches (ring memory is rewritten every layer);
//  * the doorbell and the done word are stored only after a system-scope fence, once the payload has landed, and are followed by another fence;
//  * every wait is bounded.
#include "peer/peer_window.hpp"

#include <cstdio>
#include <cstdlib>

#include "peer/peer_device.cuh"

namespace bfuzed::peer {
namespace {
constexpr int kPubBlocks = 4;
constexpr int kPubThreads = 256;
constexpr int kRowVecs = kPeerRowFloats / 4;   // float4 per row

// Progress words live in the block between the header and the rows; the device keeps only the header pointer.
__device__ __forceinline__ volatile uint32_t* progress_words(const PeerLink& link) {
    return reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(link.hdr) + (kRingOffProgress - kRingOffHeader));
}

// ---------------------------------------------------------------------------------------------------------------------
// main card: publish
// ---------------------------------------------------------------------------------------------------------------------
__global__ void publish_kernel(PeerLink link, PeerCtl* ctl, int layer, const float* mixed, int T, const PeerGroupDesc* groups,
                               const int32_t* n_groups, const uint8_t* peer_mask) {
    int n = n_groups[0];
    if (n > kPeerMaxGroups) n = kPeerMaxGroups;
    volatile PeerCtl* vctl = ctl;
    if (n <= 0) {   // nothing for the peer: no ring is consumed and this layer's combine will not wait
        if (blockIdx.x == 0 && threadIdx.x == 0 && layer >= 0 && layer < kPeerMaxLayers) vctl->layer_ring[layer] = 0;
        return;
    }
    const uint32_t ring = next_ring(vctl->ring);   // every block reads it before any block arrives

    // rows: whole float4 units spread over all threads of all blocks, every load before the first store
    {
        const int total = T * kRowVecs;
        const int first = blockIdx.x * kPubThreads + threadIdx.x;
        constexpr int kStep = kPubBlocks * kPubThreads;
        float4 v[(kPeerMaxRows * kRowVecs + kStep - 1) / kStep];
        const float4* src = reinterpret_cast<const float4*>(mixed);
        float4* dst = reinterpret_cast<float4*>(link.x);
#pragma unroll
        for (int j = 0; j < (kPeerMaxRows * kRowVecs + kStep - 1) / kStep; ++j) {
            const int i = first + j * kStep;
            if (i < total) v[j] = src[i];
        }
#pragma unroll
        for (int j = 0; j < (kPeerMaxRows * kRowVecs + kStep - 1) / kStep; ++j) {
            const int i = first + j * kStep;
            if (i < total) dst[i] = v[j];
        }
    }

    if (blockIdx.x == 0) {
        PeerRingHdr* h = link.hdr;
        const int tid = threadIdx.x;
        uint4 d{};
        if (tid < n) d = reinterpret_cast<const uint4*>(groups)[tid];
        uint2 m{};
        if (tid == 0) {
            uint32_t lo = 0, hi = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lo |= static_cast<uint32_t>(peer_mask[i]) << (8 * i);
                hi |= static_cast<uint32_t>(peer_mask[4 + i]) << (8 * i);
            }
            m.x = lo;
            m.y = hi;
        }
        if (tid < n) reinterpret_cast<uint4*>(h->groups)[tid] = d;
        if (tid == 0) {
            *reinterpret_cast<volatile uint32_t*>(&h->ring) = ring;
            *reinterpret_cast<volatile uint32_t*>(&h->T) = static_cast<uint32_t>(T);
            *reinterpret_cast<volatile uint32_t*>(&h->n_groups) = static_cast<uint32_t>(n);
            *reinterpret_cast<uint2*>(h->peer_mask) = m;
        }
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t arrived = atomicAdd(&ctl->arrive, 1u) + 1u;
        if (arrived == kPubBlocks) {   // the last block rings the bell; no block waits for another
            vctl->arrive = 0;
            vctl->ring = ring;
            if (layer >= 0 && layer < kPeerMaxLayers) vctl->layer_ring[layer] = ring;
            __threadfence_system();
            *link.seq = ring;
            __threadfence_system();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// peer card: ingest
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kIngestThreads = 1024;

// T (rows of the window) is the size of the graph that runs this kernel, so the rows, all 64 descriptors and the mask are requested together with
// the header: ONE bus round trip for the whole batch. Only if the header names more rows than the graph was built for (a correct publisher never
// does) the missing rows are fetched in a second pass; fewer rows leave harmless extra rows, which the expert kernel masks by the header's T.
// The 16-byte header is read by ONE thread and handed to the block through shared memory: when all 1024 threads read the same sector with a
// non-caching load, the 32 warps' identical system reads are served one after the other.
__global__ void __launch_bounds__(kIngestThreads) ingest_kernel(PeerExec ex, int graph_T) {
    const int tid = threadIdx.x;
    constexpr int kSteps = (kPeerMaxRows * kRowVecs + kIngestThreads - 1) / kIngestThreads;
    const int gT = graph_T < 1 ? 1 : (graph_T > kPeerMaxRows ? kPeerMaxRows : graph_T);
    const int gtotal = gT * kRowVecs;
    const float4* src = reinterpret_cast<const float4*>(ex.link.x);
    __shared__ uint4 s_head;

    // every load of host-mapped memory before the first use
    float4 v[kSteps];
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
        const int i = tid + j * kIngestThreads;
        if (i < gtotal) v[j] = __ldcv(src + i);
    }
    uint4 raw{};
    if (tid < kPeerMaxGroups) raw = __ldcv(reinterpret_cast<const uint4*>(&ex.link.hdr->groups[tid]));
    uint2 mask{};
    uint4 head{};
    if (tid == 0) {
        head = __ldcv(reinterpret_cast<const uint4*>(ex.link.hdr));
        mask = __ldcv(reinterpret_cast<const uint2*>(ex.link.hdr->peer_mask));
        s_head = head;
    }
    __syncthreads();
    head = s_head;

    const uint32_t ring = head.x;
    const uint32_t T = head.y > kPeerMaxRows ? kPeerMaxRows : head.y;
    const uint32_t n = head.z > kPeerMaxGroups ? kPeerMaxGroups : head.z;

    // rows into this card's own buffer
    {
        float4* dst = reinterpret_cast<float4*>(ex.x);
#pragma unroll
        for (int j = 0; j < kSteps; ++j) {
            const int i = tid + j * kIngestThreads;
            if (i < gtotal) dst[i] = v[j];
        }
        const int total = static_cast<int>(T) * kRowVecs;   // rare: the header names more rows than the graph was built for
        for (int i = gtotal + tid; i < total; i += kIngestThreads) dst[i] = __ldcv(src + i);
    }
    if (tid < static_cast<int>(n)) {
        PeerGroupDesc d;
        d.slot = static_cast<int32_t>(raw.x);
        d.row_mask = raw.y;
        const uint32_t lo = raw.z, hi = raw.w;
        ExpertGroup g{};
        for (int i = 0; i < 4; ++i) {
            g.slot_k[i] = static_cast<uint8_t>(lo >> (8 * i));
            g.slot_k[4 + i] = static_cast<uint8_t>(hi >> (8 * i));
        }
        g.codec = ex.codec;
        g.phase = 0;
        g.tile = 0;
        if (d.slot >= 0 && d.slot < ex.n_slots) {
            const size_t base = static_cast<size_t>(d.slot) * ex.stride;
            g.gu = ex.arena + base + ex.slot_gu_off[d.slot];
            g.dn = ex.arena + base + ex.slot_dn_off[d.slot];
            g.row_mask = static_cast<uint8_t>(d.row_mask & ((1u << T) - 1u));
        } else {   // outside the arena: skipped by the expert kernel, counted
            g.gu = nullptr;
            g.dn = nullptr;
            g.row_mask = 0;
            atomicAdd(&ex.cur->bad_slots, 1u);
        }
        ex.groups[tid] = g;
    }
    __syncthreads();
    if (tid == 0) {
        // plain stores into this card's own memory (the next kernel of the graph reads them); the one system-scope store, to the host-visible
        // progress word, goes last so no other store queues behind it
        *reinterpret_cast<uint2*>(ex.cur->peer_mask) = mask;
        ex.cur->ring = ring;
        ex.cur->T = T;
        ex.n_groups[0] = static_cast<int32_t>(n);
        ex.n_groups[1] = 0;
        progress_words(ex.link)[0] = ring;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// peer card: scatter
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kScatterThreads = 256;

__global__ void scatter_kernel(PeerExec ex) {
    const int b = blockIdx.x;   // result row b = t * 8 + k
    const int t = b >> 3, k = b & 7;
    const uint32_t ring = ex.cur->ring;
    uint32_t entries = 0;
    uint32_t mask_t = 0, mask_0 = 0;
    for (int i = 0; i < 8; ++i) {
        const uint32_t m = ex.cur->peer_mask[i];
        entries += __popc(m);
        if (i == t) mask_t = m;
        if (i == 0) mask_0 = m;
    }
    const bool mine = ((mask_t >> k) & 1u) != 0;
    if (b == 0 && threadIdx.x == 0) progress_words(ex.link)[1] = ring;
    if (!mine && b != 0) return;   // only blocks with a row to move pay for the system fences

    if (mine) {
        constexpr int kSteps = kRowVecs / kScatterThreads;
        float4 v[kSteps];
        const float4* src = reinterpret_cast<const float4*>(ex.parts) + static_cast<size_t>(b) * kRowVecs;
        float4* dst = reinterpret_cast<float4*>(ex.link.rows) + static_cast<size_t>(b) * kRowVecs;
#pragma unroll
        for (int j = 0; j < kSteps; ++j) v[j] = src[threadIdx.x + j * kScatterThreads];
#pragma unroll
        for (int j = 0; j < kSteps; ++j) dst[threadIdx.x + j * kScatterThreads] = v[j];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t arrived = atomicAdd(ex.arrive, 1u) + 1u;
        const uint32_t participants = entries + ((mask_0 & 1u) ? 0u : 1u);   // block 0 always takes part
        volatile uint32_t* diag = ex.cur->diag;
        diag[0] = arrived;
        diag[1] = participants;
        diag[2] = entries;
        diag[3] = ring;
        if (arrived == participants) {   // the last participant answers
            ex.cur->done_ring = ring;
            *reinterpret_cast<volatile unsigned int*>(ex.arrive) = 0;
            __threadfence_system();
            *ex.link.done = ring;
            __threadfence_system();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// main card: combine
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float sigmoid_of(float x) { return 1.0f / (1.0f + __expf(-x)); }

__global__ void combine_peer_kernel(const float* __restrict__ parts, const float* __restrict__ weights, const float* __restrict__ sh_out,
                                    const float* __restrict__ sh_gate, const float* __restrict__ inject, float* __restrict__ R, PeerLink link,
                                    PeerCtl* ctl, int layer, const uint8_t* peer_mask, unsigned long long wait_ns) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pm = peer_mask[t];

    if (pm != 0) {   // rows without peer slots never wait
        __shared__ int s_give_up;
        if (threadIdx.x == 0) {
            int give_up = 0;
            const uint32_t ring = (layer >= 0 && layer < kPeerMaxLayers) ? reinterpret_cast<const volatile PeerCtl*>(ctl)->layer_ring[layer] : 0u;
            if (ring != 0) {
                uint32_t seen = 0;
                if (dev::wait_for_done(link.done, ring, wait_ns, seen)) {
                    dev::note_give_up(ctl, kPeerFailTimeout, static_cast<uint32_t>(layer), ring, seen);
                    give_up = 1;
                } else if (seen == kPeerRelease) {
                    dev::note_give_up(ctl, kPeerFailReleased, static_cast<uint32_t>(layer), ring, seen);
                    give_up = 1;
                }
            } else {   // a peer slot for a layer that published nothing: the plan and the publish disagree
                dev::note_give_up(ctl, kPeerFailNoRing, static_cast<uint32_t>(layer), 0, pm);
                give_up = 1;
            }
            s_give_up = give_up;
        }
        __threadfence_system();
        __syncthreads();
        if (s_give_up) return;   // the row's R stays untouched
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start streaming its weights now
#endif

    const int n_embd = kPeerRowFloats;
    parts += static_cast<size_t>(t) * kPeerSlotsPerRow * n_embd;
    weights += static_cast<size_t>(t) * kPeerSlotsPerRow;
    sh_out += static_cast<size_t>(t) * n_embd;
    sh_gate += t;
    inject += static_cast<size_t>(t) * 8;
    R += static_cast<size_t>(t) * kHcDim;
    const float* ring_rows = link.rows + static_cast<size_t>(t) * kPeerSlotsPerRow * n_embd;

    float p[kPeerSlotsPerRow];
#pragma unroll
    for (int k = 0; k < kPeerSlotsPerRow; ++k) {   // every load before the first use
        p[k] = ((pm >> k) & 1u) ? __ldcv(ring_rows + k * n_embd + d) : parts[k * n_embd + d];
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kPeerSlotsPerRow; ++k) {
        acc = fmaf(p[k], weights[k], acc);
    }
    const float bo = fmaf(sh_out[d], sigmoid_of(sh_gate[0]), acc);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float w = 2.0f * sigmoid_of(inject[c] * 0.25f);
        R[c * n_embd + d] += bo * w;
    }
}

}  // namespace

void launch_peer_publish(const PeerLink& link, PeerCtl* ctl, int layer, const float* mixed, int T, const PeerGroupDesc* groups,
                         const int32_t* n_groups, const uint8_t* peer_mask, cudaStream_t stream) {
    publish_kernel<<<kPubBlocks, kPubThreads, 0, stream>>>(link, ctl, layer, mixed, T, groups, n_groups, peer_mask);
}

void launch_peer_ingest(const PeerExec& exec, int T, cudaStream_t stream) { ingest_kernel<<<1, kIngestThreads, 0, stream>>>(exec, T); }

void launch_peer_scatter(const PeerExec& exec, cudaStream_t stream) {
    scatter_kernel<<<kPeerMaxEntries, kScatterThreads, 0, stream>>>(exec);
}

void win_combine_peer(const float* parts, const float* top_w, const float* sh_out, const float* sh_router, const float* inject, float* R, int T,
                      const PeerLink& link, PeerCtl* ctl, int layer, const uint8_t* peer_mask, unsigned long long wait_ns, cudaStream_t stream) {
    if (T < 1 || T > kWinMaxT) {
        std::fprintf(stderr, "win_combine_peer: T must be 1..8 (got %d)\n", T);
        std::abort();
    }
    combine_peer_kernel<<<dim3((kPeerRowFloats + 255) / 256, T), 256, 0, stream>>>(parts, top_w, sh_out, sh_router, inject, R, link, ctl, layer,
                                                                                    peer_mask, wait_ns);
}

bool preload_peer_kernels(std::string& err) {
    const void* kernels[] = {reinterpret_cast<const void*>(&publish_kernel), reinterpret_cast<const void*>(&ingest_kernel),
                             reinterpret_cast<const void*>(&scatter_kernel), reinterpret_cast<const void*>(&combine_peer_kernel)};
    for (const void* k : kernels) {
        cudaFuncAttributes a{};
        const cudaError_t e = cudaFuncGetAttributes(&a, k);
        if (e != cudaSuccess) {
            err = std::string("peer kernel load: ") + cudaGetErrorString(e);
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

}  // namespace bfuzed::peer
