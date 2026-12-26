// Routed experts for T = 1..64 rows via Tensor Core mma.sync.aligned.m16n8k16 (Swap-AB)
// unified over CodecTileLoader<C> (weights/codec_tiles.cuh). A window of more than 8 rows runs in 8-row tiles: each group of the plan
// computes one tile (ExpertGroup::tile), its rows in the 8 MMA columns as in a window of 8 rows, so every row is bitwise the row alone.
//
// One gate/up launch and one down launch per phase (programmatic dependent launch between them), for any T in 1..8.
// Every unique expert's pages are read and decoded once via CodecTileLoader<C>; all 8 batch slots run through the exact
// same MMA arithmetic path (active row t in column t, inactive columns zero-padded, fixed ascending warp reduction), so
// I1 bitwise invariance across T = 1..8 and arbitrary group masks is guaranteed by construction.
#include "window/expert_window.hpp"
#include "window/expert_mma.cuh"
#include "window/expert_q.cuh"
// The EXL3 kernels split the activations into an fp16 hi and lo part (X2_USE_LO = 1, closer to an fp32 input).
#undef X2_USE_LO
#define X2_USE_LO 1
#include "window/x2_exl3.cuh"   // the EXL3 routed-expert kernels (namespace x2): the codec-5 mode-3 roles
#include "window/pdl_mask.hpp"
#include "per_device.hpp"
#include "memory/vram_budget.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace {
namespace wexp {
// Default 1-pass BF16 activations (SplitBf16x2 = false). Kept as a template parameter so it can be flipped to true if ever required.
constexpr bool kSplitBf16x2 = false;

struct GpuInfo {
    int sms = 0;
    bool pdl = false;
    GpuInfo() {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        pdl = major >= 9;
    }
};
const GpuInfo& gpu() {   // of the current device: the peer card runs these launchers too
    static PerDevice<GpuInfo> g;
    return g.get([](int) { return GpuInfo(); });
}

inline uint16_t* mid_hi_ptr(float* expert_mid) { return reinterpret_cast<uint16_t*>(expert_mid); }
// The lo plane (SplitBf16x2 only) follows the hi plane of the window's rows (expert_mid holds rows x 8 x 512 floats = both planes).
inline uint16_t* mid_lo_ptr(float* expert_mid, int T) {
    return reinterpret_cast<uint16_t*>(expert_mid) + static_cast<size_t>(T > kWinMaxT ? T : kWinMaxT) * 8u * 512u;
}

// Kernel argument lists shared by every codec's gate/up and down kernels.
using GuKernel = void (*)(const ExpertGroup*, const int32_t*, int, int, const float*, uint16_t*, uint16_t*);
using DnKernel = void (*)(const ExpertGroup*, const int32_t*, int, int, float*, const uint16_t*, const uint16_t*);

template <bool SplitBf16x2>
void launch_gu(GuKernel kernel, const ExpertGroups& g, int phase, const float* mixed, int T, cudaStream_t s, bool early) {
    float* const mid = window_scratch_current().expert_mid;
    uint16_t* const m_hi = mid_hi_ptr(mid);
    uint16_t* const m_lo = SplitBf16x2 ? mid_lo_ptr(mid, T) : nullptr;
    // Phase 1 holds both installed misses (<= 8) and RAM in-place bypassed misses, up to T * 8 total groups (one per expert and 8-row tile).
    // A window of more than 8 rows: the kernels loop over their (group, tile) items on two waves of resident CTAs (the items past the
    // plan's groups cost nothing; schedule only, every item's arithmetic is a narrow CTA's).
    const int max_groups = T * 8;
    int grid = max_groups * static_cast<int>(expmma::kGuTiles);
    if (T > kWinMaxT) grid = std::min(grid, 2 * expmma::kGuMinBlocks * gpu().sms);
    if (!early || !gpu().pdl) {
        kernel<<<grid, expmma::kGuThreads, 0, s>>>(g.groups, g.n_groups, phase, T, mixed, m_hi, m_lo);
        return;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(expmma::kGuThreads);
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel,
                       static_cast<const ExpertGroup*>(g.groups), static_cast<const int32_t*>(g.n_groups),
                       phase, T, static_cast<const float*>(mixed), m_hi, m_lo);
}

template <bool SplitBf16x2>
void launch_dn(DnKernel kernel, const ExpertGroups& g, int phase, float* parts, int T, cudaStream_t s) {
    float* const mid = window_scratch_current().expert_mid;
    const uint16_t* const m_hi = mid_hi_ptr(mid);
    const uint16_t* const m_lo = SplitBf16x2 ? mid_lo_ptr(mid, T) : nullptr;
    const int max_groups = T * 8;
    int grid = max_groups * static_cast<int>(expmma::kDnTiles);
    if (T > kWinMaxT) grid = std::min(grid, 2 * expmma::kDnMinBlocks * gpu().sms);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(expmma::kDnThreads);
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = gpu().pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel,
                       static_cast<const ExpertGroup*>(g.groups), static_cast<const int32_t*>(g.n_groups),
                       phase, T, parts, m_hi, m_lo);
}

// ---- EXL3 (mode-3 role blobs): the chain of window/x2_exl3.cuh. One call = gate/up + SwiGLU + down for every group of the phase, the K of each
// role read from its blob header; a role that is not EXL3 (a lossless mode-2 role of a Mix file) is skipped here and computed by the codec-5 kernels.
static_assert(sizeof(ExpertGroup) == sizeof(x2::GroupIn) && offsetof(ExpertGroup, gu) == offsetof(x2::GroupIn, gu) &&
                  offsetof(ExpertGroup, dn) == offsetof(x2::GroupIn, dn) && offsetof(ExpertGroup, row_mask) == offsetof(x2::GroupIn, row_mask) &&
                  offsetof(ExpertGroup, phase) == offsetof(x2::GroupIn, phase) && offsetof(ExpertGroup, slot_k) == offsetof(x2::GroupIn, slot_k) &&
                  offsetof(ExpertGroup, tile) == offsetof(x2::GroupIn, tile),
              "ExpertGroup and x2::GroupIn must have the same layout");
static_assert(x2::kMaxRowsWide == kPoolMaxRows, "the EXL3 chain takes the planner's window rows");
static_assert(x2::kChunkBytes == kMoeX2ChunkBytes, "the VRAM plan's EXL3 chunk (memory/vram_budget.hpp) is the workspace's");
constexpr unsigned kX2AllK = ((1u << (x2::kMaxK + 1)) - 1u) & ~((1u << x2::kMinK) - 1u);   // bits kMinK..kMaxK

void launch_exl3(const ExpertGroups& g, int phase, const float* mixed, float* parts, int T, cudaStream_t s, bool mix) {
    const WindowScratch& ws = window_scratch_current();
    if (!ws.x2_ws[0]) {
        std::fprintf(stderr, "win_experts: the window scratch has no EXL3 workspace\n");
        std::abort();
    }
    x2::Params pr;
    pr.pdl = gpu().pdl;
    // A Mix file: an expert whose down role is lossless gets its SwiGLU output as BF16 in expert_mid (hi plane) for the codec-5 down kernel; an expert
    // whose gate/up role is lossless is read from there. A pure EXL3 file never needs the plane.
    pr.mid_hi = mix ? mid_hi_ptr(ws.expert_mid) : nullptr;
    // one workspace for both phases (they own disjoint entries), chunked by 8-row tile: x2_ws[0] holds win_experts_x2_workspace_bytes(rows)
    const x2::Ws w = x2::workspace_ptrs(ws.x2_ws[0]);
    const cudaError_t e = x2::routed_experts_groups(reinterpret_cast<const x2::GroupIn*>(g.groups), g.n_groups, phase, T, mixed, parts, w, kX2AllK,
                                                    kX2AllK, pr, s);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "win_experts: EXL3 launch failed: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}

void check_T(int T) {
    if (T < 1 || T > kPoolMaxRows) {
        std::fprintf(stderr, "win_experts: T must be 1..%d (got %d)\n", kPoolMaxRows, T);
        std::abort();
    }
}

// Gate/up half of the codec-5 kernels (mode 1 / mode 2 roles; they skip mode-3 roles).
void dispatch_gu(const ExpertGroups& groups, int phase, const float* mixed, int T, cudaStream_t s, bool early) {
    check_T(T);
    switch (static_cast<ExpertCodec>(groups.codec)) {
        case ExpertCodec::Dict3B:
            launch_gu<kSplitBf16x2>(T > kWinMaxT ? expmma::gu_mma_kernel<TileCodec::Dict3B, kSplitBf16x2, true>
                                                 : expmma::gu_mma_kernel<TileCodec::Dict3B, kSplitBf16x2>,
                                    groups, phase, mixed, T, s, early);
            break;
        case ExpertCodec::BFuzedQ:
        case ExpertCodec::BFuzedExl3Mix:
            launch_gu<false>(T > kWinMaxT ? expq::gu_q_kernel<true> : expq::gu_q_kernel<false>, groups, phase, mixed, T, s, early);
            break;
        default:
            std::fprintf(stderr, "win_experts: unsupported ExpertCodec %u\n", static_cast<unsigned>(groups.codec));
            std::abort();
    }
}

void dispatch_dn(const ExpertGroups& groups, int phase, float* parts, int T, cudaStream_t s) {
    check_T(T);
    switch (static_cast<ExpertCodec>(groups.codec)) {
        case ExpertCodec::Dict3B:
            launch_dn<kSplitBf16x2>(T > kWinMaxT ? expmma::dn_mma_kernel<TileCodec::Dict3B, kSplitBf16x2, true>
                                                 : expmma::dn_mma_kernel<TileCodec::Dict3B, kSplitBf16x2>,
                                    groups, phase, parts, T, s);
            break;
        case ExpertCodec::BFuzedQ:
        case ExpertCodec::BFuzedExl3Mix:
            launch_dn<false>(T > kWinMaxT ? expq::dn_q_kernel<true> : expq::dn_q_kernel<false>, groups, phase, parts, T, s);
            break;
        default:
            std::fprintf(stderr, "win_experts: unsupported ExpertCodec %u\n", static_cast<unsigned>(groups.codec));
            std::abort();
    }
}

// The whole routed-expert step of one phase, per codec:
//   Dict3B, BFuzedQ    gate/up kernel -> down kernel
//   BFuzedExl3         the EXL3 chain
//   BFuzedExl3Mix      codec-5 gate/up (lossless gate/up roles) -> EXL3 chain -> codec-5 down (lossless down roles); the chain reads / writes the
//                      BF16 SwiGLU plane in expert_mid for an expert that mixes a lossless and an EXL3 role.
void dispatch_all(const ExpertGroups& groups, int phase, const float* mixed, float* parts, int T, cudaStream_t s, bool early, uint32_t roles = 0u) {
    const ExpertCodec c = static_cast<ExpertCodec>(groups.codec);
    if (c == ExpertCodec::BFuzedExl3) {
        check_T(T);
        launch_exl3(groups, phase, mixed, parts, T, s, false);
        return;
    }
    if (c == ExpertCodec::BFuzedExl3Mix) {
        const bool all = roles == 0u;   // role blobs of the layer unknown: every family
        if (all || (roles & kExpertRoleGuCoded)) dispatch_gu(groups, phase, mixed, T, s, early);
        if (all || (roles & (kExpertRoleGuExl3 | kExpertRoleDnExl3))) launch_exl3(groups, phase, mixed, parts, T, s, true);
        if (all || (roles & kExpertRoleDnCoded)) dispatch_dn(groups, phase, parts, T, s);
        return;
    }
    dispatch_gu(groups, phase, mixed, T, s, early);
    dispatch_dn(groups, phase, parts, T, s);
}

}  // namespace wexp
}  // namespace

void win_experts(const ExpertGroups& groups, int phase, const float* mixed, float* parts, int T, cudaStream_t s) {
    wexp::dispatch_all(groups, phase, mixed, parts, T, s, false);
}

void win_experts_after_plan(const ExpertGroups& groups, const float* mixed, float* parts, int T, cudaStream_t s) {
    wexp::dispatch_all(groups, 0, mixed, parts, T, s, true);
}

void win_experts_layer(const ExpertGroups& groups, uint32_t roles, int phase, const float* mixed, float* parts, int T, cudaStream_t s) {
    wexp::dispatch_all(groups, phase, mixed, parts, T, s, false, roles);
}

void win_experts_layer_after_plan(const ExpertGroups& groups, uint32_t roles, const float* mixed, float* parts, int T, cudaStream_t s) {
    wexp::dispatch_all(groups, 0, mixed, parts, T, s, true, roles);
}

size_t win_experts_x2_workspace_bytes() { return x2::workspace_bytes(); }
size_t win_experts_x2_workspace_bytes(int max_rows) { return x2::workspace_bytes_rows(max_rows < 1 ? 1 : max_rows); }

}  // namespace bfuzed
