// The attention's preparation (models/muse/attention.hpp). A warp holds one head of one row: lane l the dims 4 l .. 4 l + 3, so dim i and its rotary partner i + 64 lie in lanes
// l and l + 16. For a row that enters the cache a head is one half of a unit of kv/kv_form.hpp.
#include "kv/kv_form.cuh"
#include "models/muse/kernels/attn_device.cuh"

#include "dense/operand.cuh"
#include "dense/product.hpp"

namespace bfuzed::muse {
namespace {
constexpr int kLane = kHeadDim / 32;                          // dims a lane holds
constexpr int kItems = kHeads + 2 * kKvHeads;                 // heads of a row: q, then k, then v
constexpr int kWarmKeys = 8192;                               // the latest keys of a conversation that a window's attention finds in the L2 cache,
constexpr int kWarmAll = 32768;                               // and of all of a window's conversations: 32 MB, the weights stream through the same cache
constexpr float kQFactor = kQScale / 11.313708498984761f;     // q's scale and the softmax's 1 / sqrt(128)

struct PrepArgs {
    const float *q, *k, *v;
    int64_t q_stride, k_stride, v_stride;
    const int32_t* pos;
    RopeTables rope;
    float* q_out;
    int rows;
    bool global, warm;
    KvRows kv;
    KvAhead ahead;
    uint32_t* dropped;
};
__device__ __forceinline__ LayerKv cache_of(const PrepArgs& a, int row) { return a.kv.table ? kv_at(a.kv.kv, a.kv.table->base[a.global][row]) : a.kv.kv; }

// The latest keys before the last row of each conversation, on their way into the L2 cache while the products ahead still run. They are older than the window. pos may still hold
// the positions of the window before: then the lines are those of that window, nearly the same.
__device__ __forceinline__ void warm_keys(const PrepArgs& a) {
    const int r = blockIdx.y;
    if (a.kv.table ? !a.kv.table->last[r] : r + 1 < a.rows) return;
    const int pos = a.pos[r], most = a.kv.table ? min(kWarmKeys, kWarmAll / max(a.kv.table->convs, 1)) : kWarmKeys;
    int lo = pos - (a.global ? most : min(most, kWindow - 1));
    if (lo < 0) lo = 0;
    const LayerKv kv = cache_of(a, r);
    // of a cell: the lines of 128 bytes that its keys touch, those of its values, and one for the sides, which mostly lie together; where the keys have none it is that of the values
    const int kb = 2 * kv_half_bytes(kv.form.k), vb = 2 * kv_half_bytes(kv.form.v), more = kv.k_stride % 128 ? 1 : 0, of_k = kb / 128 + more, halves = of_k + vb / 128 + more;
    const bool aside = kv_side_bytes(kv.form.k) == 0;
    const int lines = halves + (aside && kv_side_bytes(kv.form.v) == 0 ? 0 : 1), n = (pos - lo) * lines;
    for (int i = blockIdx.x * 128 + threadIdx.x; i < n; i += gridDim.x * 128) {
        const uint32_t cell = static_cast<uint32_t>(lo + i / lines) % static_cast<uint32_t>(kv.cells);
        const int line = i % lines;
        const bool side = line == halves, value = side ? aside : line >= of_k;
        const char* p = value ? static_cast<const char*>(kv.v) + cell * kv.v_stride : static_cast<const char*>(kv.k) + cell * kv.k_stride;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + (side ? kv.side(value) : value ? min((line - of_k) * 128, vb - 1) : min(line * 128, kb - 1))));
    }
}

__device__ __forceinline__ uint32_t bf16_of(float x) {        // to nearest, ties to even; NaN stays NaN
    const uint32_t u = __float_as_uint(x);
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? u >> 16 | 0x40u : (u + 0x7FFFu + (u >> 16 & 1u)) >> 16;
}
// The warp's half `head` of a unit in the forms with a scale for a run of values, a sixth, a seventh or a 127th of the run's largest magnitude; the codes are rounded against the scale as it is
// stored. Nvfp4 is the format Meta publishes for the model's global layers.
__device__ __forceinline__ void store_scaled(KvForm f, uint8_t* unit, uint8_t* side, int head, int lane, const float (&x)[kLane]) {
    const int lanes = (kv_nibbles(f) ? 1 << kv_nibble_bits(f) : kv_group(f)) / kLane, run = (head * 32 + lane) / lanes;                             // of a run of values with one scale
    uint8_t* const out = unit + head * kv_half_bytes(f);
    float top = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    for (int o = 1; o < lanes; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    const bool first = (lane & (lanes - 1)) == 0;
    uint32_t w = 0;
    if (kv_nibbles(f)) {
        const bool whole = f != KvForm::Nvfp4;                // whole numbers up to 7, or E2M1
        const float most = whole ? 7.0f : 6.0f;
        const uint32_t code = static_cast<uint32_t>(__nv_cvt_float_to_fp8(fmaxf(__fdiv_rn(top, most), 0.001953125f), __NV_SATFINITE, __NV_E4M3));             // at least the smallest one, 2^-9
        const float scale = kv_e4m3(code);
#pragma unroll
        for (int i = 0; i < kLane; ++i) {
            const float v = fminf(fmaxf(__fdiv_rn(x[i], scale), -most), most), a = fabsf(v);
            if (whole) { w |= (static_cast<uint32_t>(static_cast<int>(rintf(v))) & 15u) << (4 * i); continue; }
            const uint32_t m = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;                    // ties to even
            w |= (m | __float_as_uint(v) >> 31 << 3) << (4 * i);
        }
        *reinterpret_cast<uint16_t*>(out + lane * 2) = static_cast<uint16_t>(w);
        if (first) side[run] = static_cast<uint8_t>(code);
        return;
    }
    const __half h = __float2half_rn(__fdiv_rn(top, 127.0f));
    const uint32_t scale = max(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h)), 1u);                   // a run of zeros has a divisor too
    const float s = kv_half_float(scale);
#pragma unroll
    for (int i = 0; i < kLane; ++i) w |= (static_cast<uint32_t>(static_cast<int>(fminf(fmaxf(rintf(__fdiv_rn(x[i], s)), -127.0f), 127.0f))) & 255u) << (8 * i);
    *reinterpret_cast<uint32_t*>(out + lane * 4) = w;
    if (first) reinterpret_cast<uint16_t*>(side)[run] = static_cast<uint16_t>(scale);
}

template <bool AHEAD>                                          // the rows go to cells of their own
__global__ void __launch_bounds__(128) prep_kernel(const __grid_constant__ PrepArgs a) {
    if (a.warm) warm_keys(a);
    let_next_start();
    wait_ahead();
    const int lane = threadIdx.x & 31, item = blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y, pos = a.pos[r];
    const int kind = item < kHeads ? 0 : item < kHeads + kKvHeads ? 1 : 2;                                           // q, k, v
    const int head = kind == 0 ? item : (item - kHeads) % kKvHeads;
    const float* src = (kind == 0 ? a.q + r * a.q_stride : kind == 1 ? a.k + r * a.k_stride : a.v + r * a.v_stride) + head * kHeadDim + lane * kLane;
    const float4 in = *reinterpret_cast<const float4*>(src);
    float x[kLane] = {in.x, in.y, in.z, in.w};
    if (kind < 2) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < kLane; ++i) ss = __fmaf_rn(x[i], x[i], ss);
#pragma unroll
        for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, o));
        const float f = __fmul_rn(1.0f / sqrtf(__fmaf_rn(ss, 1.0f / kHeadDim, kEps)), kind == 0 ? kQFactor : 1.0f);
#pragma unroll
        for (int i = 0; i < kLane; ++i) x[i] = __fmul_rn(x[i], f);
        if (!a.global) {
            const size_t pair = static_cast<size_t>((lane & 15) * kLane);
            const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + static_cast<size_t>(pos & 255) * (kHeadDim / 2) + pair;
            const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + static_cast<size_t>(pos >> 8) * (kHeadDim / 2) + pair;
#pragma unroll
            for (int i = 0; i < kLane; ++i) {
                const float2 p = hi[i], q = lo[i];            // which product of a sum is rounded is written out: a compiler left alone chooses it anew for every generation of cards
                const float c = __fmaf_rn(p.x, q.x, -__fmul_rn(p.y, q.y)), s = __fmaf_rn(p.y, q.x, __fmul_rn(p.x, q.y)), other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
                x[i] = lane < 16 ? __fmaf_rn(x[i], c, -__fmul_rn(other, s)) : __fmaf_rn(other, s, __fmul_rn(x[i], c));
            }
        }
    }
    if (kind == 0) {
        *reinterpret_cast<float4*>(a.q_out + static_cast<size_t>(r) * kQDim + head * kHeadDim + lane * kLane) = make_float4(x[0], x[1], x[2], x[3]);
        return;
    }
    const LayerKv kv = cache_of(a, r);
    if (kind == 2 && kv_turned(kv.form.v)) {                  // also in cells of their own: a reader turns back the sum of all the values it finds
        dense::had128_sums(x, lane);
#pragma unroll
        for (int i = 0; i < kLane; ++i) x[i] = __fmul_rn(x[i], kKvTurn);
    }
    const int at = a.kv.way ? cell_position(a.kv.way[r], pos) : pos;
    const uint32_t cell = static_cast<uint32_t>(at) % static_cast<uint32_t>(kv.cells);
    uint8_t* out = kind == 1 ? static_cast<uint8_t*>(kv.k) + cell * kv.k_stride : static_cast<uint8_t*>(kv.v) + cell * kv.v_stride;
    uint8_t* const side = out + kv.side(kind == 2);
    KvForm form = kind == 1 ? kv.form.k : kv.form.v;
    if constexpr (AHEAD) {                                    // words, and the ones the cache would give where it holds BF16
        out = static_cast<uint8_t*>(kind == 1 ? a.ahead.k : a.ahead.v) + static_cast<int64_t>(at & (a.ahead.cells - 1)) * kv_unit_bytes(KvForm::Fp16);
        form = form == KvForm::Bfuzed16 || form == KvForm::Bf16 ? KvForm::Bf16 : KvForm::Fp16;
    }
    if (form <= KvForm::Fp16) {
        if (form == KvForm::Bf16)
#pragma unroll
            for (int i = 0; i < kLane; ++i) x[i] = __uint_as_float(bf16_of(x[i]) << 16);
        *reinterpret_cast<uint2*>(out + (head * kHeadDim + lane * kLane) * 2) = make_uint2(halves(x[0], x[1]), halves(x[2], x[3]));
    } else if (form == KvForm::Fp8) {
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < kLane; ++i) w |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3)) << (8 * i);
        *reinterpret_cast<uint32_t*>(out + head * kHeadDim + lane * kLane) = w;
    } else if (form != KvForm::Bfuzed16) store_scaled(form, out, side, head, lane, x);

    // BF16 without loss. The list of a unit is one for both halves, two warps of this block: the second one's entries stand behind the first one's.
    if (AHEAD || (kv.form.k != KvForm::Bfuzed16 && kv.form.v != KvForm::Bfuzed16)) return;                           // the same for all of the block
    __shared__ int s_listed[4];                               // entries by warp: the halves of the keys, of the values
    const int warp = threadIdx.x >> 5;
    uint32_t w[kLane], top = 0;
    int before = 0, all = 0;                                  // entries of the half in front of this lane's, and in all
    if (form == KvForm::Bfuzed16) {
#pragma unroll
        for (int i = 0; i < kLane; ++i) w[i] = bf16_of(x[i]), top = max(top, w[i] >> 7 & 255u);
#pragma unroll
        for (int o = 16; o; o >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
#pragma unroll
        for (int i = 0; i < kLane; ++i) {
            const uint32_t listed = __ballot_sync(0xFFFFFFFFu, top - (w[i] >> 7 & 255u) >= 15u);
            before += __popc(listed & ((1u << lane) - 1u)), all += __popc(listed);
        }
    }
    if (lane == 0) s_listed[warp] = all;
    __syncthreads();
    uint8_t* const half = out + head * kv_half_bytes(form);
    uint16_t* const list = reinterpret_cast<uint16_t*>(side) + 1;
    const int first = s_listed[warp & 2], both = first + s_listed[warp | 1], other = s_listed[warp ^ 2] + s_listed[warp ^ 3];
    const bool crowded = both > kKvListed;
    if (crowded || other > kKvListed) {                       // the barriers are the whole block's
        if (crowded) {
            uint32_t exponents = 0;
#pragma unroll
            for (int i = 0; i < kLane; ++i) exponents |= (w[i] >> 7 & 255u) << (8 * i);
            *reinterpret_cast<uint32_t*>(half + lane * kLane) = exponents;
        }
        __syncthreads();
        if (crowded && head == 0 && lane == 0)
            if (const uint32_t lost = kv_crowded_side(out, side); lost && a.dropped) atomicAdd(a.dropped, lost);
        __syncthreads();
    }
    if (form != KvForm::Bfuzed16) return;
    int place = (head ? first : 0) + before;
    uint32_t bytes = 0, codes = 0;
#pragma unroll
    for (int i = 0; i < kLane; ++i) {
        const int d = head * kHeadDim + lane * kLane + i;
        const uint32_t e = w[i] >> 7 & 255u;
        uint32_t c = crowded ? kv_crowded_code(side, d, e) : min(top - e, 15u), b = (w[i] >> 8 & 128u) | (w[i] & 127u);
        if (c > 15u) c = 14u, b &= 128u;
        if (c == 15u && !crowded) list[place++] = static_cast<uint16_t>(d | e << 8);
        bytes |= b << (8 * i), codes |= c << (4 * i);
    }
    *reinterpret_cast<uint32_t*>(half + lane * kLane) = bytes;
    *reinterpret_cast<uint16_t*>(half + kHeadDim + lane * kLane / 2) = static_cast<uint16_t>(codes);
    if (crowded) return;
    if (lane == 0) side[head] = static_cast<uint8_t>(top);
    if (head == 1 && lane >= both && lane < kKvListed) list[lane] = 0xFFFFu;
}

}  // namespace

void attn_prep(const AttnPrep& a, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    const PrepArgs p{a.q, a.k, a.v, a.q_stride, a.k_stride, a.v_stride, a.pos, a.rope, a.q_out, rows, a.global, rows <= dense::kMaxRows, a.kv, a.ahead, a.dropped};
    launch(a.ahead.k ? prep_kernel<true> : prep_kernel<false>, dim3((kItems + 3) / 4, static_cast<unsigned>(rows)), 128, 0, s, p);
}

}  // namespace bfuzed::muse
