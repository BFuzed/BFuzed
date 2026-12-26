// The accept / sample kernels at Muse Glimmer's sizes: runtime/accept_sample.cu compiled a second time (runtime.hpp).
#include "models/muse/runtime.hpp"

#define BFUZED_SIZES_MUSE
#define bfuzed bfuzed::muse::rt
#include "runtime/accept_sample.cu"

namespace bfuzed {
namespace {
struct Seat {                                                 // of a request: its parameters, and where its state and its records lie
    AccParams p;
    uint64_t* state;
    AcceptOut *out, *mapped;
};
constexpr int kJointRows = 64;                                // of a window
struct JointScratch {
    uint64_t candidates[kJointRows][kAccChunks][kAccSmallK];
    int32_t pick[kJointRows];
};

__device__ __forceinline__ const Seat& seat_of(const muse::AcceptJoint& a, int request) { return static_cast<const Seat*>(a.seats)[request]; }
__device__ __forceinline__ JointScratch& scratch_of(const muse::AcceptJoint& a) { return *static_cast<JointScratch*>(a.scratch); }

// Block (chunk, row of the window): acc_select_kernel for the row's request.
__global__ void __launch_bounds__(256) joint_select_kernel(const __grid_constant__ muse::AcceptJoint a) {
    __shared__ uint64_t s8[8];
    const int r = blockIdx.y, chunk = blockIdx.x;
    if (!(a.row_in >> r & 1)) return;
    const Seat& q = seat_of(a, a.of[r]);
    const int row = a.place[r];
    const AccParams p = q.p;
    const float* const lg = a.logits + static_cast<size_t>(r) * kVocabSize;
    const uint32_t* const seen = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(q.state) + kSeenOff);
    const int32_t* const draft = a.token + (r - row) + 1;
    uint64_t* const out = scratch_of(a).candidates[r][chunk];
    constexpr int kPer = kAccChunk / 256;
    uint64_t mine[kPer], best = 0;
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
        const int t = chunk * kAccChunk + m * 256 + threadIdx.x;
        mine[m] = t < kVocabSize ? acc_key_of(lg, seen, draft, row, t, p) : 0ull;
        best = acc_max(best, mine[m]);
    }
    for (int k = 0; k < p.k; ++k) {
        const uint64_t m = acc_block_max(best, s8);
        if (threadIdx.x == 0) out[k] = m;
        if (m == 0 || best != m) continue;                    // keys are unique: one owner
        best = 0;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            if (mine[i] == m) mine[i] = 0;
            best = acc_max(best, mine[i]);
        }
    }
}

// Block = a row of the window: acc_pick_small_kernel for the row's request; the draw is a race.
__global__ void __launch_bounds__(256) joint_pick_kernel(const __grid_constant__ muse::AcceptJoint a) {
    static_assert(kRaceDraw && kAccChunks <= 256 && kF16MtN <= 512);
    __shared__ uint64_t s8[8], s_top[kAccSmallK], s_mt[kF16MtN], s_bits;
    __shared__ double s_prob[kAccSmallK];
    __shared__ F16Fix s_ck[2];
    __shared__ int s_keep;
    const int r = blockIdx.x, t = threadIdx.x;
    if (!(a.row_in >> r & 1)) return;
    const Seat& q = seat_of(a, a.of[r]);
    const int row = a.place[r];
    const AccParams p = q.p;
    const AcceptStateHdr* const h = reinterpret_cast<const AcceptStateHdr*>(q.state);
    int32_t& pick = scratch_of(a).pick[r];
    const uint64_t* const list = scratch_of(a).candidates[r][t < kAccChunks ? t : 0];
    int head = 0;
    uint64_t v = t < kAccChunks ? list[0] : 0ull;
    for (int k = 0; k < p.k; ++k) {
        const uint64_t m = acc_block_max(v, s8);
        if (t == 0) s_top[k] = m;
        if (m != 0 && v == m) { ++head; v = head < p.k ? list[head] : 0ull; }
    }
    __syncthreads();
    if (p.greedy) {
        if (t == 0) pick = f16_key_id(s_top[0]);
        return;
    }
    const float max_scaled = f16_fmul(f16_key_logit(s_top[0]), p.inv_t);
    if (t < p.k) s_prob[t] = f16_prob(f16_key_logit(s_top[t]), p.inv_t, max_scaled);
    for (int j = t; j < kF16MtN; j += 256) s_mt[j] = h->mt[j];
    __syncthreads();
    if (t == 0) {
        uint64_t mti = h->mti, x = 0;
        for (int j = 0; j <= row; ++j) x = f16_mt_next(s_mt, &mti);
        s_bits = x;
        F16ArrayProbs src{s_prob, s_ck};
        int keep = 0;
        f16_pick(src, p.k, p.min_p, p.top_p, 0.0, &keep);
        s_keep = keep;
    }
    __syncthreads();
    if (t < s_keep) s_prob[t] = f16_race(s_bits, f16_key_id(s_top[t]), s_prob[t]);
    __syncthreads();
    if (t) return;
    int first = 0;
    for (int i = 1; i < s_keep; ++i)
        if (s_prob[i] < s_prob[first]) first = i;
    pick = f16_key_id(s_top[first]);
}

// Thread = a share of the window: acc_commit_kernel for its request.
__global__ void joint_commit_kernel(const __grid_constant__ muse::AcceptJoint a) {
    const int k = threadIdx.x;
    if (k >= a.shares || !(a.share_in >> k & 1)) return;
    const Seat& q = seat_of(a, a.request[k]);
    AcceptStateHdr* const h = reinterpret_cast<AcceptStateHdr*>(q.state);
    uint32_t* const seen = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(q.state) + kSeenOff);
    uint32_t* const ring = const_cast<uint32_t*>(q.p.ring);
    int tok[kJointRows], remaining = 0;
    uint32_t cut = 0u;
    const int n = acc_decide(h, scratch_of(a).pick + a.row[k], a.token + a.row[k] + 1, a.keep[k], nullptr, tok, &remaining, &cut);
    for (int j = 0; q.p.penalties && j < n; ++j) {
        bool stop = false;
        for (int i = 0; i < h->n_stop; ++i) stop |= h->stop[i] == tok[j];
        if (stop) continue;                                   // a stop token does not enter the history
        if (q.p.pen_n > 0) {
            const uint64_t at = h->hist_len++;
            uint32_t& place = ring[at % static_cast<uint64_t>(q.p.pen_n)];
            if (at >= static_cast<uint64_t>(q.p.pen_n) && place < static_cast<uint32_t>(kVocabSize)) --seen[place];
            place = static_cast<uint32_t>(tok[j]);
        }
        ++seen[tok[j]];
    }
    h->remaining = remaining;
    acc_publish(h, tok, n, q.p.all_greedy ? 0 : 1, cut, nullptr, q.out, q.mapped);
}

__global__ void seat_kernel(const __grid_constant__ Seat q, Seat* to) { *to = q; }

}  // namespace

bool joins(const SamplingParams& sp) {
    const AccParams p = acc_params(sp);
    return p.k_max <= kAccSmallK && !p.list && !sp.has_think_phase();
}
size_t seat_bytes() { return sizeof(Seat); }
void take_seat(void* seat, const SamplingParams& sp, uint64_t* state, AcceptOut* d_out, AcceptOut* mapped_out, cudaStream_t s) {
    uint8_t* const base = reinterpret_cast<uint8_t*>(state);
    Seat q{acc_params(sp), state, d_out, mapped_out};
    if (sp.has_logit_bias()) q.p.bias = reinterpret_cast<const float*>(base + kScratchOff + acc_scratch_bytes(q.p));
    if (q.p.pen_n > 0) {
        q.p.ring = reinterpret_cast<const uint32_t*>(base + acc_ring_offset(sp, q.p));
        q.p.hist_len = reinterpret_cast<const uint64_t*>(base + offsetof(AcceptStateHdr, hist_len));
    }
    seat_kernel<<<1, 1, 0, s>>>(q, static_cast<Seat*>(seat));
}
void launch_joint(const muse::AcceptJoint& a, cudaStream_t s) {
    joint_select_kernel<<<dim3(kAccChunks, a.rows), 256, 0, s>>>(a);
    joint_pick_kernel<<<a.rows, 256, 0, s>>>(a);
    joint_commit_kernel<<<1, 64, 0, s>>>(a);
}

}  // namespace bfuzed
#undef bfuzed
#undef BFUZED_SIZES_MUSE

namespace bfuzed::muse {
bool accept_joins(const SamplingParams& sp) { return rt::joins(sp); }
size_t accept_seat_bytes() { return rt::seat_bytes(); }
size_t accept_joint_bytes() { return sizeof(rt::JointScratch); }
void accept_seat(void* seat, const SamplingParams& sp, uint64_t* state, rt::AcceptOut* d_out, rt::AcceptOut* mapped_out, cudaStream_t s) {
    rt::take_seat(seat, sp, state, d_out, mapped_out, s);
}
void launch_accept_joint(const AcceptJoint& a, cudaStream_t s) { rt::launch_joint(a, s); }
}  // namespace bfuzed::muse
