#include "models/muse/two_clock_kernels.hpp"

#include "sampler.hpp"

#include <cfloat>

namespace bfuzed::muse {
namespace {
constexpr int kCells = TwoClock::kLogCells;

__device__ __forceinline__ Front read_front(const Front* p) {                      // the other stream may write it: one load
    Front f;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(f.epoch), "=r"(f.pos), "=r"(f.token), "=r"(f.seq) : "l"(p) : "memory");
    return f;
}
__device__ __forceinline__ void write_front(Front* p, int epoch, int pos, int token) {
    __threadfence();                                          // what the front speaks of comes first
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(epoch), "r"(pos), "r"(token), "r"(0) : "memory");
}
__device__ __forceinline__ void report_front(Front* mapped, int epoch, int pos, int token, uint32_t seq) {
    mapped->epoch = epoch;
    mapped->pos = pos;
    mapped->token = token;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(&mapped->seq) = seq;
}

constexpr int kCopyThreads = 1024;
__device__ __forceinline__ void copy_state(uint64_t* to, const uint64_t* from, const StateParts& parts) {   // every thread of the block a share of 16-byte pieces
    for (const StatePart& p : parts.part)
        for (uint32_t i = p.at / 16 + threadIdx.x; i < (p.at + p.bytes) / 16; i += blockDim.x) reinterpret_cast<uint4*>(to)[i] = __ldcg(reinterpret_cast<const uint4*>(from) + i);
}

__global__ void place_kernel(const Front f, ClockWords* w) { write_front(&w->exact, f.epoch, f.pos, f.token); }

__global__ void exact_rows_kernel(const ClockWords* w, int32_t* tokens, int32_t* pos) {
    const int r = threadIdx.x, p = w->exact.pos + r;
    tokens[r] = r ? __ldcg(w->log + p % kCells) : w->exact.token;
    pos[r] = p;
}

__global__ void verdict_kernel(const rt64::AcceptOut* out, const uint64_t* state, uint64_t* kept, const StateParts parts, ClockWords* w, uint32_t seq, Front* report) {
    __shared__ int stands;
    const int n = out->n_keep, pos = w->exact.pos + n, epoch = w->exact.epoch;
    if (threadIdx.x == 0) {
        const Front f = read_front(&w->fast);
        __threadfence();                                      // the log up to that front is complete
        int same = f.epoch == epoch && f.pos >= pos;
        for (int j = 0; j < n && same; ++j) same = __ldcg(w->log + (pos - n + 1 + j) % kCells) == out->tokens[j];
        stands = same;
    }
    __syncthreads();
    if (!stands) copy_state(kept, state, parts);
    __syncthreads();
    if (threadIdx.x) return;
    const int next = epoch + (stands ? 0 : 1);
    write_front(&w->exact, next, pos, out->next_anchor);
    report_front(report, next, pos, out->next_anchor, seq);
}

__global__ void follow_kernel(const uint64_t* kept, uint64_t* state, const StateParts parts, ClockWords* w) {
    __shared__ int e[4];                                      // epoch, position, token; a new epoch?
    if (threadIdx.x == 0) {
        const Front f = read_front(&w->exact);
        __threadfence();
        e[0] = f.epoch, e[1] = f.pos, e[2] = f.token, e[3] = f.epoch != w->fast.epoch;
    }
    __syncthreads();
    if (e[3]) copy_state(state, kept, parts);
    __syncthreads();
    if (threadIdx.x) return;
    if (e[3]) write_front(&w->fast, e[0], e[1], e[2]);
    w->from = e[1];
}

__global__ void fast_rows_kernel(ClockWords* w, const int32_t* drafts, int32_t* tokens, int32_t* pos, uint64_t* staged) {
    const int r = threadIdx.x, p = w->fast.pos + r, t = r ? drafts[r - 1] : w->fast.token;
    tokens[r] = t;
    pos[r] = p;
    if (r) w->log[p % kCells] = t;
    __threadfence();
    __syncthreads();
    if (r == 0) *reinterpret_cast<volatile uint64_t*>(staged) = static_cast<uint64_t>(static_cast<uint32_t>(w->fast.epoch)) << 32 | static_cast<uint32_t>(p);
}

__global__ void fast_tree_kernel(ClockWords* w, const DraftTree* tree, const int32_t* path, int rows, int32_t* tokens, int32_t* pos, RowWay* way, uint64_t* staged) {
    const int r = threadIdx.x, p = w->fast.pos;
    if (r < rows) {
        const int depth = tree->depth[r];
        tokens[r] = r ? tree->token[r] : w->fast.token;
        pos[r] = p + depth;
        way[r].pos0 = p;
        for (int d = 0; d < kTreeWay; ++d) way[r].cell[d] = d < depth ? tree->way[r][d] : r;
    }
    if (r) w->log[(p + r) % kCells] = path[r - 1];
    __threadfence();
    __syncthreads();
    if (r == 0) *reinterpret_cast<volatile uint64_t*>(staged) = static_cast<uint64_t>(static_cast<uint32_t>(w->fast.epoch)) << 32 | static_cast<uint32_t>(p);
}

// Row blockIdx.y, share blockIdx.x of its vocabulary: the two best tokens. With a temperature the best is the first one home of the race: the largest ln p - ln(-ln v), so a lead there is a lead in
// logits over the temperature. The limits of the sampling (top-k and the like) and penalties do not count here: a wrong answer costs a little time, never a token.
__global__ void close_kernel(const rt64::AcceptOut* out, const float* logits, const KeptWay* kept, const DraftDraw* draw, CloseCall* c) {
    const int row = blockIdx.y;
    if (row >= out->n_keep) return;
    const float t = draw->temperature, scale = t > 0.f ? 1.0f / t : 1.0f;
    const uint64_t bits = draw->bits[row];
    const float* const l = logits + static_cast<int64_t>(kept ? kept->row[row] : row) * kVocab;
    float a = -FLT_MAX, b = -FLT_MAX;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kVocab; i += gridDim.x * blockDim.x) {
        float x = l[i] * scale;
        if (t > 0.f) x -= logf(-logf((static_cast<float>(f16_race_bits(bits, i) >> 41) + 0.5f) * 0x1p-23f));
        b = fmaxf(b, fminf(a, x)), a = fmaxf(a, x);
    }
    __shared__ float s[8][2];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float x = __shfl_xor_sync(0xFFFFFFFFu, a, o), y = __shfl_xor_sync(0xFFFFFFFFu, b, o);
        b = fmaxf(fmaxf(b, y), fminf(a, x)), a = fmaxf(a, x);
    }
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5][0] = a, s[threadIdx.x >> 5][1] = b;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 8; ++i) b = fmaxf(fmaxf(b, s[i][1]), fminf(a, s[i][0])), a = fmaxf(a, s[i][0]);
    c->best[row][blockIdx.x][0] = a, c->best[row][blockIdx.x][1] = b;
}

__global__ void chosen_kernel(const rt64::AcceptOut* out, const DraftDraw* draw, float hair, const CloseCall* c, ClockWords* w, uint32_t seq, Front* report, uint32_t* close) {
    const int n = out->n_keep, pos = w->fast.pos, epoch = w->fast.epoch;
    const float t = draw->temperature > 0.f ? draw->temperature : 1.0f;
    uint32_t which = 0u;
    for (int j = 0; j < n; ++j) {
        w->log[(pos + 1 + j) % kCells] = out->tokens[j];
        if (j >= kDrafts) continue;
        float a = -FLT_MAX, b = -FLT_MAX;
        for (int i = 0; i < kCloseBlocks; ++i) {
            const float x = c->best[j][i][0], y = c->best[j][i][1];
            b = fmaxf(fmaxf(b, y), fminf(a, x)), a = fmaxf(a, x);
        }
        if ((a - b) * t < hair) which |= 1u << j;
    }
    write_front(&w->fast, epoch, pos + n, out->next_anchor);
    *close = which;                                           // before the report's number
    report_front(report, epoch, pos + n, out->next_anchor, seq);
}

}  // namespace

void launch_place(const Front& f, ClockWords* w, cudaStream_t s) { place_kernel<<<1, 1, 0, s>>>(f, w); }

void launch_exact_rows(const ClockWords* w, int rows, int32_t* tokens, int32_t* pos, cudaStream_t s) { exact_rows_kernel<<<1, rows, 0, s>>>(w, tokens, pos); }

void launch_verdict(const rt64::AcceptOut* out, const uint64_t* state, uint64_t* kept, const StateParts& parts, ClockWords* w, uint32_t seq, Front* report, cudaStream_t s) {
    verdict_kernel<<<1, kCopyThreads, 0, s>>>(out, state, kept, parts, w, seq, report);
}

void launch_follow(const uint64_t* kept, uint64_t* state, const StateParts& parts, ClockWords* w, cudaStream_t s) { follow_kernel<<<1, kCopyThreads, 0, s>>>(kept, state, parts, w); }

void launch_fast_rows(ClockWords* w, const int32_t* drafts, int rows, int32_t* tokens, int32_t* pos, uint64_t* staged, cudaStream_t s) { fast_rows_kernel<<<1, rows, 0, s>>>(w, drafts, tokens, pos, staged); }

void launch_fast_tree(ClockWords* w, const DraftTree* tree, const int32_t* path, int rows, int32_t* tokens, int32_t* pos, RowWay* way, uint64_t* staged, cudaStream_t s) {
    fast_tree_kernel<<<1, kBlock, 0, s>>>(w, tree, path, rows, tokens, pos, way, staged);
}

void launch_chosen(const rt64::AcceptOut* out, const float* logits, const KeptWay* kept, const DraftDraw* draw, float hair, CloseCall* scratch, ClockWords* w, uint32_t seq, Front* report, uint32_t* close, cudaStream_t s) {
    close_kernel<<<dim3(kCloseBlocks, kDrafts), 256, 0, s>>>(out, logits, kept, draw, scratch);
    chosen_kernel<<<1, 1, 0, s>>>(out, draw, hair, scratch, w, seq, report, close);
}

}  // namespace bfuzed::muse
