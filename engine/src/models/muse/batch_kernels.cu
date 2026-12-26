#include "models/muse/batch_kernels.hpp"

namespace bfuzed::muse {
namespace {
__device__ __forceinline__ unsigned long long nanoseconds() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// One block, a thread a row.
__global__ void __launch_bounds__(dense::kMaxRows, 1) stage_kernel(const __grid_constant__ BatchStage a, int rows, int run_rows) {
    __shared__ uint4 words[sizeof(Composition) / sizeof(uint4)];
    __shared__ const Composition* from;
    __shared__ bool here;
    __shared__ int n, runs, row0[kMaxSlots + 1], of[dense::kMaxRows];
    __shared__ KvTable::Run run[dense::kMaxRows];
    const int i = threadIdx.x;
    if (i == 0) {
        const uint32_t turn = ++*a.turn;
        from = a.ring + (turn - 1) % kCompositions;
        const unsigned long long t0 = nanoseconds();
        while (!(here = __ldcv(&from->seq) == turn) && nanoseconds() - t0 < static_cast<unsigned long long>(kHostLimit * 1e9)) {}
        if (!here) *a.late = turn;
    }
    __syncthreads();
    if (i < static_cast<int>(sizeof(words) / sizeof(words[0]))) words[i] = __ldcv(reinterpret_cast<const uint4*>(from) + i);     // all of it on its way together: it comes from RAM
    __syncthreads();
    const Composition& c = *reinterpret_cast<const Composition*>(words);
    if (i == 0) {
        n = here ? c.n : 0;
        runs = 0;
        int at = 0;
        for (int k = 0; k < n; ++k) {
            row0[k] = at;
            for (int j = 0; j < c.rows[k]; ++j) {
                if (j % run_rows == 0) run[runs++] = {at + j, min(run_rows, c.rows[k] - j)};
                of[at + j] = k;
            }
            at += c.rows[k];
        }
        row0[n] = at;
        a.segments->n = n;
        a.table->convs = n;
        a.table->runs = runs;
    }
    __syncthreads();
    if (i < n) a.segments->slot[i] = c.from[i] < 0 ? c.slot[i] : -1;
    if (i < runs) a.table->run[i] = run[i];
    if (i >= rows) return;
    if (a.way) a.way[i].pos0 = INT_MAX;
    if (i >= row0[n]) {
        a.tokens[i] = a.pos[i] = a.segments->token[i] = 0;
        a.table->last[i] = 0;
        a.table->base[0][i] = a.table->base[1][i] = a.scrap;
        a.segments->of[i] = -1;
        return;
    }
    const int k = of[i], j = i - row0[k];
    const SlotRecord& s = a.slots[c.slot[k]];
    const bool prompt = c.from[k] >= 0, tree = c.from[k] == kFromTree, given = c.from[k] == kFromHost;
    const int depth = tree ? s.tree.depth[j] : j;
    const int32_t token = prompt ? c.token[i] : !j ? s.anchor : given ? c.token[i] : tree ? s.tree.token[j] : s.draft.token[j - 1];
    a.tokens[i] = a.segments->token[i] = static_cast<uint32_t>(token) < static_cast<uint32_t>(kVocab) ? token : 0;    // a draft may be anything: it is only never kept then
    a.pos[i] = (prompt ? c.from[k] : s.pos) + depth;
    if (tree && a.way) {
        a.way[i].pos0 = s.pos;
        for (int d = 0; d < kTreeWay; ++d) a.way[i].cell[d] = d < depth ? s.tree.way[j][d] : j;
    }
    a.table->last[i] = j + 1 == c.rows[k];
    a.segments->of[i] = tree && j >= kTreeWay ? -1 : c.slot[k];
    a.segments->place[i] = j;
    a.table->base[0][i] = s.base[0];
    a.table->base[1][i] = s.base[1];
}

__global__ void advance_kernel(const Segments* g, SlotRecord* slots) {
    if (static_cast<int>(threadIdx.x) >= g->n || g->slot[threadIdx.x] < 0) return;
    SlotRecord& s = slots[g->slot[threadIdx.x]];
    s.pos += s.out.n_keep;
    s.anchor = s.out.next_anchor;
}

__global__ void start_kernel(int32_t pos, int32_t token, float temperature, float top_p, SlotRecord* slot) {
    slot->pos = pos;
    slot->anchor = token;
    slot->draw.temperature = temperature;
    slot->draw.top_p = top_p;
}

}  // namespace

void launch_batch_stage(const BatchStage& a, int rows, int run_rows, cudaStream_t s) { stage_kernel<<<1, dense::kMaxRows, 0, s>>>(a, rows, run_rows); }
void launch_batch_advance(const Segments* g, SlotRecord* slots, cudaStream_t s) { advance_kernel<<<1, kMaxSlots, 0, s>>>(g, slots); }
void launch_slot_start(int32_t pos, int32_t token, float temperature, float top_p, SlotRecord* slot, cudaStream_t s) { start_kernel<<<1, 1, 0, s>>>(pos, token, temperature, top_p, slot); }

}  // namespace bfuzed::muse
