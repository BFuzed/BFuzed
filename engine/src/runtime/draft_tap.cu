// See draft_tap.hpp.
#include "draft_tap.hpp"

#include <algorithm>
#include <cstring>

namespace bfuzed {
namespace {
constexpr uint64_t kSampleEvery = 16;   // time one draft / commit in this many

__device__ __forceinline__ void draft_tap_body(const int32_t* __restrict__ tok, const float* __restrict__ conf, int n, DraftTapRec* __restrict__ rec,
                                               uint32_t ticket) {
    for (int i = 0; i < n; ++i) {
        rec->tok[i] = tok[i];
        rec->conf[i] = conf[i];
    }
    rec->n = n;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(&rec->seq) = ticket;
}

__global__ void draft_tap_kernel(const int32_t* __restrict__ tok, const float* __restrict__ conf, int n, DraftTapRec* __restrict__ rec,
                                 uint32_t ticket) {
    draft_tap_body(tok, conf, n, rec, ticket);
}

__global__ void draft_tap_batch_kernel(DraftTapBatch b) {
    const int i = blockIdx.x;
    draft_tap_body(b.tok[i], b.conf[i], b.n_conf[i] > 0 ? b.n_conf[i] : b.confs, b.rec[i], b.ticket[i]);
}

}  // namespace

void warm_draft_tap_module() {
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, draft_tap_kernel);
    cudaGetLastError();
}

void launch_draft_tap(const int32_t* d_tokens, const float* d_conf, int n, DraftTapRec* rec_dev, uint32_t ticket, cudaStream_t s) {
    draft_tap_kernel<<<1, 1, 0, s>>>(d_tokens, d_conf, n, rec_dev, ticket);
}

void launch_draft_tap_batch(const DraftTapBatch& b, cudaStream_t s) {
    if (b.n > 0) draft_tap_batch_kernel<<<b.n < 8 ? b.n : 8, 1, 0, s>>>(b);
}

uint32_t DraftTap::note_draft(DraftTapRec** rec_dev, int* confs) {
    ahead_ = false;
    drafted_ = true;
    const uint32_t ticket = ++drafts_;
    *rec_dev = d_ring_ + (ticket - 1) % kDraftTapRing;
    *confs = block_confs_ > 0 ? block_confs_ : 7;
    return ticket;
}

bool DraftTap::Timer::begin(cudaStream_t s) {
    if (pending) {
        if (cudaEventQuery(b) != cudaSuccess) return false;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) { sum += ms; ++n; }
        pending = false;
    }
    if (calls++ % kSampleEvery != 0) return false;
    cudaEventRecord(a, s);
    return true;
}

void DraftTap::Timer::end(cudaStream_t s) {
    cudaEventRecord(b, s);
    pending = true;
}

bool DraftTap::init(Drafter* inner, int block_confs, std::string& err) {
    release();
    inner_ = inner;
    block_confs_ = std::clamp(block_confs, 0, 7);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_ring_), sizeof(DraftTapRec) * kDraftTapRing, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ring_), h_ring_, 0) != cudaSuccess) {
        err = "DraftTap: mapped allocation failed";
        return false;
    }
    std::memset(h_ring_, 0, sizeof(DraftTapRec) * kDraftTapRing);
    for (Timer* t : {&t_draft_, &t_commit_}) {
        if (cudaEventCreate(&t->a) != cudaSuccess || cudaEventCreate(&t->b) != cudaSuccess) {
            err = "DraftTap: cudaEventCreate failed";
            return false;
        }
    }
    return true;
}

void DraftTap::release() {
    if (h_ring_) cudaFreeHost(h_ring_);
    h_ring_ = d_ring_ = nullptr;
    for (Timer* t : {&t_draft_, &t_commit_}) {
        if (t->a) cudaEventDestroy(t->a);
        if (t->b) cudaEventDestroy(t->b);
        *t = Timer{};
    }
    for (auto* set : {&commit_, &fused_})
        for (auto& per_t : *set)
            for (cudaGraphExec_t& g : per_t) {
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
            }
    commit_n_keep_ = nullptr;
    inner_ = nullptr;
    drafts_ = 0;
    ahead_ = drafted_ = false;
}

bool DraftTap::capture_commit(const CommitRecorder& record, const int32_t* d_n_keep, cudaStream_t s, std::string& err,
                              const TargetRecorder& target) {
    for (int T = 1; T <= 8; ++T) {
        for (int d = 0; d < 2; ++d) {
            for (int fused = 0; fused < (target ? 2 : 1); ++fused) {
                cudaGraphExec_t& exec = fused ? fused_[T][d] : commit_[T][d];
                cudaGraph_t graph = nullptr;
                cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                if (e == cudaSuccess) {
                    if (fused) target(T, s);               // the target's commit first (same order as the two launches it replaces)
                    record(d_n_keep, T, d != 0, s);
                    e = cudaStreamEndCapture(s, &graph);
                }
                if (e == cudaSuccess) e = cudaGraphInstantiate(&exec, graph, 0);
                if (graph) cudaGraphDestroy(graph);
                if (e != cudaSuccess) {
                    err = std::string("drafter commit graph: ") + cudaGetErrorString(e);
                    cudaGetLastError();
                    return false;
                }
            }
        }
    }
    commit_n_keep_ = d_n_keep;
    return true;
}

void DraftTap::draft_ahead(int k, cudaStream_t s) {
    ahead_ = false;
    launch_draft(k, s);
    ahead_ = true;
}

bool DraftTap::ready(uint32_t ticket) const {
    if (!h_ring_ || ticket == 0) return false;
    return *reinterpret_cast<const volatile uint32_t*>(&h_ring_[(ticket - 1) % kDraftTapRing].seq) == ticket;
}

void DraftTap::launch_draft(int k, cudaStream_t s) {
    if (ahead_) { ahead_ = false; return; }          // this window's draft was launched ahead
    const bool timed = t_draft_.begin(s);
    inner_->launch_draft(k, s);
    if (timed) t_draft_.end(s);
    drafted_ = true;
    const uint32_t ticket = ++drafts_;
    const int n = block_confs_ > 0 ? block_confs_ : std::clamp(k, 0, 7);
    launch_draft_tap(inner_->d_draft_tokens(), inner_->d_draft_conf(), n, d_ring_ + (ticket - 1) % kDraftTapRing, ticket, s);
}

void DraftTap::launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) {
    ahead_ = false;                                  // T = 1 after a draft: the engine did not ask for it
    const int drafted = drafted_ ? 1 : 0;
    drafted_ = false;
    const bool timed = t_commit_.begin(s);
    if (commit_n_keep_ == d_n_keep && T >= 1 && T <= 8 && commit_[T][drafted]) cudaGraphLaunch(commit_[T][drafted], s);
    else inner_->launch_commit(d_n_keep, T, s);      // no graphs captured
    if (timed) t_commit_.end(s);
}

bool DraftTap::launch_commit_fused(const int32_t* d_n_keep, int T, cudaStream_t s) {
    if (commit_n_keep_ != d_n_keep || T < 1 || T > 8) return false;
    const int drafted = drafted_ ? 1 : 0;
    if (!fused_[T][drafted]) return false;
    ahead_ = false;                                  // as launch_commit
    drafted_ = false;
    const bool timed = t_commit_.begin(s);
    cudaGraphLaunch(fused_[T][drafted], s);
    if (timed) t_commit_.end(s);
    return true;
}

int32_t DraftTap::first_token(uint32_t ticket) const {
    if (!h_ring_ || ticket == 0) return -1;
    const DraftTapRec& r = h_ring_[(ticket - 1) % kDraftTapRing];
    if (*reinterpret_cast<const volatile uint32_t*>(&r.seq) != ticket || r.n <= 0) return -1;
    return *reinterpret_cast<const volatile int32_t*>(&r.tok[0]);
}

int DraftTap::read(uint32_t ticket, float* conf) const {
    if (!h_ring_ || ticket == 0) return 0;
    const DraftTapRec& r = h_ring_[(ticket - 1) % kDraftTapRing];
    if (*reinterpret_cast<const volatile uint32_t*>(&r.seq) != ticket) return 0;
    const int n = std::clamp(static_cast<int>(r.n), 0, 7);
    for (int i = 0; i < n; ++i) conf[i] = r.conf[i];
    return n;
}

}  // namespace bfuzed
