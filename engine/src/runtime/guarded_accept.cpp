#include "runtime/guarded_accept.hpp"

#include <chrono>
#include <cstring>
#include <emmintrin.h>
#include <utility>
#include <vector>

#include "model_sizes.hpp"
#include "runtime/logprobs.hpp"

namespace bfuzed {
namespace {
uint32_t vload32(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// LpRing
// ---------------------------------------------------------------------------------------------------------------------
bool LpRing::ensure(int top_n, int ring_len, std::string& err) {
    top = top_n;
    if (top_n < 0) return true;
    if (h) return true;
    ring = ring_len;
    const size_t floats = static_cast<size_t>(ring_len) * kAccMaxT * kLogprobStride;
    cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h), floats * sizeof(float), cudaHostAllocMapped);
    if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0);
    if (ce == cudaSuccess) ce = cudaMalloc(reinterpret_cast<void**>(&scratch), row_logprobs_scratch_floats(kAccMaxT, kVocabSize) * sizeof(float));
    if (ce != cudaSuccess) {
        err = std::string("log probabilities: allocation failed: ") + cudaGetErrorString(ce);
        release();
        return false;
    }
    std::memset(h, 0, floats * sizeof(float));
    return true;
}

void LpRing::release() {
    if (h) cudaFreeHost(h);
    if (scratch) cudaFree(scratch);
    h = d = scratch = nullptr;
}

float* LpRing::dev_record(uint32_t seq) const { return d + static_cast<size_t>((seq - 1u) & static_cast<uint32_t>(ring - 1)) * kAccMaxT * kLogprobStride; }
const float* LpRing::host_record(uint32_t seq) const { return h + static_cast<size_t>((seq - 1u) & static_cast<uint32_t>(ring - 1)) * kAccMaxT * kLogprobStride; }

// ---------------------------------------------------------------------------------------------------------------------
// plain accept (+ log probabilities)
// ---------------------------------------------------------------------------------------------------------------------
void accept_plain(const AcceptArgs& a) {
    if (!a.lp || a.lp->top < 0) {
        launch_accept_sample(a.logits, a.argmax, a.draft, a.T, a.sp, a.state, a.d_out, a.mapped_out, a.s, a.miss_ctr, a.dead_from);
        return;
    }
    const int32_t* src = launch_accept_select(a.logits, a.argmax, a.draft, a.T, a.sp, a.state, a.s);
    row_logprobs(a.logits, a.T, kVocabSize, src, a.lp->top, a.lp->dev_record(a.seq), a.lp->scratch, a.s);
    launch_accept_commit(src, a.draft, a.T, a.sp, a.state, a.d_out, a.mapped_out, a.s, a.miss_ctr, a.dead_from);
}

// ---------------------------------------------------------------------------------------------------------------------
// guarded accept
// ---------------------------------------------------------------------------------------------------------------------
GuardedAccept::~GuardedAccept() {
    if (h_prop_) cudaFreeHost(h_prop_);
    if (h_allow_) cudaFreeHost(h_allow_);
    if (h_row_) cudaFreeHost(h_row_);
    if (d_allow_) cudaFree(d_allow_);
    if (d_row_) cudaFree(d_row_);
}

bool GuardedAccept::init(std::string& err) {
    if (h_prop_) return true;
    cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h_prop_), sizeof(AcceptProposal), cudaHostAllocMapped);
    if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_prop_), h_prop_, 0);
    if (ce == cudaSuccess) ce = cudaHostAlloc(reinterpret_cast<void**>(&h_allow_), kVocabSize, cudaHostAllocDefault);
    if (ce == cudaSuccess) ce = cudaHostAlloc(reinterpret_cast<void**>(&h_row_), static_cast<size_t>(kVocabSize) * sizeof(float), cudaHostAllocDefault);
    if (ce == cudaSuccess) ce = cudaMalloc(reinterpret_cast<void**>(&d_allow_), kVocabSize);
    if (ce == cudaSuccess) ce = cudaMalloc(reinterpret_cast<void**>(&d_row_), static_cast<size_t>(kVocabSize) * sizeof(float));
    if (ce != cudaSuccess) {
        err = std::string("guarded accept: allocation failed: ") + cudaGetErrorString(ce);
        return false;
    }
    std::memset(h_prop_, 0, sizeof(AcceptProposal));
    return true;
}

bool GuardedAccept::wait_proposal(uint32_t seq, AcceptProposal& out, const Healthy& healthy, std::string& err) {
    using Clk = std::chrono::steady_clock;
    const auto t0 = Clk::now();
    uint32_t spins = 0;
    while (vload32(&h_prop_->seq) != seq) {
        _mm_pause();
        if ((++spins & 0x3FFu) == 0) {
            if (healthy && !healthy(err)) return false;
            if (std::chrono::duration<double>(Clk::now() - t0).count() > 20.0) {
                err = "guarded accept: no result from the device within the stall timeout";
                return false;
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    out = *h_prop_;
    return true;
}

bool GuardedAccept::run(TokenGuard& guard, const AcceptArgs& a, const Healthy& healthy, std::string& err) {
    uint8_t* base = reinterpret_cast<uint8_t*>(a.state);
    int32_t* pick = reinterpret_cast<int32_t*>(base + offsetof(AcceptStateHdr, pick));
    std::vector<std::pair<int, int32_t>> fixed;   // rows drawn again so far: (row, token); written into the picks after every SELECT
    int done = 0;                                 // rows the guard has passed: its state has advanced over rows [0, done)

    // SELECT over the (possibly masked) logits, the corrections of the rows already drawn again, and the proposal of the commit.
    auto propose = [&](const int32_t* src, AcceptProposal& out) -> bool {
        for (const auto& f : fixed) {
            const int32_t v = f.second;
            cudaMemcpyAsync(pick + f.first, &v, sizeof(v), cudaMemcpyHostToDevice, a.s);   // pageable source: staged before the call returns
        }
        const uint32_t seq = ++prop_seq_;
        launch_accept_propose(src, a.draft, a.T, a.state, a.dead_from, d_prop_, seq, a.s);
        cudaStreamQuery(a.s);   // WDDM: submit now, the host waits for this result
        return wait_proposal(seq, out, healthy, err);
    };
    AcceptProposal p{};
    if (!propose(launch_accept_select(a.logits, a.argmax, a.draft, a.T, a.sp, a.state, a.s), p)) return false;

    // The guard scans the rows the commit would keep. A refused row is drawn again under the grammar's mask with a number of the redraw stream (its own
    // for each attempt, list_sampler.hpp grammar_redraw_bits): independent of the refused pick, so the token follows the masked distribution. That can
    // change which rows the commit keeps (the new token may be the draft of the next row), and the rows that are then kept have to pass the guard too.
    for (;;) {
        const int n = p.n_cand;
        const int r = n > done ? guard.scan(p.pick + done, n - done) : -1;
        if (r < 0) break;
        const int row = done + r;
        ++refusals_;
        const auto t0 = std::chrono::steady_clock::now();
        float* d_row = const_cast<float*>(a.logits) + static_cast<size_t>(row) * kVocabSize;
        cudaMemcpyAsync(d_row_, d_row, static_cast<size_t>(kVocabSize) * sizeof(float), cudaMemcpyDeviceToDevice, a.s);   // the raw row, restored after each masked draw
        auto restore = [&] { cudaMemcpyAsync(d_row, d_row_, static_cast<size_t>(kVocabSize) * sizeof(float), cudaMemcpyDeviceToDevice, a.s); };
        int32_t token = -1;
        AcceptProposal pn{};
        for (int attempt = 0; attempt < 2 && token < 0; ++attempt) {
            if (!guard.fill_allowed(h_allow_, kVocabSize)) {
                restore();
                err = "grammar: no token is allowed here (a dead end of the constraint)";
                return false;
            }
            cudaMemcpyAsync(d_allow_, h_allow_, kVocabSize, cudaMemcpyHostToDevice, a.s);
            launch_row_mask(d_row, d_allow_, a.s);
            const bool ok = propose(launch_accept_select(a.logits, nullptr, a.draft, a.T, a.sp, a.state, a.s, AccRows{1} << row, static_cast<uint32_t>(attempt)), pn);
            restore();
            if (!ok) return false;
            if (guard.take(pn.pick[row])) token = pn.pick[row];
        }
        if (token < 0) {   // the mask and the constraint disagree twice: the likeliest allowed token of the raw row
            cudaMemcpyAsync(h_row_, d_row_, static_cast<size_t>(kVocabSize) * sizeof(float), cudaMemcpyDeviceToHost, a.s);
            cudaStreamSynchronize(a.s);
            token = guard.best_allowed(h_row_, kVocabSize);
            if (token < 0 || !guard.take(token)) {
                err = "grammar: no token is allowed here";
                return false;
            }
            fixed.emplace_back(row, token);
            if (!propose(launch_accept_select(a.logits, nullptr, a.draft, a.T, a.sp, a.state, a.s), pn)) return false;
        } else {
            fixed.emplace_back(row, token);
        }
        p = pn;
        done = row + 1;
        mask_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (a.lp && a.lp->top >= 0) row_logprobs(a.logits, a.T, kVocabSize, pick, a.lp->top, a.lp->dev_record(a.seq), a.lp->scratch, a.s);
    launch_accept_commit(pick, a.draft, a.T, a.sp, a.state, a.d_out, a.mapped_out, a.s, a.miss_ctr, a.dead_from);
    return true;
}

}  // namespace bfuzed
