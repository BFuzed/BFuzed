// The peer card's tier: arena, ring block, graphs and the driver thread (peer_tier.hpp).
#include "peer/peer_tier.hpp"

#include <chrono>
#include <cstring>
#include <immintrin.h>

#include "cache/pool_state.hpp"   // alloc_expert_groups

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace bfuzed::peer {
namespace {
bool cu_fail(std::string& err, const char* what, cudaError_t e) {
    err = std::string("peer tier: ") + what + ": " + cudaGetErrorString(e);
    cudaGetLastError();   // the runtime's sticky error must not leak into the caller's next check
    return false;
}

double steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr uint32_t kSpins = 20000;                            // looks at the doorbell without a pause
void relax(uint32_t& idle) {
    ++idle;
    if (idle < kSpins) {
        _mm_pause();
    } else if (idle < 200000) {
#ifdef _WIN32
        SwitchToThread();
#else
        std::this_thread::yield();
#endif
    } else {
#ifdef _WIN32
        Sleep(0);
#else
        std::this_thread::yield();
#endif
    }
}

const volatile uint32_t* progress_at(void* block) {
    return reinterpret_cast<const volatile uint32_t*>(static_cast<uint8_t*>(block) + kRingOffProgress);
}

}  // namespace

PeerTier::~PeerTier() { close(); }

// ---------------------------------------------------------------------------------------------------------------------
// open / close
// ---------------------------------------------------------------------------------------------------------------------
bool PeerTier::open(const Config& cfg, std::string& err) {
    close();
    if (cfg.n_slots <= 0 || cfg.stride == 0) {
        err = "peer tier: no slots";
        return false;
    }
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) return cu_fail(err, "cudaGetDeviceCount", e);
    if (cfg.device < 0 || cfg.device >= count || cfg.main_device < 0 || cfg.main_device >= count) {
        err = "peer tier: device index outside the " + std::to_string(count) + " visible devices";
        return false;
    }
    cfg_ = cfg;
    stop_ = false;
    lost_ = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        lost_reason_.clear();
    }
    served_ = 0;
    recorded_ = 0;
    last_ring_ = 0;
    device_ = cfg.device;   // from here on close() releases whatever was taken

    const auto fail = [&](const char* what, cudaError_t ce) {
        cu_fail(err, what, ce);
        close();
        return false;
    };

    // the block both cards map
    {
        OnDevice on(cfg.main_device);
        if ((e = cudaHostAlloc(&block_, kPeerMappedBytes, cudaHostAllocPortable | cudaHostAllocMapped)) != cudaSuccess) {
            block_ = nullptr;
            return fail("ring memory", e);
        }
        std::memset(block_, 0, kPeerMappedBytes);
        void* dp = nullptr;
        if ((e = cudaHostGetDevicePointer(&dp, block_, 0)) != cudaSuccess) return fail("ring pointer (main card)", e);
        main_link_ = peer_link_at(dp);
        host_link_ = peer_link_at(block_);
    }

    OnDevice on(cfg.device);
    {
        void* dp = nullptr;
        if ((e = cudaHostGetDevicePointer(&dp, block_, 0)) != cudaSuccess) return fail("ring pointer (peer)", e);
        exec_.link = peer_link_at(dp);
    }
    {
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);   // the peer's kernels must not queue behind anything else of their card
        if ((e = cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest)) != cudaSuccess) return fail("stream", e);
        if ((e = cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking)) != cudaSuccess) return fail("copy stream", e);
    }
    const size_t n = static_cast<size_t>(cfg.n_slots);
    if ((e = cudaMalloc(reinterpret_cast<void**>(&arena_), n * cfg.stride)) != cudaSuccess) { arena_ = nullptr; return fail("arena", e); }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&slot_table_), 2 * n * sizeof(uint32_t))) != cudaSuccess) { slot_table_ = nullptr; return fail("slot table", e); }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&rows_), sizeof(float) * kPeerMaxRows * kPeerRowFloats)) != cudaSuccess) { rows_ = nullptr; return fail("rows", e); }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&results_), sizeof(float) * kPeerMaxEntries * kPeerRowFloats)) != cudaSuccess) { results_ = nullptr; return fail("results", e); }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&cur_), sizeof(PeerCurrent))) != cudaSuccess) { cur_ = nullptr; return fail("ring state", e); }
    if ((e = cudaMalloc(reinterpret_cast<void**>(&counter_), sizeof(unsigned int))) != cudaSuccess) { counter_ = nullptr; return fail("counter", e); }
    if ((e = cudaMemset(slot_table_, 0, 2 * n * sizeof(uint32_t))) != cudaSuccess) return fail("slot table", e);
    if ((e = cudaMemset(rows_, 0, sizeof(float) * kPeerMaxRows * kPeerRowFloats)) != cudaSuccess) return fail("rows", e);
    if ((e = cudaMemset(cur_, 0, sizeof(PeerCurrent))) != cudaSuccess) return fail("ring state", e);
    if ((e = cudaMemset(counter_, 0, sizeof(unsigned int))) != cudaSuccess) return fail("counter", e);
    if ((e = cudaMemset(results_, 0, sizeof(float) * kPeerMaxEntries * kPeerRowFloats)) != cudaSuccess) return fail("results", e);

    if (!window_scratch_create(scratch_)) {
        err = "peer tier: window scratch";
        close();
        return false;
    }
    scratch_made_ = true;
    if (!alloc_expert_groups(groups_, err)) {
        close();
        return false;
    }
    groups_made_ = true;
    groups_.codec = cfg.codec;

    exec_.arena = arena_;
    exec_.stride = cfg.stride;
    exec_.n_slots = cfg.n_slots;
    exec_.slot_gu_off = slot_table_;
    exec_.slot_dn_off = slot_table_ + n;
    exec_.x = rows_;
    exec_.groups = groups_.groups;
    exec_.n_groups = groups_.n_groups;
    exec_.parts = results_;
    exec_.cur = cur_;
    exec_.arrive = counter_;
    exec_.codec = cfg.codec;

    // Every kernel the peer will run is loaded now: a lazy first launch loads code through the copy engine and would wait behind a running kernel.
    if (!preload_peer_kernels(err)) {
        close();
        return false;
    }
    {
        const WindowScratchScope scope(&scratch_);
        for (int T = 1; T <= kPeerMaxRows; ++T) win_experts(groups_, 0, rows_, results_, T, stream_);   // no groups: exits at once, loads the instantiations
        if ((e = cudaGetLastError()) != cudaSuccess) return fail("warm-up", e);
        if ((e = cudaStreamSynchronize(stream_)) != cudaSuccess) return fail("warm-up", e);
    }

    // one graph per window size: ingest, the expert kernels, scatter
    for (int T = 1; T <= kPeerMaxRows; ++T) {
        if ((e = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal)) != cudaSuccess) return fail("begin capture", e);
        {
            const WindowScratchScope scope(&scratch_);
            launch_peer_ingest(exec_, T, stream_);
            win_experts(groups_, 0, rows_, results_, T, stream_);
            launch_peer_scatter(exec_, stream_);
        }
        cudaGraph_t g = nullptr;
        if ((e = cudaStreamEndCapture(stream_, &g)) != cudaSuccess) return fail("end capture", e);
        e = cudaGraphInstantiate(&graphs_[T - 1], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) {
            graphs_[T - 1] = nullptr;
            return fail("graph", e);
        }
    }
    return true;
}

void PeerTier::close() {
    stop();
    if (device_ >= 0) {
        {
            OnDevice on(device_);
            if (stream_) cudaStreamSynchronize(stream_);
            for (auto& g : graphs_) {
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
            }
            if (stream_) cudaStreamDestroy(stream_);
            if (copy_stream_) cudaStreamDestroy(copy_stream_);
            stream_ = nullptr;
            copy_stream_ = nullptr;
            if (groups_made_) free_expert_groups(groups_);
            if (scratch_made_) window_scratch_destroy(scratch_);
            groups_made_ = false;
            scratch_made_ = false;
            groups_ = {};
            scratch_ = {};
            cudaFree(arena_);
            cudaFree(slot_table_);
            cudaFree(rows_);
            cudaFree(results_);
            cudaFree(cur_);
            cudaFree(counter_);
            arena_ = nullptr;
            slot_table_ = nullptr;
            rows_ = nullptr;
            results_ = nullptr;
            cur_ = nullptr;
            counter_ = nullptr;
        }
        if (block_) cudaFreeHost(block_);
        block_ = nullptr;
    }
    device_ = -1;
    main_link_ = PeerLink{};
    host_link_ = PeerLink{};
    exec_ = PeerExec{};
    cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------------
// the experts of the arena
// ---------------------------------------------------------------------------------------------------------------------
bool PeerTier::put_expert(int slot, const void* blob, uint64_t bytes, uint32_t gu_off, uint32_t dn_off, std::string& err) {
    if (device_ < 0 || slot < 0 || slot >= cfg_.n_slots || bytes > cfg_.stride) {
        err = "peer tier: put_expert out of range";
        return false;
    }
    OnDevice on(device_);
    cudaError_t e = cudaMemcpy(arena_ + static_cast<size_t>(slot) * cfg_.stride, blob, static_cast<size_t>(bytes), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return cu_fail(err, "expert upload", e);
    e = cudaMemcpy(slot_table_ + slot, &gu_off, sizeof gu_off, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(slot_table_ + cfg_.n_slots + slot, &dn_off, sizeof dn_off, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return cu_fail(err, "slot table", e);
    return true;
}

bool PeerTier::wait_idle(std::string& err) {
    if (device_ < 0) {
        err = "peer tier: not open";
        return false;
    }
    OnDevice on(device_);
    const cudaError_t e = cudaStreamSynchronize(stream_);
    return e == cudaSuccess ? true : cu_fail(err, "wait for the peer", e);
}

bool PeerTier::read_expert(int slot, void* dst, uint64_t bytes, std::string& err) {
    if (device_ < 0 || slot < 0 || slot >= cfg_.n_slots || bytes > cfg_.stride) {
        err = "peer tier: read_expert out of range";
        return false;
    }
    OnDevice on(device_);
    cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) return cu_fail(err, "wait for the peer", e);
    e = cudaMemcpy(dst, arena_ + static_cast<size_t>(slot) * cfg_.stride, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost);
    return e == cudaSuccess ? true : cu_fail(err, "expert read-back", e);
}

bool PeerTier::copy_slot_out(int slot, void* dst, uint64_t bytes, std::string& err) {
    if (device_ < 0 || slot < 0 || slot >= cfg_.n_slots || bytes > cfg_.stride) {
        err = "peer tier: copy_slot_out out of range";
        return false;
    }
    std::lock_guard<std::mutex> lk(copy_mu_);
    OnDevice on(device_);
    cudaError_t e = cudaMemcpyAsync(dst, arena_ + static_cast<size_t>(slot) * cfg_.stride, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, copy_stream_);
    if (e == cudaSuccess) e = cudaStreamSynchronize(copy_stream_);
    return e == cudaSuccess ? true : cu_fail(err, "slot copy", e);
}

bool PeerTier::replace_expert(int slot, const void* blob, uint64_t bytes, uint32_t gu_off, uint32_t dn_off, std::string& err) {
    return wait_idle(err) && put_expert(slot, blob, bytes, gu_off, dn_off, err);
}

// ---------------------------------------------------------------------------------------------------------------------
// ring control
// ---------------------------------------------------------------------------------------------------------------------

void PeerTier::reset_ring(uint32_t base) {
    if (block_ == nullptr || thread_.joinable()) return;
    *host_link_.seq = base;
    *host_link_.done = base;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_ring_ = base;
}

bool PeerTier::start(std::string& err) {
    if (device_ < 0) {
        err = "peer tier: not open";
        return false;
    }
    if (thread_.joinable()) return true;
    stop_ = false;
    thread_ = std::thread([this] { drive(); });
    return true;
}

void PeerTier::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (cfg_.activity) cfg_.activity->wake();
    if (thread_.joinable()) thread_.join();
}

void PeerTier::set_active(bool on) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_ = on;
    }
    cv_.notify_all();
}

std::string PeerTier::lost_reason() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lost_reason_;
}

void PeerTier::mark_lost(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        lost_reason_ = why;
    }
    lost_ = true;
    release_waiters();
}

void PeerTier::release_waiters() {
    if (block_ == nullptr) return;
    *host_link_.done = kPeerRelease;   // ends every wait of the main card
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// ---------------------------------------------------------------------------------------------------------------------
// driver thread
// ---------------------------------------------------------------------------------------------------------------------
void PeerTier::drive() {
    cudaSetDevice(device_);
    uint32_t last = last_ring_.load();
    uint32_t idle = 0;
    while (!stop_.load()) {
        if (!active_.load()) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stop_.load() || active_.load(); });
            continue;
        }
        const uint32_t seq = *host_link_.seq;
        if (seq == kPeerRelease) break;
        if (seq != last && ring_reached(seq, next_ring(last))) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t T = *reinterpret_cast<const volatile uint32_t*>(&host_link_.hdr->T);
            if (T < 1 || T > static_cast<uint32_t>(kPeerMaxRows)) {
                mark_lost("ring with an invalid row count");
                break;
            }
            if (seq != next_ring(last)) {
                mark_lost("ring numbers out of sequence");
                break;
            }
            const double seen = steady_ms();
            const cudaError_t e = cudaGraphLaunch(graphs_[T - 1], stream_);
            const double launched = steady_ms();
            const size_t at = static_cast<size_t>(recorded_.load() % kHistory);
            hist_ring_[at] = seq;
            hist_seen_ms_[at] = seen;
            hist_launched_ms_[at] = launched;
            ++recorded_;
            if (e != cudaSuccess) {
                mark_lost(std::string("peer graph launch: ") + cudaGetErrorString(e));
                break;
            }
            last = seq;
            last_ring_ = seq;
            ++served_;
            idle = 0;
        } else if (idle >= kSpins && cfg_.activity && !cfg_.activity->working()) {
            cfg_.activity->wait([this] { return stop_.load() || cfg_.activity->working(); });
            idle = 0;
        } else {
            relax(idle);
        }
    }
    cudaStreamSynchronize(stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess && !stop_.load()) mark_lost(std::string("peer card: ") + cudaGetErrorString(e));
}

// ---------------------------------------------------------------------------------------------------------------------
// diagnostics
// ---------------------------------------------------------------------------------------------------------------------
uint32_t PeerTier::bad_slots() const {
    if (device_ < 0) return 0;
    OnDevice on(device_);
    uint32_t v = 0;
    cudaMemcpy(&v, &cur_->bad_slots, sizeof v, cudaMemcpyDeviceToHost);
    return v;
}

std::string PeerTier::describe_host() const {
    if (block_ == nullptr) return "peer not open";
    const volatile uint32_t* prog = progress_at(block_);
    const uint64_t n = recorded_.load();
    const volatile PeerRingHdr* h = host_link_.hdr;
    std::string s = "progress (ingested " + std::to_string(prog[0]) + ", scatter " + std::to_string(prog[1]) + "), seq " +
                    std::to_string(*host_link_.seq) + ", done " + std::to_string(*host_link_.done) + ", rings served " + std::to_string(served_.load()) +
                    ", header ring " + std::to_string(h->ring) + " T " + std::to_string(h->T) + " groups " + std::to_string(h->n_groups) +
                    ", bad slots " + std::to_string(bad_slots());
    s += ", last launches (ring: launch call ms, gap to previous ring ms):";
    const uint64_t shown = n < 6 ? n : 6;
    for (uint64_t i = n - shown; i < n; ++i) {
        const size_t at = static_cast<size_t>(i % kHistory);
        const double seen = hist_seen_ms_[at].load();
        const double launched = hist_launched_ms_[at].load();
        const double previous = i > 0 ? hist_seen_ms_[static_cast<size_t>((i - 1) % kHistory)].load() : seen;   // the very first ring has no gap
        s += " " + std::to_string(hist_ring_[at].load()) + ": " + std::to_string(launched - seen) + " ms, +" + std::to_string(seen - previous) + ";";
    }
    if (lost_.load()) s += ", lost: " + lost_reason();
    s += ", peer stream ";
    if (stream_ == nullptr) {
        s += "idle";
    } else {
        OnDevice on(device_);
        const cudaError_t q = cudaStreamQuery(stream_);
        s += q == cudaSuccess ? "idle" : q == cudaErrorNotReady ? "still running" : cudaGetErrorString(q);
        if (q != cudaSuccess && q != cudaErrorNotReady) cudaGetLastError();
    }
    return s;
}

std::string PeerTier::describe() const {
    std::string s = describe_host();
    if (device_ >= 0 && cur_ != nullptr) {
        PeerCurrent c{};
        OnDevice on(device_);
        cudaMemcpy(&c, cur_, sizeof c, cudaMemcpyDeviceToHost);
        s += ", peer: ingested ring " + std::to_string(c.ring) + " T " + std::to_string(c.T) + " mask0 " + std::to_string(static_cast<unsigned>(c.peer_mask[0])) +
             ", raised " + std::to_string(c.done_ring) + ", last scatter arrived " + std::to_string(c.diag[0]) + "/" + std::to_string(c.diag[1]) +
             " entries " + std::to_string(c.diag[2]) + " ring " + std::to_string(c.diag[3]);
    }
    return s;
}

}  // namespace bfuzed::peer
