#pragma once
// The second card's side of the expert tier: its expert arena, the pinned ring block, one CUDA graph per window size, and the host thread
// ("driver") that launches a graph for every ring the main card rings in. Protocol: peer_ring.hpp, kernels: peer_window.hpp.
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "cache/expert_pool.hpp"
#include "peer/peer_ring.hpp"
#include "peer/peer_window.hpp"
#include "util/activity.hpp"
#include "window/window_ops.hpp"

namespace bfuzed::peer {
class PeerTier {
public:
    struct Config {
        int device = 1;        // the peer card
        int main_device = 0;
        int n_slots = 0;       // expert slots of the peer's arena
        uint64_t stride = 0;   // bytes per slot
        uint8_t codec = 0;     // ExpertCodec of the model's routed experts
        Activity* activity = nullptr;   // whether requests run: nobody rings while none does, and the driver sleeps. Null: they always do
    };

    PeerTier() = default;
    ~PeerTier();
    PeerTier(const PeerTier&) = delete;
    PeerTier& operator=(const PeerTier&) = delete;

    // Everything that can fail fails here, before the driver exists. On a failure the tier is closed again.
    bool open(const Config& cfg, std::string& err);
    void close();
    bool is_open() const { return device_ >= 0; }

    // ---- the experts of the arena (only at quiescent points, except copy_slot_out) ----
    bool put_expert(int slot, const void* blob, uint64_t bytes, uint32_t gu_off, uint32_t dn_off, std::string& err);
    bool wait_idle(std::string& err);
    bool read_expert(int slot, void* dst, uint64_t bytes, std::string& err);
    bool copy_slot_out(int slot, void* dst, uint64_t bytes, std::string& err);   // safe while rings run: own stream, own mutex
    bool replace_expert(int slot, const void* blob, uint64_t bytes, uint32_t gu_off, uint32_t dn_off, std::string& err);

    // ---- ring ----
    bool start(std::string& err);                   // starts the driver thread
    void stop();
    void set_active(bool on);                       // an inactive driver does not burn a core
    void reset_ring(uint32_t base);                 // only while the driver is not running: seq = done = base
    void release_waiters();                         // writes the release value into the done word: every wait of the main card ends at once
    PeerLink main_link() const { return main_link_; }   // the block as the main card sees it

    int device() const { return device_; }
    const uint8_t* arena() const { return arena_; }
    int n_slots() const { return cfg_.n_slots; }
    uint64_t stride() const { return cfg_.stride; }
    uint8_t codec() const { return cfg_.codec; }
    bool lost() const { return lost_.load(); }
    std::string lost_reason() const;
    uint32_t bad_slots() const;
    std::string describe_host() const;   // the block and the driver's history, no device memory
    std::string describe() const;        // describe_host() plus the peer card's own state

private:
    void drive();                         // the driver thread
    void mark_lost(const std::string& why);

    Config cfg_{};
    int device_ = -1;

    // pinned host block both cards map
    void* block_ = nullptr;
    PeerLink main_link_{};
    PeerLink host_link_{};   // the same block through the host's own pointer

    // peer card
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;
    uint8_t* arena_ = nullptr;
    uint32_t* slot_table_ = nullptr;   // [2 * n_slots]: gate/up offsets, then down offsets
    float* rows_ = nullptr;            // [8][2048] ingested rows
    float* results_ = nullptr;         // [64][2048] expert outputs
    PeerCurrent* cur_ = nullptr;
    unsigned int* counter_ = nullptr;
    WindowScratch scratch_{};
    bool scratch_made_ = false;
    ExpertGroups groups_{};
    bool groups_made_ = false;
    PeerExec exec_{};
    cudaGraphExec_t graphs_[kPeerMaxRows] = {};
    std::mutex copy_mu_;

    // driver
    std::thread thread_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> lost_{false};
    std::string lost_reason_;
    std::atomic<uint32_t> last_ring_{0};
    std::atomic<uint64_t> served_{0};   // rings launched successfully
    std::atomic<uint64_t> recorded_{0}; // launches written to the history (a failed launch is recorded too)
    // the last 8 launches: ring, when the doorbell was noticed, when the graph launch returned (steady clock, ms); slot = launch count mod 8
    static constexpr int kHistory = 8;
    std::atomic<uint32_t> hist_ring_[kHistory] = {};
    std::atomic<double> hist_seen_ms_[kHistory] = {};
    std::atomic<double> hist_launched_ms_[kHistory] = {};
};

}  // namespace bfuzed::peer
