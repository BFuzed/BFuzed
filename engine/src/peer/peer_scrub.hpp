#pragma once
// Background integrity scan of the experts the second card owns, and repair of a confirmed damaged blob from the model file.
// The peer's experts have no RAM copy, so a flipped bit there has no other home to heal from.
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "model_loader.hpp"
#include "peer/peer_tier.hpp"

namespace bfuzed::peer {
class PeerScrub {
public:
    PeerScrub() = default;
    ~PeerScrub();
    PeerScrub(const PeerScrub&) = delete;
    PeerScrub& operator=(const PeerScrub&) = delete;

    // gid_of_slot[slot] = the expert in that peer slot (-1 = empty); slots_per_s <= 0 means 250. `activity`: whether requests run (null: always); `wake`: damage waits for apply_repairs(), the engine's thread may
    // be asleep (called from the scan).
    void init(PeerTier& peer, const LoadedModel& model, std::vector<int> gid_of_slot, int slots_per_s, Activity* activity = nullptr, std::function<void()> wake = nullptr);
    void start();   // the paced background scan, which rests as the one of the main card does (ScrubPass); does nothing when it already runs or there are no slots
    void stop();    // restartable
    bool repair_pending() const { return pending_.load() != 0; }
    bool verify();  // every slot once, as fast as it goes, while no request runs; false: something there is not what it was. True where the scan does not run
    // PRECONDITION: no ring in flight and nothing else uses the peer's slots. Returns the number of slots rewritten.
    int apply_repairs();
    void set_slot_gid(int slot, int gid);   // after a swap; ignored outside [0, slots)

    uint64_t events() const { return events_.load(); }      // damage confirmed

private:
    bool check_slot(int slot);
    void run();
    int gid_at(int slot);

    PeerTier* peer_ = nullptr;
    const LoadedModel* model_ = nullptr;
    std::vector<int> gid_;
    int rate_ = 250;

    std::mutex mu_;   // gid_ and repairs_
    std::vector<int> repairs_;
    std::atomic<size_t> pending_{0};
    std::thread thread_;
    Activity always_;
    Activity* activity_ = &always_;
    std::function<void()> wake_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> asked_{0}, answered_{0};   // verify()
    std::atomic<uint64_t> scanned_{0}, events_{0}, repaired_{0};
};

}  // namespace bfuzed::peer
