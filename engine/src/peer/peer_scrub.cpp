// Peer card integrity scan and repair (peer_scrub.hpp).
#include "peer/peer_scrub.hpp"
#include "memory/scrub_pass.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace bfuzed::peer {
PeerScrub::~PeerScrub() { stop(); }

void PeerScrub::init(PeerTier& peer, const LoadedModel& model, std::vector<int> gid_of_slot, int slots_per_s, Activity* activity, std::function<void()> wake) {
    stop();
    activity_ = activity ? activity : &always_;
    wake_ = std::move(wake);
    peer_ = &peer;
    model_ = &model;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gid_ = std::move(gid_of_slot);
        repairs_.clear();
    }
    pending_ = 0;
    rate_ = slots_per_s > 0 ? slots_per_s : 250;
}

int PeerScrub::gid_at(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && static_cast<size_t>(slot) < gid_.size() ? gid_[static_cast<size_t>(slot)] : -1;
}

void PeerScrub::set_slot_gid(int slot, int gid) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot >= 0 && static_cast<size_t>(slot) < gid_.size()) gid_[static_cast<size_t>(slot)] = gid;
}

// Checks one slot against the checksum sidecar. Damage counts only when a second copy-out of the same slot is bad as well: one bad copy is a bad
// transfer, not damage.
bool PeerScrub::check_slot(int slot) {
    const int gid = gid_at(slot);
    if (gid < 0 || static_cast<size_t>(gid) >= model_->expert_table.size()) return false;
    ++scanned_;
    const auto& ent = model_->expert_table[static_cast<size_t>(gid)];
    std::vector<uint8_t> blob(ent.total_bytes);
    std::string err;
    if (!peer_->copy_slot_out(slot, blob.data(), ent.total_bytes, err)) return false;
    if (model_->check_expert_blob(gid, blob.data(), err)) return false;
    if (!peer_->copy_slot_out(slot, blob.data(), ent.total_bytes, err) || model_->check_expert_blob(gid, blob.data(), err)) return false;
    ++events_;
    console::detail("  [peer scrub] confirmed damage in expert L%d E%d (peer slot %d)\n", gid / 256, gid % 256, slot);
    {
        std::lock_guard<std::mutex> lk(mu_);
        repairs_.push_back(slot);   // a slot may be queued twice
        pending_ = repairs_.size();
    }
    if (wake_) wake_();
    return true;
}

void PeerScrub::start() {
    if (thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (gid_.empty()) return;
    }
    stop_ = false;
    thread_ = std::thread([this] { run(); });
}

void PeerScrub::stop() {
    stop_ = true;
    activity_->wake();
    if (thread_.joinable()) thread_.join();
}

bool PeerScrub::verify() {
    if (!thread_.joinable()) return true;
    const uint64_t before = events_.load(), ask = ++asked_;
    activity_->wake();
    activity_->wait([&] { return answered_.load() >= ask || stop_.load(); });
    return events_.load() == before;
}

void PeerScrub::run() {
    const auto seconds = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const auto stopped = [this] { return stop_.load(); };
    double next = seconds();
    size_t slot = 0, n = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        n = gid_.size();                                      // swaps change what lies in a slot, never how many there are
    }
    ScrubPass pass;
    while (!stop_.load()) {
        const bool working = activity_->working();
        const uint64_t begun = activity_->begun();
        if (const uint64_t ask = asked_.load(); ask != answered_.load()) {
            for (size_t s = 0; s < n && !stop_.load(); ++s)
                if (check_slot(static_cast<int>(s))) break;
            answered_ = ask;
            activity_->wake();
            continue;
        }
        if (!pass.due(*activity_, slot > 0, seconds())) {
            pass.work = begun;
            activity_->wait([&] { return stop_.load() || activity_->begun() != begun || asked_.load() != answered_.load(); });
            activity_->wait([&] { return stop_.load() || !activity_->working(); }, kScrubBehind);
            next = seconds();
            continue;
        }
        if (!slot) pass.begin(*activity_, seconds());
        check_slot(static_cast<int>(slot));
        slot = (slot + 1) % n;
        next = std::max(next + 1.0 / rate_ / (working ? 1 : kScrubRestSpeed), seconds());                             // fell behind: no catch-up
        if (const double left = next - seconds(); left > 0) activity_->wait(stopped, left);
    }
}

int PeerScrub::apply_repairs() {
    std::vector<int> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        todo.swap(repairs_);
        pending_ = 0;
    }
    int done = 0;
    for (const int slot : todo) {
        const int gid = gid_at(slot);
        if (gid < 0 || static_cast<size_t>(gid) >= model_->expert_table.size()) continue;
        const auto& ent = model_->expert_table[static_cast<size_t>(gid)];
        std::vector<uint8_t> blob(ent.total_bytes);
        std::string err;
        if (!peer_->copy_slot_out(slot, blob.data(), ent.total_bytes, err) || !model_->check_or_heal_expert_blob(gid, blob.data(), err)) {
            console::detail("  [peer scrub] layer %d, expert %d: %s\n", gid / 256, gid % 256, console::reason(err));
            console::problem("A damaged weight in the second GPU could not be repaired: load the model again\n");
            continue;
        }
        if (peer_->replace_expert(slot, blob.data(), ent.total_bytes, ent.gu_offset, ent.dn_offset, err)) {
            ++repaired_;
            ++done;
            console::detail("  [peer scrub] layer %d, expert %d: repaired\n", gid / 256, gid % 256);
            console::warn("A damaged weight in the second GPU was repaired from the model file\n");
        }
    }
    return done;
}

}  // namespace bfuzed::peer
