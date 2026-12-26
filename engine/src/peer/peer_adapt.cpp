// Adaptive placement of the second card's experts, engine side (peer_adapt.hpp).
#include "peer/peer_adapt.hpp"

#include <cmath>
#include <cstring>

#include "cache/pool_state.hpp"   // kPoolGids

namespace bfuzed::peer {
void PeerAdapt::init(PeerTier& peer, ExpertCache& cache, const LoadedModel& model, PeerPlacement placement, int32_t* d_peer_slot, PeerScrub* scrub,
                     const PeerAdaptOptions& options) {
    peer_ = &peer;
    cache_ = &cache;
    model_ = &model;
    placement_ = std::move(placement);
    d_peer_slot_ = d_peer_slot;
    scrub_ = scrub;
    opt_ = options;
    hold_.clear();
    next_ = options.every > 0 ? options.every : 0;
    in_gid_ = in_ram_ = -1;
}

int PeerAdapt::round(int32_t cycle, std::string& err) {
    next_ = cycle + opt_.every;
    if (!cache_->snapshot_tiers(snap_)) {
        err = "peer adapt: cannot read the tier tables";
        return -1;
    }
    ++rounds_;

    // use count of every expert as of the current window: a count only decays when its expert is used again, so it is brought up to date here
    const size_t n = static_cast<size_t>(kPoolGids);
    std::vector<float> usage(n);
    for (size_t g = 0; g < n; ++g) {
        const float age = static_cast<float>(snap_.window - snap_.last[g]);
        usage[g] = snap_.slow[g] * exp2f(-age * snap_.ish);
    }
    SwapInput in;
    in.n_gid = kPoolGids;
    in.usage = usage.data();
    in.main_slot = snap_.e2s.data();
    in.peer_slot = placement_.slots().data();
    in.hold = hold_.empty() ? nullptr : hold_.data();
    in.movable_gids = 40 * 256;   // the drafter's layer stays where it is
    in.max_swaps = opt_.max_swaps;
    std::vector<uint8_t> cand_cls, exp_cls;
    if (cache_->class_count() > 1) {   // experts of several sizes: a victim must be big enough for the slot the incoming expert leaves behind
        cand_cls.assign(n, 255);
        exp_cls.assign(n, 0);
        for (size_t g = 0; g < n; ++g) {
            if (snap_.ramix[g] >= 0) cand_cls[g] = static_cast<uint8_t>(cache_->ram_slot_class(snap_.ramix[g]));
            exp_cls[g] = static_cast<uint8_t>(cache_->expert_class(static_cast<int>(g)));
        }
        in.cand_slot_cls = cand_cls.data();
        in.exp_cls = exp_cls.data();
    }
    const std::vector<PeerSwap> plan = plan_peer_swaps(in);
    if (plan.empty()) return 0;

    // only swaps whose incoming expert has a RAM copy, in a slot the leaving expert fits in
    std::vector<PeerSwap> kept;
    for (const PeerSwap& s : plan) {
        const int ri = snap_.ramix[static_cast<size_t>(s.gid_in)];
        if (ri >= 0 && cache_->ram_slot_holds(ri, s.gid_out)) kept.push_back(s);
    }
    if (kept.empty()) return 0;

    const bool ok = execute_peer_swaps(*peer_, placement_, kept, *this, err);
    // every swap that was performed (also after a failure half-way) is entered in the planner's device table
    int moved = 0;
    for (const PeerSwap& s : kept) {
        if (placement_.slot_of(s.gid_in) != s.slot) continue;
        const int32_t none = -1, slot = s.slot;
        cudaMemcpy(d_peer_slot_ + s.gid_out, &none, sizeof none, cudaMemcpyHostToDevice);
        cudaMemcpy(d_peer_slot_ + s.gid_in, &slot, sizeof slot, cudaMemcpyHostToDevice);
        if (scrub_ != nullptr) scrub_->set_slot_gid(s.slot, s.gid_in);
        ++moved;
    }
    swaps_ += static_cast<uint64_t>(moved);
    return ok ? moved : -1;
}

bool PeerAdapt::read_incoming(int gid, std::vector<uint8_t>& blob, uint32_t& gu_off, uint32_t& dn_off, std::string& err) {
    const int ri = snap_.ramix[static_cast<size_t>(gid)];
    if (ri < 0) {
        err = "peer adapt: the incoming expert has no RAM copy";
        return false;
    }
    in_gid_ = gid;
    in_ram_ = ri;
    const auto& ent = model_->expert_table[static_cast<size_t>(gid)];
    const uint8_t* p = cache_->ram_blob_at(ri);
    blob.assign(p, p + ent.total_bytes);
    gu_off = ent.gu_offset;
    dn_off = ent.dn_offset;
    return true;
}

bool PeerAdapt::take_outgoing(int gid, const void* blob_in, uint32_t bytes, std::string& err) {
    const uint8_t* const blob = static_cast<const uint8_t*>(blob_in);
    if (in_ram_ < 0) {
        err = "peer adapt: no RAM slot for the leaving expert";
        return false;
    }
    if (!cache_->ram_slot_holds(in_ram_, gid) || bytes > cache_->ram_slot_bytes(in_ram_)) {
        err = "peer adapt: RAM slot class cannot hold the leaving expert";
        return false;
    }
    // the peer's copy must be intact before it becomes the only one
    if (!model_->check_expert_blob(gid, blob, err)) return false;
    std::memcpy(const_cast<uint8_t*>(cache_->ram_blob_at(in_ram_)), blob, bytes);
    if (!cache_->reassign_ram_slot(in_ram_, in_gid_, gid)) {
        err = "peer adapt: cannot switch the RAM slot";
        return false;
    }
    in_gid_ = in_ram_ = -1;
    return true;
}

uint32_t PeerAdapt::blob_bytes(int gid) const { return model_->expert_table[static_cast<size_t>(gid)].total_bytes; }

}  // namespace bfuzed::peer
