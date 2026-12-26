// Tail bookkeeping of the VRAM pool (memory/slot_ledger.hpp).
#include "memory/slot_ledger.hpp"

#include <algorithm>

namespace bfuzed {
OwnerId SlotLedger::create_owner(const std::string& tag, Placement p) {
    const OwnerId id = next_++;
    Owner o;
    o.tag = tag;
    o.placement = p;
    owners_[id] = o;
    return id;
}

bool SlotLedger::destroy_owner(OwnerId o) {
    auto it = owners_.find(o);
    if (it == owners_.end() || it->second.slots != 0) return false;
    owners_.erase(it);
    return true;
}

Placement SlotLedger::placement(OwnerId o) const {
    auto it = owners_.find(o);
    return it == owners_.end() ? Placement::Movable : it->second.placement;
}

const std::string& SlotLedger::tag(OwnerId o) const {
    static const std::string none;
    auto it = owners_.find(o);
    return it == owners_.end() ? none : it->second.tag;
}

bool SlotLedger::acquire(OwnerId o, int count, std::vector<int>& out, int& grown_from, std::string& err) {
    out.clear();
    grown_from = high_water_;
    auto it = owners_.find(o);
    if (it == owners_.end()) { err = "slot ledger: unknown owner"; return false; }
    if (count < 0) { err = "slot ledger: negative count"; return false; }
    if (taken_ + count > max_slots_) {
        err = "slot ledger: need " + std::to_string(taken_ + count) + " slots in total (have " + std::to_string(taken_) + ", +" +
              std::to_string(count) + "), at most " + std::to_string(max_slots_) + " can be given";
        return false;
    }
    int left = count;
    for (int p = 0; p < high_water_ && left > 0; ++p) {
        if (pos_owner_[static_cast<size_t>(p)] == 0) {
            pos_owner_[static_cast<size_t>(p)] = o;
            out.push_back(p);
            --left;
        }
    }
    while (left > 0) {
        pos_owner_.push_back(o);
        out.push_back(high_water_++);
        --left;
    }
    it->second.slots += count;
    taken_ += count;
    return true;
}

int SlotLedger::release_positions(OwnerId o, const std::vector<int>& positions) {
    auto it = owners_.find(o);
    if (it == owners_.end()) return 0;
    int n = 0;
    for (int p : positions) {
        if (p >= 0 && p < high_water_ && pos_owner_[static_cast<size_t>(p)] == o) {
            pos_owner_[static_cast<size_t>(p)] = 0;
            ++n;
        }
    }
    it->second.slots -= n;
    taken_ -= n;
    return n;
}

std::vector<int> SlotLedger::release_owner(OwnerId o) {
    std::vector<int> freed;
    auto it = owners_.find(o);
    if (it == owners_.end()) return freed;
    for (int p = 0; p < high_water_; ++p) {
        if (pos_owner_[static_cast<size_t>(p)] == o) {
            pos_owner_[static_cast<size_t>(p)] = 0;
            freed.push_back(p);
        }
    }
    taken_ -= it->second.slots;
    it->second.slots = 0;
    return freed;
}

bool SlotLedger::merge_owner(OwnerId from, OwnerId to, std::string& err) {
    auto a = owners_.find(from), b = owners_.find(to);
    if (a == owners_.end() || b == owners_.end()) { err = "slot ledger: unknown owner"; return false; }
    if (from == to) return true;
    if (a->second.placement != b->second.placement) { err = "slot ledger: owners of different placement cannot be merged"; return false; }
    for (OwnerId& x : pos_owner_) if (x == from) x = to;
    b->second.slots += a->second.slots;
    a->second.slots = 0;
    return true;
}

int SlotLedger::trailing_free() const {
    int n = 0;
    for (int p = high_water_ - 1; p >= 0 && pos_owner_[static_cast<size_t>(p)] == 0; --p) ++n;
    return n;
}

int SlotLedger::trim(int min_free) {
    const int n = trailing_free();
    if (n == 0 || n < min_free) return 0;
    high_water_ -= n;
    pos_owner_.resize(static_cast<size_t>(high_water_));
    return n;
}

bool SlotLedger::plan_lend(int n, ResizePlan& out) const {
    out = ResizePlan{};
    if (n <= 0) return false;
    std::vector<int> zone_owned, holes_below;
    for (int p = 0; p < std::min(n, high_water_); ++p)
        if (pos_owner_[static_cast<size_t>(p)] != 0) zone_owned.push_back(p);
    for (int p = n; p < high_water_; ++p)
        if (pos_owner_[static_cast<size_t>(p)] == 0) holes_below.push_back(p);
    const int base = std::max(high_water_, n);   // first position below the taken region that is not in the zone
    int fresh = std::max(0, static_cast<int>(zone_owned.size()) - static_cast<int>(holes_below.size()));
    int next_fresh = base;
    size_t hi = 0;
    for (int from : zone_owned) {
        int to;
        if (hi < holes_below.size()) to = holes_below[hi++];
        else to = next_fresh++;
        out.moves.push_back(Move{from, to});
    }
    const int dest_end = base + fresh;
    out.take_from = high_water_;
    out.take_to = std::max(dest_end, high_water_);
    out.new_high_water = dest_end - n;
    if (out.new_high_water < 0) out.new_high_water = 0;
    // a region whose positions all stay put keeps its size minus the zone
    if (fresh == 0 && high_water_ > n) out.new_high_water = high_water_ - n;
    return true;
}

void SlotLedger::apply_lend(int n, const ResizePlan& plan) {
    std::vector<OwnerId> next(static_cast<size_t>(std::max(plan.new_high_water, 0)), 0);
    auto put = [&](int old_pos, OwnerId o) {
        const int q = old_pos - n;
        if (q >= 0 && q < static_cast<int>(next.size())) next[static_cast<size_t>(q)] = o;
    };
    for (int p = n; p < high_water_; ++p) put(p, pos_owner_[static_cast<size_t>(p)]);
    for (const Move& m : plan.moves) put(m.to, pos_owner_[static_cast<size_t>(m.from)]);
    // positions of the zone that were owned and are neither moved nor inside the new region cannot exist: every owned one moved
    int taken = 0;
    for (OwnerId o : next) taken += o != 0;
    pos_owner_ = std::move(next);
    high_water_ = static_cast<int>(pos_owner_.size());
    // owners' slot counts are unchanged (every owned slot moved); `taken_` follows the new content
    taken_ = taken;
}

void SlotLedger::plan_unlend(int n, ResizePlan& out) const {
    out = ResizePlan{};
    // owned positions in the new numbering (old p -> p + n), highest first: they fill the new top positions 0..n-1
    std::vector<int> owned;
    for (int p = high_water_ - 1; p >= 0; --p)
        if (pos_owner_[static_cast<size_t>(p)] != 0) owned.push_back(p + n);
    const int m = std::min(n, static_cast<int>(owned.size()));
    for (int j = 0; j < m; ++j) out.moves.push_back(Move{owned[static_cast<size_t>(j)], j});
    // the new region: old positions shifted by n, the moved ones relocated
    std::vector<OwnerId> next(static_cast<size_t>(n + high_water_), 0);
    for (int p = 0; p < high_water_; ++p) next[static_cast<size_t>(p + n)] = pos_owner_[static_cast<size_t>(p)];
    for (const Move& mv : out.moves) {
        next[static_cast<size_t>(mv.to)] = next[static_cast<size_t>(mv.from)];
        next[static_cast<size_t>(mv.from)] = 0;
    }
    int hw = static_cast<int>(next.size());
    while (hw > 0 && next[static_cast<size_t>(hw - 1)] == 0) --hw;
    out.new_high_water = hw;
}

void SlotLedger::apply_unlend(int n, const ResizePlan& plan) {
    std::vector<OwnerId> next(static_cast<size_t>(n + high_water_), 0);
    for (int p = 0; p < high_water_; ++p) next[static_cast<size_t>(p + n)] = pos_owner_[static_cast<size_t>(p)];
    for (const Move& mv : plan.moves) {
        next[static_cast<size_t>(mv.to)] = next[static_cast<size_t>(mv.from)];
        next[static_cast<size_t>(mv.from)] = 0;
    }
    next.resize(static_cast<size_t>(plan.new_high_water));
    pos_owner_ = std::move(next);
    high_water_ = plan.new_high_water;
}

void SlotLedger::apply_compact(const ResizePlan& plan) {
    for (const Move& mv : plan.moves) {
        if (mv.from < 0 || mv.from >= high_water_ || mv.to < 0 || mv.to >= high_water_) continue;
        if (pos_owner_[static_cast<size_t>(mv.to)] != 0 || pos_owner_[static_cast<size_t>(mv.from)] == 0) continue;   // (a plan of another state)
        pos_owner_[static_cast<size_t>(mv.to)] = pos_owner_[static_cast<size_t>(mv.from)];
        pos_owner_[static_cast<size_t>(mv.from)] = 0;
    }
}

int SlotLedger::slots_of(OwnerId o) const {
    auto it = owners_.find(o);
    return it == owners_.end() ? 0 : it->second.slots;
}

}  // namespace bfuzed
