#pragma once
// Bookkeeping of the pool's tail: which positions are taken, by whom, and which are free holes. Pure host code (no CUDA calls).
//
// Position p (0 = the top slot of the pool) is expert slot (slot_count - 1 - p); the taken region is [0, high_water). A request
// reuses a free hole first and extends the region only when there is none, so a sequence that ends and another that starts do
// not move experts around. Trailing free positions go back to the expert side in one step (`trim`), never one at a time.
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "memory/pool_owner.hpp"

namespace bfuzed {
class SlotLedger {
public:
    // `max_slots`: the most positions that may be taken in total (the pool's capacity for the KV side).
    explicit SlotLedger(int max_slots = 0) : max_slots_(max_slots) {}
    void set_max_slots(int n) { max_slots_ = n; }

    OwnerId create_owner(const std::string& tag, Placement p);
    // False when the owner still holds slots or does not exist.
    bool destroy_owner(OwnerId o);
    bool has_owner(OwnerId o) const { return owners_.count(o) != 0; }
    Placement placement(OwnerId o) const;
    const std::string& tag(OwnerId o) const;

    // Takes `count` positions for `o`: free holes first (lowest position first), then new positions at the top of the region.
    // `out` receives the positions; `grown_from` is the old high-water mark (positions >= it are new and must be made available by
    // the caller). False (nothing changed) when the owner is unknown or the total would exceed max_slots.
    bool acquire(OwnerId o, int count, std::vector<int>& out, int& grown_from, std::string& err);

    // Marks the given positions of `o` free (positions it does not hold are ignored); returns how many were freed.
    int release_positions(OwnerId o, const std::vector<int>& positions);

    // Marks every slot of `o` free; returns the positions freed.
    std::vector<int> release_owner(OwnerId o);

    // Moves all of `from`'s positions to `to` (same placement required). The owner `from` stays, empty.
    bool merge_owner(OwnerId from, OwnerId to, std::string& err);

    // Lowers the high-water mark over the trailing free positions when there are at least `min_free` of them (or any number when
    // min_free is 0 and there is at least one). Returns how many positions go back to the experts.
    int trim(int min_free);

    // ---- giving the top of the pool back to the driver (dynamic VRAM) ----
    // The top `n` positions go away. Owned slots among them move to free positions below (holes first, then new positions below
    // the taken region); everything is described in the numbering before the change. After `apply_lend` position p is old p - n.
    struct Move { int from; int to; };
    struct ResizePlan {
        std::vector<Move> moves;      // slot contents to copy (positions in the numbering before the change)
        int take_from = 0, take_to = 0;   // positions [take_from, take_to) are expert slots that must be taken first (empty when equal)
        int new_high_water = 0;       // after the change (and, for an unlend, after trailing free positions went back)
    };
    bool plan_lend(int n, ResizePlan& out) const;
    void apply_lend(int n, const ResizePlan& plan);
    // `n` slots come back at the top. The owned slots at the bottom of the region move up into them (positions in the numbering AFTER
    // the change: old p is p + n). Trailing free positions then go back to the experts.
    void plan_unlend(int n, ResizePlan& out) const;
    void apply_unlend(int n, const ResizePlan& plan);

    // ---- the region made contiguous again (requests that ended left holes the experts cannot use) ----
    // The owned positions past the region's packed size (max(taken, the deepest position `movable` refuses + 1)) move into the holes before it,
    // the deepest into the lowest; a position whose owner `movable` refuses stays. The numbering does not change; after `apply_compact`
    // the free positions trail the region and `trim` gives them back. False (an empty plan) when there is nothing to move.
    template <class Movable>
    bool plan_compact(ResizePlan& out, Movable&& movable) const {
        out = ResizePlan{};
        int pinned = 0;   // the region's end can never go below the deepest position that cannot move
        for (int p = high_water_ - 1; p >= 0; --p) {
            const OwnerId o = pos_owner_[static_cast<size_t>(p)];
            if (o != 0 && !movable(o)) { pinned = p + 1; break; }
        }
        const int target = std::max(taken_, pinned);
        int hole = 0;
        for (int p = high_water_ - 1; p >= target; --p) {
            if (pos_owner_[static_cast<size_t>(p)] == 0) continue;
            while (hole < target && pos_owner_[static_cast<size_t>(hole)] != 0) ++hole;
            if (hole >= target) break;
            out.moves.push_back(Move{p, hole++});
        }
        out.new_high_water = target;
        return !out.moves.empty();
    }
    void apply_compact(const ResizePlan& plan);

    int high_water() const { return high_water_; }
    int taken() const { return taken_; }
    int holes() const { return high_water_ - taken_; }
    int trailing_free() const;
    int free_slots() const { return max_slots_ - taken_; }   // grantable now
    int slots_of(OwnerId o) const;
    // The owner of position p (0 = free or beyond the region).
    OwnerId owner_at(int p) const { return p >= 0 && p < static_cast<int>(pos_owner_.size()) ? pos_owner_[static_cast<size_t>(p)] : 0; }

private:
    struct Owner {
        std::string tag;
        Placement placement = Placement::Movable;
        int slots = 0;
    };
    int max_slots_ = 0;
    int high_water_ = 0;
    int taken_ = 0;
    OwnerId next_ = 1;
    std::map<OwnerId, Owner> owners_;
    std::vector<OwnerId> pos_owner_;   // size high_water_; 0 = free hole
};

}  // namespace bfuzed
