#include "serve/prefix_ram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>

#include "memory/ram_watch.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
bool listed(const std::vector<PrefixHash>* keys, const PrefixHash& k) {
    return keys && std::find(keys->begin(), keys->end(), k) != keys->end();
}
// How long a capture on the engine thread may wait for the lower tier's writer when it demotes a point to make room.
constexpr std::chrono::seconds kDemoteWait{30};
}  // namespace

std::chrono::milliseconds PrefixRamStore::wait_left(std::chrono::milliseconds most) const {
    const std::chrono::steady_clock::time_point deadline{std::chrono::steady_clock::duration(deadline_ticks_.load())};
    const auto now = std::chrono::steady_clock::now();
    if (deadline <= now) return std::chrono::milliseconds(0);
    return std::min(most, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
}

void PrefixRamStore::publish_locked() {
    bytes_ = held_;
    entries_ = states_.size();
}

// Removes one point; a segment it listed goes with it when no other point lists it, unless `keep` names it (a point being stored needs it).
void PrefixRamStore::drop_state_locked(std::map<PrefixHash, State>::iterator it, const std::vector<PrefixHash>* keep) {
    for (const PrefixHash& k : it->second.segs) {
        auto s = segs_.find(k);
        if (s == segs_.end()) continue;
        if (--s->second.refs <= 0 && !listed(keep, k)) {
            held_ -= s->second.bytes;
            segs_.erase(s);
        }
    }
    held_ -= it->second.bytes;
    states_.erase(it);
}

void PrefixRamStore::gather_locked(const State& st, std::vector<int32_t>& tokens, std::vector<SegRef>& segs) const {
    tokens.clear();
    segs.clear();
    tokens.reserve(static_cast<size_t>(st.pos));
    for (const PrefixHash& k : st.segs) {
        auto s = segs_.find(k);
        if (s == segs_.end()) { tokens.clear(); segs.clear(); return; }
        tokens.insert(tokens.end(), s->second.tokens.begin(), s->second.tokens.end());
        segs.push_back(SegRef{s->second.page0, s->second.page1, s->second.data});
    }
    if (tokens.size() != static_cast<size_t>(st.pos)) { tokens.clear(); segs.clear(); }
}

void PrefixRamStore::evict_lru_locked(const std::vector<PrefixHash>* keep, std::vector<Victim>* out) {
    auto lru = states_.begin();
    for (auto it = states_.begin(); it != states_.end(); ++it)
        if (it->second.used < lru->second.used) lru = it;
    bool kept = false;
    if (out && has_demote_.load()) {   // the buffers stay alive in the Victim while the segments leave the maps
        Victim v;
        v.pos = lru->second.pos;
        gather_locked(lru->second, v.tokens, v.segs);
        if (!v.segs.empty()) {
            v.img = std::move(lru->second.img);
            out->push_back(std::move(v));
            kept = true;
        }
    }
    if (!kept) ++dropped_;
    drop_state_locked(lru, keep);
}

void PrefixRamStore::gc_unreferenced_locked() {
    for (auto it = segs_.begin(); it != segs_.end();) {
        if (it->second.refs <= 0) {
            held_ -= it->second.bytes;
            it = segs_.erase(it);
        } else {
            ++it;
        }
    }
}

int PrefixRamStore::offer(const std::vector<int32_t>& tokens, int pos, const StateImage& img, const std::vector<SegRef>& segs, std::chrono::milliseconds wait) {
    PrefixRamOptions::Demote demote;
    {
        std::lock_guard<std::mutex> lk(demote_mu_);
        demote = o_.demote;
    }
    if (!demote || segs.empty()) return 0;
    const PrefixStore::ViewPages view = [&segs](int p0, int p1) -> PrefixStore::Buf {
        for (const SegRef& s : segs)
            if (s.page0 == p0 && s.page1 == p1) return s.data;
        return nullptr;
    };
    return demote(tokens.data(), pos, img, view, wait);
}

void PrefixRamStore::demote_all(std::vector<Victim>& victims, std::chrono::milliseconds wait) {
    for (Victim& v : victims) {
        const int r = offer(v.tokens, v.pos, v.img, v.segs, wait);
        if (r == 0) ++dropped_;
        else ++demoted_;
        v = Victim{};   // the buffers are released here unless the lower tier's writer still holds them
    }
    victims.clear();
}

uint64_t PrefixRamStore::drop_older_locked(const std::vector<PrefixHash>& hs, int pos, const std::vector<PrefixHash>* keep) {
    uint64_t n = 0;
    const size_t last = std::min<size_t>(static_cast<size_t>(pos / o_.boundary), hs.size());
    for (size_t i = 1; i < last; ++i) {
        auto it = states_.find(hs[i]);
        if (it != states_.end() && it->second.pos == static_cast<int>(i) * o_.boundary && !it->second.img.shared) {
            drop_state_locked(it, keep);
            ++n;
        }
    }
    superseded_ += n;
    return n;
}

uint64_t PrefixRamStore::drop_older(const std::vector<PrefixHash>& hs, int pos) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t n = drop_older_locked(hs, pos, nullptr);
    if (n) {
        gc_unreferenced_locked();
        publish_locked();
    }
    return n;
}

int PrefixRamStore::find(const int32_t* tokens, size_t n) {
    if (static_cast<int>(n) < o_.min_tokens || n <= static_cast<size_t>(o_.boundary)) return 0;
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, n, static_cast<size_t>(o_.boundary));
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = (n - 1) / static_cast<size_t>(o_.boundary); i >= 1; --i) {
        auto it = states_.find(hs[i]);
        if (it == states_.end() || it->second.pos != static_cast<int>(i) * o_.boundary) continue;
        bool all = true;
        for (const PrefixHash& s : it->second.segs)
            if (!segs_.count(s)) { all = false; break; }
        if (!all) continue;
        it->second.used = ++tick_;
        return it->second.pos;
    }
    return 0;
}

bool PrefixRamStore::has_point(const int32_t* tokens, int pos) const {
    if (pos <= 0 || pos % o_.boundary != 0) return false;
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(o_.boundary));
    std::lock_guard<std::mutex> lk(mu_);
    auto it = states_.find(hs[static_cast<size_t>(pos / o_.boundary)]);
    return it != states_.end() && it->second.pos == pos;
}

bool PrefixRamStore::load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) {
    if (pos <= 0 || pos % o_.boundary != 0) { err = "not a resumable position"; return false; }
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(o_.boundary));
    const PrefixHash key = hs[static_cast<size_t>(pos / o_.boundary)];
    std::lock_guard<std::mutex> lk(mu_);
    auto it = states_.find(key);
    if (it == states_.end() || it->second.pos != pos) { err = "the stored point is gone"; return false; }
    State& st = it->second;
    const size_t seg_tok = static_cast<size_t>(o_.segment_tokens);
    // everything is checked before anything is handed out
    std::vector<const Seg*> segs(st.segs.size());
    for (size_t k = 0; k < st.segs.size(); ++k) {
        auto sg = segs_.find(st.segs[k]);
        const size_t s = k * seg_tok, e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos));
        const char* why = nullptr;
        if (sg == segs_.end()) why = "a segment of the stored point is gone";
        else if (sg->second.page0 != static_cast<int>(s / 64) || sg->second.page1 != static_cast<int>(e / 64) || sg->second.bytes != (e - s) / 64 * o_.page_image_bytes) why = "a segment does not have the expected range";
        else if (sg->second.tokens.size() != e - s || !std::equal(sg->second.tokens.begin(), sg->second.tokens.end(), tokens + s)) why = "a segment holds other tokens than the prompt";
        if (why) {
            err = why;
            drop_state_locked(it, nullptr);
            ++dropped_;
            gc_unreferenced_locked();
            publish_locked();
            return false;
        }
        segs[k] = &sg->second;
    }
    state = st.img;
    for (const Seg* sg : segs)
        if (!put(sg->page0, sg->page1, sg->data.get(), err)) return false;
    st.used = ++tick_;
    ++hits_;
    return true;
}

bool PrefixRamStore::store_point(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) {
    if (pos < o_.min_tokens || pos <= 0 || pos % o_.boundary != 0 || o_.page_image_bytes == 0) return false;
    const size_t boundary = static_cast<size_t>(o_.boundary), seg_tok = static_cast<size_t>(o_.segment_tokens);
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), boundary);
    const PrefixHash skey = hs[static_cast<size_t>(pos) / boundary];
    const size_t n_seg = (static_cast<size_t>(pos) + seg_tok - 1) / seg_tok;
    std::vector<PrefixHash> seg_keys(n_seg);
    for (size_t k = 0; k < n_seg; ++k) seg_keys[k] = hs[std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos)) / boundary];
    const uint64_t sbytes = state_bytes(state);
    uint64_t footprint = sbytes;
    for (size_t k = 0; k < n_seg; ++k) footprint += (std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos)) - k * seg_tok) / 64 * o_.page_image_bytes;
    if (footprint > o_.budget_bytes) return false;          // one prompt larger than the whole tier: nothing to gain by emptying it

    // Making room demotes the victims to the lower tier, which may wait on its writer: that happens outside the lock, then the check is made again.
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::vector<Victim> victims;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto held = states_.find(skey);
            if (held != states_.end()) {
                held->second.used = ++tick_;
                held->second.img.shared |= state.shared;
                return true;
            }
            // what this point adds: its snapshot and the segments no held point has
            std::vector<size_t> missing;
            uint64_t need = sbytes;
            for (size_t k = 0; k < n_seg; ++k) {
                const size_t s = k * seg_tok, e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos));
                if (!segs_.count(seg_keys[k])) { missing.push_back(k); need += (e - s) / 64 * o_.page_image_bytes; }
            }
            if (attempt == 0) {
                if (o_.may_grow && !o_.may_grow(need)) return false;   // the machine is short of RAM
                // the conversation moved on: its shorter points are of no use any more (nothing is demoted for them; the segments the new point shares stay)
                if (drop_older_locked(hs, state.older_than(pos), &seg_keys)) publish_locked();
            }
            while (held_ + need > o_.budget_bytes && !states_.empty()) evict_lru_locked(&seg_keys, &victims);
            if (victims.empty()) {
                if (held_ + need > o_.budget_bytes) { gc_unreferenced_locked(); publish_locked(); return false; }
                std::vector<std::pair<PrefixHash, Seg>> made;
                State ns;
                try {
                    ns.img = state;
                    for (size_t k : missing) {
                        const size_t s = k * seg_tok, e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos));
                        Seg g;
                        g.page0 = static_cast<int>(s / 64);
                        g.page1 = static_cast<int>(e / 64);
                        g.bytes = (e - s) / 64 * o_.page_image_bytes;
                        g.data = std::make_shared_for_overwrite<uint8_t[]>(static_cast<size_t>(g.bytes));
                        std::string err;
                        if (!get(g.page0, g.page1, g.data.get(), err)) {
                            console::detail("[prefix cache] not stored in RAM: %s\n", console::reason(err));
                            gc_unreferenced_locked();
                            publish_locked();
                            return false;
                        }
                        g.tokens.assign(tokens + s, tokens + e);
                        made.emplace_back(seg_keys[k], std::move(g));
                    }
                } catch (const std::bad_alloc&) {
                    gc_unreferenced_locked();
                    publish_locked();
                    return false;
                }
                for (auto& m : made) {
                    held_ += m.second.bytes;
                    segs_.emplace(m.first, std::move(m.second));
                }
                for (const PrefixHash& k : seg_keys) ++segs_[k].refs;
                ns.pos = pos;
                ns.bytes = sbytes;
                ns.used = ++tick_;
                ns.segs = seg_keys;
                held_ += sbytes;
                states_.emplace(skey, std::move(ns));
                gc_unreferenced_locked();
                publish_locked();
                return true;
            }
            publish_locked();
        }
        demote_all(victims, wait_left(kDemoteWait));
    }
    std::lock_guard<std::mutex> lk(mu_);
    gc_unreferenced_locked();
    publish_locked();
    return false;
}

uint64_t PrefixRamStore::shrink_to(uint64_t bytes, std::chrono::milliseconds wait) {
    std::vector<Victim> victims;
    uint64_t freed = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t before = held_;
        while (held_ > bytes && !states_.empty()) evict_lru_locked(nullptr, &victims);
        gc_unreferenced_locked();
        publish_locked();
        freed = before - held_;
    }
    demote_all(victims, wait);
    return freed;
}

uint64_t PrefixRamStore::forget() {
    std::map<PrefixHash, State> states;                               // freed when the lock is gone: running replies ask this store, too
    std::map<PrefixHash, Seg> segs;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t freed = held_;
    states.swap(states_);
    segs.swap(segs_);
    held_ = 0;
    publish_locked();
    return freed;
}

uint64_t PrefixRamStore::offer_all(std::chrono::steady_clock::time_point deadline, uint64_t byte_limit, bool& complete) {
    complete = true;
    if (!has_demote_.load()) return 0;
    uint64_t taken = 0, acc = 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::map<PrefixHash, State>::iterator> order;
    for (auto it = states_.begin(); it != states_.end(); ++it) order.push_back(it);
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a->second.used > b->second.used; });
    std::vector<int32_t> tokens;
    std::vector<SegRef> segs;
    for (auto it : order) {
        uint64_t footprint = it->second.bytes;
        for (const PrefixHash& k : it->second.segs) {
            auto s = segs_.find(k);
            if (s != segs_.end()) footprint += s->second.bytes;
        }
        if (acc + footprint > byte_limit) continue;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) { complete = false; break; }
        gather_locked(it->second, tokens, segs);
        if (segs.empty()) continue;
        const int r = offer(tokens, it->second.pos, it->second.img, segs, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
        if (r == 1) ++taken;
        if (r != 0) acc += footprint;
    }
    return taken;
}

PrefixBackingStats PrefixRamStore::stats() const {
    PrefixBackingStats s;
    s.ram_on = true;
    s.ram_hits = hits_;
    s.ram_bytes = bytes_;
    s.ram_entries = entries_;
    s.ram_budget = o_.budget_bytes;
    s.points_demoted = demoted_;
    s.points_superseded = superseded_;
    s.points_dropped = dropped_;
    return s;
}

PrefixRamPressure::PrefixRamPressure(PrefixRamStore& store, std::function<uint64_t()> available, uint64_t reserve_bytes, Activity* activity) : store_(store), activity_(activity ? activity : &always_) {
    thread_ = std::thread([this, available = std::move(available), reserve_bytes] {
        RamWatchParams p;
        p.reserve_bytes = reserve_bytes;
        RamWatch watch(p);
        const auto t0 = std::chrono::steady_clock::now();
        double at_rest = 0;
        while (!activity_->pause([this] { return stop_.load(); }, 1.0, at_rest)) {
            const uint64_t avail = available();
            at_rest = !store_.bytes() ? Activity::kForever : Activity::look_again(avail > reserve_bytes ? static_cast<double>(avail - reserve_bytes) : 0, Activity::kRamSpeed);
            if (avail == 0) continue;
            const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
            if (watch.step(now, avail, 0) > 0) {
                const uint64_t freed = store_.shrink_to(store_.bytes() / 2);
                if (freed > 0) console::detail("  [prompt cache] RAM is short: gave back %.0f MiB of the RAM tier\n", static_cast<double>(freed) / 1048576.0);
            }
        }
    });
}

PrefixRamPressure::~PrefixRamPressure() {
    stop_.store(true);
    activity_->wake();
    if (thread_.joinable()) thread_.join();
}

}  // namespace bfuzed
