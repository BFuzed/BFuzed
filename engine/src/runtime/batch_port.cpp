#include "runtime/batch_port.hpp"

#include "memory/card_free.hpp"
#include "memory/memory_probe.hpp"
#include "runtime/logprobs.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <new>

namespace bfuzed {
namespace {
using Clk = std::chrono::steady_clock;
double ms_since(Clk::time_point t) { return std::chrono::duration<double, std::milli>(Clk::now() - t).count(); }
constexpr int kBatchDraftMaxSlots = kBatchMaxSlots;   // rounds of 2..8 requests draft (the window holds every slot's segment: up to 64 rows)
constexpr double kDraftedBurstMs = 60.0;    // a drafted burst: each burst ends with its pipeline drained (an arrival ends it at once)

// The pool refused a KV manager's pages (VramPool::acquire_slots, the slot ledger): the refusal comes before the manager changes anything, so the
// same growth can be asked again later.
bool kv_pool_short(const std::string& e) {
    return e.find("VramPool::acquire_slots") != std::string::npos || e.find("slot ledger: need") != std::string::npos;
}
// A cold-KV slab the RAM did not give: KvTierManager::ensure_kv gives the pages of the step back first ("refused, nothing changed"), so the same
// growth can be asked again too.
bool kv_cold_short(const std::string& e) { return e.find("ColdSlabPool:") != std::string::npos; }
// A refusal the machine's RAM may lift (a cold slab, the RAM spares an evicted expert needs), as opposed to the card's room.
bool ram_short(const std::string& e) { return kv_cold_short(e) || e.find("reclaimable RAM spares") != std::string::npos; }
constexpr double kKvRoomWaitMs = 30000.0;   // every running request waits for KV room: how long before the newest gives way (the RAM wait below)
constexpr double kRamRetryMs = 250.0;       // a request that waits for RAM with nothing running asks again this often (ColdSlabPool::kRetryGapMs)
constexpr size_t kSwapPieceBytes = 64ull << 20;   // a swap image goes to the drive and back in pieces of this size (no buffer of the whole image)

bool is_stop(const GenJob& j, int32_t t) {
    for (int i = 0; i < j.n_stop; ++i)
        if (j.stop_ids[i] == t) return true;
    return false;
}
}  // namespace

BatchPort::BatchPort(BFuzedEngine& engine, SpecStack& decode, int parallel)
    : rest_(engine.devices(), [&engine] { engine.wake(); }), engine_(engine), decode_(decode), parallel_(std::clamp(parallel, 1, kBatchMaxSlots)) {}

BatchPort::~BatchPort() {
    for (cudaEvent_t& e : cyc_ev_)
        if (e) cudaEventDestroy(e);
    for (int k = 1; k < kBatchMaxSlots; ++k) release_slot(k);
    if (staging_) {   // after every manager that shares its staging set; a manager that goes detaches the pool's delegate: the primary's comes back
        staging_.reset();
        engine_.bind_sequence(nullptr);
    }
}

bool BatchPort::init(std::string& err) {
    if (parallel_ == 1) return true;
    WindowEngine& we = engine_.window();
    if (!we.batch_init(err)) return false;
    if (!we.batch_bind_slot(0, engine_.primary_slot_init(), err)) return false;
    batch_ready_ = true;
    bool draft = decode_.runner.drafting() && (decode_.drafters.kind() == DraftKind::DFlash2 || decode_.drafters.kind() == DraftKind::Mtp);
    if (draft) {
        auto d = std::make_unique<BatchDrafts>();
        std::string e;
        if (d->init(we, decode_.drafters, decode_.runner, parallel_, e)) drafts_ = std::move(d);
        else console::detail("  [batch] the requests of a batch do not draft (%s): one row a request\n", console::reason(e));
    }
    if (drafts_ && decode_.runner.lookup()) {   // prompt lookup in the drafted rounds: an index per secondary slot (the primary keeps the solo path's)
        const int min_match = decode_.runner.options().suffix_draft;
        for (int k = 1; k < parallel_; ++k)
            lookups_[k] = std::make_unique<PromptLookup>(min_match, static_cast<size_t>(engine_.config().max_seq_len) + 4096);
        console::detail("  [batch] prompt lookup in the drafted rounds: an index per request (an earlier repeat of at least %d tokens)\n", min_match);
    }
    {   // what a busy secondary slot takes from the pool for its state (its drafter window included when the batch drafts in one pass)
        const uint64_t page = engine_.pool().page_bytes();
        const int with = state_pages(), without = SeqStateLease::pages_needed(page, false);
        console::detail("  [batch] a busy secondary slot's state: %d pool pages of %.2f MiB (%.1f MiB)%s\n", with, static_cast<double>(page) / 1048576.0,
                     static_cast<double>(with) * static_cast<double>(page) / 1048576.0,
                     console::ours(with > without ? (", " + std::to_string(with - without) + " of them its drafter window").c_str() : ""));
    }
    // a request that joins running ones prefills beside their KV: the reclaimable RAM slots its workspace lease needs stay out of the KV's reach
    engine_.pool().set_lease_reserve(engine_.parallel_lease_slots());
    // The secondary slots' hot budget can be divided when a staging set serves them (a slot whose cap is below its need spills to cold KV). A plan
    // that spills has one: the primary's. A plan where every sequence fits in VRAM has none (the primary never spills and its solo path stays as it
    // is): one staging-only manager is made for the secondary slots. Without it every slot keeps its whole KV in VRAM.
    const KvView& pv = engine_.kv_view();
    if (pv.d_decode_stage && pv.d_prefill_stage) {
        divide_ = true;
    } else {
        KvTierConfig c = engine_.kv_tier_config();
        c.all_vram_fits = false;   // a configuration that can spill allocates the staging set; it never takes a pool slot (no sequence runs on it)
        c.policy = 1;
        c.hot_kv_slots = 1;
        c.hot_kv_tokens_cap = 0;
        c.share_staging = nullptr;
        auto st = std::make_unique<KvTierManager>();
        std::string e;
        if (st->init(engine_.pool(), c, e) && st->view().d_decode_stage && st->view().d_prefill_stage) {
            staging_ = std::move(st);
            divide_ = true;
        } else {
            console::detail("  [kv] no staging set for the parallel slots (%s): every slot keeps its whole KV in VRAM\n", console::reason(e.empty() ? "not allocated" : e.c_str()));
        }
        engine_.bind_sequence(nullptr);   // the pool delegates to the primary KV manager again (a new manager attaches itself)
    }
    return true;
}

BatchPort::Active* BatchPort::find_active(uint64_t id) {
    for (auto& a : active_)
        if (a->job.id == id) return a.get();
    return nullptr;
}

namespace {
// Tokens beyond the prompt and the reply that a request's KV is sized for: the decode queue's lookahead (BFuzedEngine::ensure_kv) and the page rounding.
constexpr int kAdmitGrowthTokens = kWinMaxQueued * kWinMaxT + 64;
constexpr int kAdmitMarginSlots = 4;   // rounding between the promises (AdmitBooks::margin_slots)
}  // namespace

int BatchPort::reservation_tokens(const GenJob& job) const {
    return std::min<int>(engine_.config().max_seq_len, static_cast<int>(job.prompt.size()) + job.max_new + kAdmitGrowthTokens);
}

// The positions a new request backs from the pool before anything moves for it: min(prompt + its first windows, max context), the first
// windows being the decode look-ahead (kAdmitGrowthTokens).
int BatchPort::admit_tokens(const GenJob& job) const {
    return std::min<int>(engine_.config().max_seq_len, static_cast<int>(job.prompt.size()) + kAdmitGrowthTokens);
}

int BatchPort::live_tokens(const Active& a) const {
    return std::min<int>(engine_.config().max_seq_len, static_cast<int>(a.hist.size()) + kAdmitGrowthTokens);
}

// What every request takes from the pool while it lives: its indexer, the state of a secondary slot (SeqStateLease; slot 0 is the primary sequence,
// whose state is the engine's own buffers), and its hot cap (the Hot-KV pages and Selection-LRU its slot may hold in VRAM), with the cold slabs of what
// does not fit (kv/kv_tier_plan.hpp, the geometry the KV manager is made from). The hot room is what the pool gives the running requests and the new
// one together (free slots, what they hold, the new slot's own holdings, and the parked conversations' slots when an admission may take them back),
// less the parts that do not depend on a cap; kv_hot_division divides it by the whole requests (the primary slot keeps its need).
// The books (admission by pages): a secondary slot counts what it must back now - a running request its context and next
// windows, a new one its prompt and first windows - under its cap; the reply's KV is taken as it grows, and a running request whose next window the
// pool cannot back sits out the round (hold_slot_budget, kv_wait) or is swapped out (swap_out). The primary slot counts its whole request: the solo
// path locks its cold KV for prompt + reply when it starts.
bool BatchPort::plan_hot(const GenJob* job, int k, bool reclaim, HotPlan& p) const {
    p = HotPlan{};
    VramPool& pool = engine_.pool();
    const uint64_t page = pool.page_bytes();
    const int state = state_pages();
    std::vector<KvShareSlot> slots;
    for (const auto& a : active_) {
        KvShareSlot s;
        s.tokens = a->kv_tokens;
        s.now_tokens = a->slot >= 1 ? live_tokens(*a) : -1;
        s.state_slots = a->slot >= 1 ? state : 0;
        s.held = slot_held(a->slot);
        s.divisible = a->slot >= 1 && divide_;   // the solo path's KV (slot 0) is never demoted
        slots.push_back(s);
    }
    const int grant = pool.grantable_slots();   // the free slots the live RAM side can back now (the evictions their expert slots need)
    int64_t room = static_cast<int64_t>(grant) - kAdmitMarginSlots;
    if (job) {
        KvShareSlot s;
        s.tokens = reservation_tokens(*job);
        s.now_tokens = k >= 1 ? admit_tokens(*job) : -1;
        s.state_slots = k >= 1 ? state : 0;
        s.held = slot_held(k);
        s.divisible = k >= 1 && divide_;
        slots.push_back(s);
        if (reclaim) room += parked_slots_held(k);
    }
    int limit = 0;
    KvShare r = kv_share_hot(page, engine_.kv_tier_config(), slots, room, limit);
    if (!r.ok) {
        if (!job || !active_.empty()) return false;
        // an idle engine serves its first request on the primary slot whatever the pool says (as the solo path does): its whole need, priced alone
        r = kv_share_hot(page, engine_.kv_tier_config(), slots, int64_t{1} << 30, 0);
        if (!r.ok) return false;
    }
    p.cap = r.cap;
    p.reserved = r.reserved;
    p.cold = r.cold;
    // the books of admit_decision under these caps: what the running requests will still take, and what the shrinking ones give back
    AdmitBooks& b = p.books;
    b.pool_free_slots = grant;
    b.margin_slots = kAdmitMarginSlots;
    b.cold_budget_bytes = engine_.cold_kv_budget_bytes();
    b.cold_yield_bytes = engine_.cold_kv_yield_bytes();
    for (size_t i = 0; i < active_.size(); ++i) {
        b.promised_slots += std::max(0, r.reserved[i] - slots[i].held);
        b.yield_slots += std::max(0, slots[i].held - r.reserved[i]);
        b.cold_promised_bytes += r.cold[i];
    }
    if (job) {
        const size_t i = active_.size();
        p.new_tokens = slots[i].tokens;
        p.new_need = r.need[i];
        p.new_fixed = r.fixed[i];
        p.incoming.vram_slots = r.reserved[i];
        p.incoming.cold_bytes = r.cold[i];
        b.reclaimable_slots = reclaim ? parked_slots_held(k) : 0;
        b.target_held_slots = slots[i].held;
    }
    p.ok = true;
    return true;
}

// The hot budget of secondary slot `k`: the configuration of that cap (kv/kv_tier_plan.hpp: the request's own geometry when the cap holds its need,
// else the split of a tiered plan with that budget), applied to its KV manager (hot pages beyond it go to cold KV; a cap that grows back keeps the
// pages that went cold and keeps every new one in VRAM), and the slot's entry of the batch tables (its Selection-LRU size) rewritten.
bool BatchPort::set_slot_budget(int k, int cap, int need, int keep_tokens, std::string& err) {
    Slot& s = slot_[k];
    if (k < 1 || !s.kv) return true;
    const KvTierConfig hot = kv_config_for_cap(engine_.kv_tier_config(), cap, need);
    const uint64_t back0 = s.kv->stats().pages_back;
    const auto t0 = Clk::now();
    const bool ok = s.kv->set_hot_budget(hot, keep_tokens, nullptr, err);
    const uint64_t back = s.kv->stats().pages_back - back0;
    if (back > 0) {   // a cap that grew: the cold pages of its hot set are in VRAM again (MK-25)
        pages_back_ += back;
        const KvTierStats ks = s.kv->stats();
        console::detail("  [kv] slot %d: its hot budget grew to %d pool slots, %llu cold KV pages came back into VRAM (%.1f MiB, %.1f ms)%s\n", k, cap,
                     static_cast<unsigned long long>(back), static_cast<double>(back) * static_cast<double>(s.kv->view().layer_bytes) / 1048576.0, ms_since(t0),
                     ks.has_ram_pages ? "; the rest stays cold beyond its sinks and recency ring" : "; none is left in RAM");
    }
    // (the tables follow the manager's geometry also when only the reservation of a larger budget fell short: its new geometry stays then)
    std::string rerr;
    if (engine_.window().batch_ready() && !engine_.window().batch_rebind_kv(k, s.kv->view(), rerr)) {
        if (ok) err = rerr;
        return false;
    }
    return ok;
}

bool BatchPort::hold_slot_budget(Active& a) {
    const int k = a.slot;
    if (k < 1 || !divide_ || !slot_[k].kv || a.kv_held || a.ended) return false;
    a.kv_held = true;   // once per request (a held cap grows again with the shares when room comes back: regrow_shares)
    KvTierManager& kv = *slot_[k].kv;
    std::string err;
    const int need = live_tokens(a);
    // the cold KV of what it must back now under the held cap (its context and next windows; the rest is taken as the reply grows): its pinned
    // RAM is locked before anything changes
    const uint64_t cold = std::max(a.reserved_cold, kv.cold_bytes_for(need, kv.held_hot_pages()));
    if (!reserve_cold_room(k, cold, promised_cold() - a.reserved_cold, err)) {
        console::detail("  [kv] request %llu on slot %d: the pool refused a page and its cold KV has no RAM either: %s\n",
                     static_cast<unsigned long long>(a.job.id), k, console::reason(err));
        return false;
    }
    if (!kv.hold_hot_budget(need, err)) {
        console::detail("  [kv] request %llu on slot %d: the pool refused a page: %s\n", static_cast<unsigned long long>(a.job.id), k, console::reason(err));
        return false;
    }
    if (engine_.window().batch_ready() && !engine_.window().batch_rebind_kv(k, kv.view(), err)) {   // (the tables follow the manager's geometry)
        a.failed = true;
        a.ended = true;
        a.err = err;
        return true;
    }
    const int old_cap = a.hot_cap;
    a.hot_cap = kv.hot_budget_slots();
    a.reserved_slots = a.fixed_slots + a.hot_cap;
    a.reserved_cold = cold;
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());
    console::detail("  [kv] request %llu on slot %d: the pool refused a page; its hot cap is now the %d pool slots it holds (was %d), it goes on "
                 "beyond them through cold KV\n", static_cast<unsigned long long>(a.job.id), k, a.hot_cap, old_cap);
    return true;
}

bool BatchPort::apply_hot(const HotPlan& p, bool grow_only, std::string& err) {
    if (!divide_) return true;
    // the slots whose cap shrinks first: the pool slots they give back are the room the others (and the new request) are promised
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < active_.size() && i < p.cap.size(); ++i) {
            Active& a = *active_[i];
            if (a.slot < 1 || a.ended || !slot_[a.slot].kv || slot_[a.slot].swapped) continue;   // (a swapped request keeps its cap until it is back)
            const int cap = p.cap[i];
            const bool shrink = cap < a.hot_cap;
            if (cap == a.hot_cap || (pass == 0) != shrink || (grow_only && shrink)) continue;
            uint64_t others = p.incoming.cold_bytes;   // the cold KV of everyone else under the new caps
            for (size_t j = 0; j < active_.size() && j < p.cold.size(); ++j)
                if (j != i) others += p.cold[j];
            if (shrink && !reserve_cold_room(a.slot, p.cold[i], others, err)) return false;   // its demoted pages need their cold slabs first
            // (the slot keeps the pool slots of the pages it holds: the rest of its reservation stays a promise, taken as the reply grows)
            if (!set_slot_budget(a.slot, cap, a.hot_need, 0, err)) {
                if (shrink) return false;
                console::detail("  [kv] slot %d keeps its hot budget of %d pool slots: %s\n", a.slot, a.hot_cap, console::reason(err));
                err.clear();
                continue;
            }
            a.hot_cap = cap;
            a.reserved_slots = i < p.reserved.size() ? p.reserved[i] : a.fixed_slots + cap;
            a.reserved_cold = p.cold[i];
        }
    }
    return true;
}

void BatchPort::regrow_shares() {
    if (!divide_ || active_.empty()) return;
    HotPlan p;
    std::string e;
    if (plan_hot(nullptr, -1, false, p) && !apply_hot(p, true, e)) console::detail("  [kv] the hot shares did not grow: %s\n", console::reason(e));
}

int BatchPort::state_pages() const { return SeqStateLease::pages_needed(engine_.pool().page_bytes(), drafts_ && drafts_->pooled()); }

int BatchPort::slot_held(int k) const {
    VramPool& pool = engine_.pool();
    if (k == 0) return pool.slots_of(engine_.primary_kv_owner());
    int n = 0;
    if (slot_[k].kv) n += pool.slots_of(slot_[k].kv->owner());
    if (slot_[k].state && slot_[k].state->valid()) n += pool.slots_of(slot_[k].state->owner());   // (a swapped request's lease is out)
    return n;
}

int BatchPort::promised_slots() const {
    int n = 0;
    for (const auto& a : active_) n += std::max(0, a->reserved_slots - slot_held(a->slot));
    return n;
}

uint64_t BatchPort::promised_cold() const {
    uint64_t n = 0;
    for (const auto& a : active_) n += a->reserved_cold;
    return n;
}

// The status and the metrics show what the last call of info() saw; the engine loop calls it between steps, and a step can last as long as a solo
// generation (until another request arrives) or a long prefill. The long paths call this now and then.
void BatchPort::publish(bool force) {
    if (!progress_) return;
    const auto now = Clk::now();
    if (!force && std::chrono::duration<double, std::milli>(now - last_publish_).count() < 200.0) return;
    last_publish_ = now;
    progress_();
}

int BatchPort::parked_slots_held(int except) const {
    int n = 0;
    for (int k = 1; k < parallel_; ++k)
        if (k != except && slot_[k].parked) n += slot_held(k);
    return n;
}

// Parked conversations keep their pool slots for a follow-up turn; a request that needs the room takes them back (the latest resumable point of
// each goes to the prompt cache first, as for every other release of a slot).
void BatchPort::reclaim_parked(int free_wanted, int keep_slot) {
    while (engine_.pool().grantable_slots() < free_wanted) {
        int lru = -1;
        for (int k = 1; k < parallel_; ++k)
            if (k != keep_slot && slot_[k].parked && (lru < 0 || slot_[k].last_used < slot_[lru].last_used)) lru = k;
        if (lru < 0) return;
        capture_slot(lru);
        slot_[lru].parked = false;
        slot_[lru].prefix = BFuzedEngine::PrefixState{};
        release_slot(lru);
    }
}

// A secondary slot's cold KV is locked in pinned RAM (whole slabs) before its pages go there when it goes beyond the reserve the plan made for one
// sequence, or when the plan reserved none (every sequence fits in VRAM: only a divided hot budget spills, into RAM nobody set aside). The engine is
// at a quiescent point here, so a full page-lock room is answered at once by the RAM pool's optional copies going back (the copies go first), and a
// promise made against that room (admission) never turns into an allocation failure in the middle of a prefill or a reply, where nothing could free
// the RAM.
bool BatchPort::reserve_cold_room(int k, uint64_t bytes, uint64_t others_bytes, std::string& err) {
    if (k < 1 || bytes == 0 || !slot_[k].kv) return true;
    const uint64_t budget = engine_.cold_kv_budget_bytes();
    const bool plan_reserve = !engine_.kv_tier_config().all_vram_fits && budget > 0;
    if (plan_reserve && others_bytes + bytes <= budget) return true;   // inside the plan's reserve: the slabs come when the pages spill
    return slot_[k].kv->reserve_cold(bytes, [this] { engine_.window().run_pending_memory_work(); }, err);
}

void BatchPort::note_ram_wait(uint64_t id, const std::string& why) {
    for (size_t i = 0; i < ram_wait_.size();) {   // (entries of requests that started or left long ago)
        if (ms_since(ram_wait_[i].second) > 60000.0) ram_wait_.erase(ram_wait_.begin() + static_cast<long>(i));
        else ++i;
    }
    for (auto& e : ram_wait_)
        if (e.first == id) {
            e.second = Clk::now();
            return;
        }
    ram_wait_.emplace_back(id, Clk::now());
    ++ram_waits_;
    console::detail("  [memory] request %llu waits in the queue for page-locked RAM (nothing runs that could give some back; it is asked again every "
                 "%.0f ms): %s\n", static_cast<unsigned long long>(id), kRamRetryMs, console::reason(why));
}

bool BatchPort::in_ram_wait(uint64_t id) const {
    for (const auto& e : ram_wait_)
        if (e.first == id) return ms_since(e.second) < kRamRetryMs;
    return false;
}

bool BatchPort::prefill_sits_out(Active& p, const std::string& err) {
    if (!engine_.prefill_refused_clean() || p.ended) return false;
    if (!is_capacity_error(err) && err.find("prefill workspace") == std::string::npos) return false;
    const bool others = live_others(&p);
    bool room = false;
    if (parked_slots_held(-1) > 0) {   // parked conversations give their slots back first (their latest point to the prompt cache)
        reclaim_parked(engine_.pool().grantable_slots() + 1, p.slot);
        room = true;
    }
    if (!others && !room && !ram_short(err)) return false;   // nothing that could give the card's room back runs
    ++pf_refusals_;
    if (p.pf_waits++ == 0)
        console::detail("  [kv] request %llu on slot %d: a prefill piece at position %d was refused (%s); nothing changed, it keeps its prefilled "
                     "tokens and asks again %s\n", static_cast<unsigned long long>(p.job.id), p.slot, p.pp.pos, console::reason(err),
                     others ? "while the other requests go on" : "when the machine has the RAM");
    // parked room: at once; beside others: after their next burst (a younger prefill may go first); alone: after the RAM wait
    p.pf_retry_at = Clk::now() + std::chrono::milliseconds(room ? 0 : others ? 50 : static_cast<int>(kRamRetryMs));
    return true;
}

bool BatchPort::live_others(const Active* except) const {
    for (const auto& a : active_)
        if (a.get() != except && !a->ended) return true;
    return false;
}

// The slot of a new request and the division of the hot budget with it: pick_slot's choice; when that is the primary slot (whose request keeps its
// whole need) and its need does not fit beside the running requests, a secondary slot, where the request's hot cap is divided like the others'.
int BatchPort::choose_slot(const GenJob& job, bool others, int& usable, HotPlan& p, AdmitBlock& verdict) const {
    verdict = AdmitBlock::None;
    const int k = pick_slot(job, others, usable);
    if (k < 0) {
        verdict = AdmitBlock::Slots;
        return k;
    }
    verdict = plan_hot(&job, k, true, p) ? admit_decision(p.books, p.incoming) : AdmitBlock::Vram;
    if (verdict != AdmitBlock::Vram || k != 0 || !others || !divide_) return k;
    int alt = -1;
    for (int s = 1; s < parallel_ && alt < 0; ++s)   // a free secondary slot
        if (!slot_[s].used && !slot_[s].parked) alt = s;
    if (alt < 0)   // else the least recently used parked conversation (pick_slot's order); it is evicted
        for (int s = 1; s < parallel_; ++s)
            if (!slot_[s].used && slot_[s].parked && (alt < 0 || slot_[s].last_used < slot_[alt].last_used)) alt = s;
    if (alt < 0) return k;
    HotPlan q;
    const AdmitBlock v = plan_hot(&job, alt, true, q) ? admit_decision(q.books, q.incoming) : AdmitBlock::Vram;
    if (v == AdmitBlock::Vram) return k;
    p = q;
    verdict = v;
    usable = 0;
    return alt;
}

AdmitBlock BatchPort::admit_check(const GenJob& job) const {
    // an idle engine serves its first request on the primary slot, as the solo path does; one whose cold KV the machine's RAM refused a moment ago
    // waits for RAM (it is asked again after kRamRetryMs, a request behind it may start meanwhile)
    if (active_.empty()) return in_ram_wait(job.id) ? AdmitBlock::Ram : AdmitBlock::None;
    if (!batch_ready_ || active_count() >= cap()) return AdmitBlock::Slots;
    if (any_swapped()) return AdmitBlock::Vram;     // a swapped request waits for KV room: no admission until it is back
    if (state_pages() <= 0) return AdmitBlock::Slots;
    int usable = 0;
    HotPlan p;
    AdmitBlock verdict = AdmitBlock::None;
    choose_slot(job, true, usable, p, verdict);
    return verdict;
}

// The request could not start and nothing of it is left behind: it is worth offering again when the memory is held by requests that still run (and
// the refusal is the pool's or the cold slabs', not a request the engine cannot serve at all).
bool BatchPort::capacity_failure(const Active& a, const std::string& err) const {
    if (a.emitted > 0 || a.job.max_new <= 0) return false;
    int others = 0;
    for (const auto& x : active_)
        if (x.get() != &a && !x->ended) ++others;
    return others > 0 && is_capacity_error(err);
}

// The KV tier configuration a secondary slot's manager is created with: the primary's, sharing one staging set (every window and prefill call runs on
// one stream). When the hot budget is divided, it is made able to spill, with the Selection-LRU tables of the whole budget, and its cap is set per
// request (set_slot_budget). A secondary sequence's pages beyond its share go to the RAM tier, which changes where a page lives and no result.
KvTierConfig BatchPort::secondary_kv_config() const {
    KvTierConfig c = engine_.kv_tier_config();
    c.share_staging = staging_ ? &staging_->view() : &engine_.kv_view();
    if (divide_) c.all_vram_fits = false;
    return c;
}

bool BatchPort::prepare_slot(int k, std::string& err) {
    Slot& s = slot_[k];
    if (k == 0) return true;
    s.state = std::make_unique<SeqStateLease>();
    if (!s.state->create(engine_.pool(), nullptr, err, drafts_ && drafts_->pooled())) { s.state.reset(); return false; }
    if (!s.rope.init(err)) { s.state.reset(); return false; }
    s.kv = std::make_unique<KvTierManager>();
    if (!s.kv->init(engine_.pool(), secondary_kv_config(), err)) {
        s.kv.reset();
        s.state.reset();
        engine_.bind_sequence(nullptr);
        return false;
    }
    engine_.bind_sequence(nullptr);   // the pool delegates to the primary KV manager again (a new manager attaches itself)
    const BatchSlotInit si = slot_init(k);
    if (!engine_.window().batch_bind_slot(k, si, err)) {
        s.kv.reset();
        s.state.reset();
        engine_.bind_sequence(nullptr);
        return false;
    }
    // the slot's drafter window: pages of its state lease, given back with them (runtime/batch_draft.hpp)
    if (drafts_ && drafts_->pooled()) drafts_->bind_ring(k, s.state->draft_k, s.state->draft_v, engine_.window().stream());
    return true;
}

BatchSlotInit BatchPort::slot_init(int k) {
    Slot& s = slot_[k];
    BatchSlotInit si;
    for (int l = 0; l < 30; ++l) {
        si.gdn_rec[l] = s.state->rec[l];
        si.gdn_conv[l] = s.state->conv[l];
    }
    si.idx_tail = s.state->idx_tail;
    si.ple_hist = s.state->ple_hist;
    si.rope = s.rope.device();
    si.kv = s.kv->view();
    KvTierManager* kvp = s.kv.get();
    si.ensure_kv = [kvp](int tokens, cudaStream_t st, std::string& e) { return kvp->ensure_kv(tokens, st, e); };
    return si;
}

void BatchPort::release_slot(int k) {
    Slot& s = slot_[k];
    s.used = false;
    if (k == 0) return;
    if (s.state && drafts_ && drafts_->pooled()) drafts_->unbind_ring(k, engine_.window().stream());
    if (s.kv || s.state) engine_.window().batch_unbind_slot(k);
    if (s.kv) {
        s.kv->reset_sequence(nullptr);
        s.kv.reset();                 // the destructor returns the manager's owner
    }
    if (s.state) {
        s.state->release(nullptr);
        s.state.reset();
    }
    engine_.bind_sequence(nullptr);
}

KvTierManager* BatchPort::slot_kv(int k) {
    if (k == 0) return &engine_.primary_tiers();
    return k > 0 && k < kBatchMaxSlots ? slot_[k].kv.get() : nullptr;
}

bool BatchPort::any_swapped() const {
    for (const auto& a : active_)
        if (slot_[a->slot].swapped) return true;
    return false;
}

// Swap out: the running state and the cells go to RAM and the pool pages back. The image is the KV manager's pages
// and indexer keys of every layer (the MTP drafter's layer too: what its drafts read), in the page-image layout (the same bytes wherever a page lives),
// then the state lease of a secondary slot (GDN / conv state, indexer tail, PLE history, the drafter window), so the slot holds no pool slot while it
// is out. RAM first; when the machine's RAM is short, the prompt cache's disk tier takes it as a swap file (GPU -> host -> disk),
// written in pieces. False: neither could take it (nothing changed).
bool BatchPort::swap_out(Active& a) {
    const int k = a.slot;
    KvTierManager* kv = slot_kv(k);
    Slot& s = slot_[k];
    WindowEngine& we = engine_.window();
    if (!kv || s.swapped || a.ended || a.prefilling || a.mode != Mode::Batch || a.in_flight != 0 || we.batch_in_flight(k) != 0) return false;
    if (a.swap_failed && ms_since(a.swap_failed_at) < 1000.0) return false;   // (no RAM a moment ago: asked again once a second)
    const auto t0 = Clk::now();
    const cudaStream_t st = we.stream();
    const int pages = kv->stats().allocated_pages;
    const size_t page_img = kv->swap_image_bytes();
    const uint64_t kv_bytes = static_cast<uint64_t>(pages) * page_img;
    SeqStateLease* lease = k >= 1 && s.state && s.state->valid() ? s.state.get() : nullptr;   // (the primary's state is the engine's own buffers)
    const uint64_t lease_bytes = lease ? lease->bytes() : 0;
    const uint64_t bytes = kv_bytes + lease_bytes;
    const int held = slot_held(k);
    const int lease_slots = lease ? engine_.pool().slots_of(lease->owner()) : 0;
    auto cannot = [&](const std::string& why) {
        std::vector<uint8_t>().swap(s.swap);
        if (!a.swap_failed)
            console::detail("  [kv] request %llu on slot %d could not be swapped out (%s)\n", static_cast<unsigned long long>(a.job.id), k, console::reason(why));
        a.swap_failed = true;
        a.swap_failed_at = Clk::now();
        return false;
    };
    std::string err;
    // ---- RAM first: the image takes host RAM beyond what the engine keeps for the machine
    std::string ram_why;
    if (ram_why.empty()) {
        const uint64_t avail = host_available_now();
        const uint64_t reserve = engine_.ram_reserve_bytes();
        if (avail > 0 && avail < bytes + reserve) {
            char why[160];
            std::snprintf(why, sizeof(why), "its image needs %.0f MiB of RAM, the machine has %.0f MiB available above the reserve", static_cast<double>(bytes) / 1048576.0,
                          avail > reserve ? static_cast<double>(avail - reserve) / 1048576.0 : 0.0);
            ram_why = why;
        }
    }
    if (ram_why.empty()) {
        try {
            s.swap.resize(static_cast<size_t>(bytes));
        } catch (const std::bad_alloc&) {
            std::vector<uint8_t>().swap(s.swap);
            ram_why = "no RAM for its image";
        }
    }
    if (ram_why.empty()) {
        if (pages > 0 && !kv->export_swap_pages(0, pages, s.swap.data(), st, err)) return cannot(err);
        if (lease_bytes > 0 && !lease->copy_part(true, 0, lease_bytes, s.swap.data() + kv_bytes, st, err)) return cannot(err);
        s.swap_on_drive = false;
    } else {   // ---- the drive: the prompt cache's disk tier, in pieces
        PrefixBacking* b = engine_.prefix_backing();
        const uint64_t id = (++swap_seq_ << 8) | static_cast<uint64_t>(k);
        std::string derr = "the prompt cache has no disk tier";
        std::unique_ptr<PrefixBacking::SwapWriter> w = b ? b->swap_create(id, bytes, derr) : nullptr;
        if (!w) return cannot(ram_why + "; the drive did not take it either: " + derr);
        std::vector<uint8_t> buf;
        try {
            buf.resize(std::max<size_t>(page_img, kSwapPieceBytes));
        } catch (const std::bad_alloc&) {
            return cannot(ram_why + "; no RAM for the buffer that writes it to the drive");
        }
        const int per = std::max(1, static_cast<int>(buf.size() / std::max<size_t>(1, page_img)));
        for (int pg = 0; pg < pages; pg += per) {
            const int n = std::min(per, pages - pg);
            const size_t nb = static_cast<size_t>(n) * page_img;
            if (!kv->export_swap_pages(pg, pg + n, buf.data(), st, err) || !w->write(buf.data(), nb, err)) return cannot(ram_why + "; writing it to the drive: " + err);
        }
        for (uint64_t off = 0; off < lease_bytes; off += buf.size()) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), lease_bytes - off));
            if (!lease->copy_part(true, off, n, buf.data(), st, err) || !w->write(buf.data(), n, err)) return cannot(ram_why + "; writing it to the drive: " + err);
        }
        if (!w->finish(err)) return cannot(ram_why + "; " + err);
        s.swap_on_drive = true;
        s.swap_id = id;
        ++swaps_drive_;
    }
    // ---- everything it holds goes back: its KV manager's pool slots (its cold slabs stay its own for the way back), then a secondary slot's lease
    kv->reset_sequence(st);
    if (lease) {
        if (drafts_ && drafts_->pooled()) drafts_->unbind_ring(k, st);
        we.batch_unbind_slot(k);   // (its tables point into the lease: bound again on the way back)
        lease->release(st);
        swap_lease_slots_ += lease_slots;
    }
    s.swapped = true;
    s.swap_pages = pages;
    s.swap_kv_bytes = kv_bytes;
    s.swap_lease_bytes = lease_bytes;
    s.swapped_t0 = Clk::now();
    a.kv_wait = false;
    a.swap_failed = false;
    ++swaps_out_;
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());
    console::detail("  [kv] every running request waits for KV room: request %llu on slot %d is swapped out after %d tokens: its image (%d pages, %.1f MiB%s) "
                 "to %s, %d pool slots back (%d of its state) (%.1f ms); it resumes when the pool backs it, no request is admitted until then\n",
                 static_cast<unsigned long long>(a.job.id), k, a.emitted, pages, static_cast<double>(bytes) / 1048576.0, lease_bytes ? " with its state" : "",
                 console::reason(s.swap_on_drive ? ("the drive (" + ram_why + ")").c_str() : "RAM"), held - slot_held(k), lease ? lease_slots : 0, ms_since(t0));
    return true;
}

bool BatchPort::swap_in(Active& a) {
    const int k = a.slot;
    KvTierManager* kv = slot_kv(k);
    Slot& s = slot_[k];
    WindowEngine& we = engine_.window();
    if (!kv || !s.swapped) return false;
    const auto t0 = Clk::now();
    const cudaStream_t st = we.stream();
    std::string err;
    const bool lease_out = s.swap_lease_bytes > 0;
    // ---- what it gave back comes first: a secondary slot's state lease (pool slots; parked conversations give theirs first), then its pages and
    // its next window: the growth the batch itself asks of a slot (WindowEngine::batch_enqueue), at least every page it had
    if (lease_out) {
        bool ok = s.state->create(engine_.pool(), st, err, drafts_ && drafts_->pooled());
        for (int guard = 0; !ok && kv_pool_short(err) && parked_slots_held(-1) > 0 && guard < parallel_; ++guard) {
            reclaim_parked(engine_.pool().grantable_slots() + state_pages(), -1);
            err.clear();
            ok = s.state->create(engine_.pool(), st, err, drafts_ && drafts_->pooled());
        }
        if (!ok) return false;   // it stays out holding nothing
    }
    auto give_back = [&] {
        kv->reset_sequence(st);
        if (lease_out) s.state->release(st);
    };
    const int committed = static_cast<int>(a.hist.size()) - 1;
    const int need = std::min<int>(engine_.config().max_seq_len, std::max(s.swap_pages * kKvPageTokens, committed + 1 + kWinMaxQueued * kWinMaxT));
    bool ok = kv->ensure_kv(need, st, err);
    for (int guard = 0; !ok && (kv_pool_short(err) || kv_cold_short(err)) && parked_slots_held(-1) > 0 && guard < parallel_; ++guard) {
        kv->reset_sequence(st);   // parked conversations give their slots back first, the longest idle first (as for any running request)
        reclaim_parked(engine_.pool().grantable_slots() + 1, -1);
        err.clear();
        ok = kv->ensure_kv(need, st, err);
    }
    if (!ok) {
        give_back();   // what the attempt took goes back: it stays out holding nothing
        return false;
    }
    // ---- the bytes back where the tables name its pages now (placement changes no token)
    const size_t page_img = kv->swap_image_bytes();
    PrefixBacking* b = engine_.prefix_backing();
    auto lost = [&](const std::string& why) {   // the image cannot be read back (a drive error): the request cannot go on where it was
        give_back();
        console::detail("  [kv] request %llu on slot %d stops: its swapped-out image could not be read back (%s)\n", static_cast<unsigned long long>(a.job.id), k,
                     console::reason(why));
        a.failed = true;
        a.ended = true;
        a.err = "the saved state of this conversation could not be read back: " + why;
        return true;   // (it ends at the end of the step; finish() drops what is left of its image)
    };
    if (!s.swap_on_drive) {
        if (s.swap_pages > 0 && !kv->import_swap_pages(0, s.swap_pages, s.swap.data(), st, err)) return lost(err);
        if (lease_out && !s.state->copy_part(false, 0, s.swap_lease_bytes, s.swap.data() + s.swap_kv_bytes, st, err)) return lost(err);
    } else {
        std::unique_ptr<PrefixBacking::SwapReader> r = b ? b->swap_open(s.swap_id, err) : nullptr;
        if (!r) return lost(b ? err : "the prompt cache has no disk tier");
        std::vector<uint8_t> buf;
        try {
            buf.resize(std::max<size_t>(page_img, kSwapPieceBytes));
        } catch (const std::bad_alloc&) {
            give_back();
            return false;   // no RAM for the buffer now: it stays out and asks again
        }
        const int per = std::max(1, static_cast<int>(buf.size() / std::max<size_t>(1, page_img)));
        for (int pg = 0; pg < s.swap_pages; pg += per) {
            const int n = std::min(per, s.swap_pages - pg);
            if (!r->read(buf.data(), static_cast<size_t>(n) * page_img, err) || !kv->import_swap_pages(pg, pg + n, buf.data(), st, err)) return lost(err);
        }
        for (uint64_t off = 0; off < s.swap_lease_bytes; off += buf.size()) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), s.swap_lease_bytes - off));
            if (!r->read(buf.data(), n, err) || !s.state->copy_part(false, off, n, buf.data(), st, err)) return lost(err);
        }
    }
    // ---- a secondary slot's tables point into its new lease: bound again, its drafter window too (the bytes are its own), and its decoding begins
    // where it was (the path of a paused request that joins the batch: the window engine kept the slot's accept state)
    if (lease_out) {
        if (!we.batch_bind_slot(k, slot_init(k), err)) return lost(err);
        if (drafts_ && drafts_->pooled()) drafts_->bind_ring(k, s.state->draft_k, s.state->draft_v, st, true);
        const size_t n = a.hist.size();
        if (!we.batch_begin(k, a.hist.back(), static_cast<int>(n) - 1, n >= 3 ? a.hist[n - 3] : -1, n >= 2 ? a.hist[n - 2] : -1, err)) return lost(err);
    }
    const double out_ms = ms_since(s.swapped_t0);
    std::vector<uint8_t>().swap(s.swap);
    if (s.swap_on_drive && b) b->swap_drop(s.swap_id);
    const bool drive = s.swap_on_drive;
    s.swapped = false;
    s.swap_on_drive = false;
    s.swap_pages = 0;
    s.swap_kv_bytes = s.swap_lease_bytes = 0;
    ++swaps_in_;
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());
    console::detail("  [kv] request %llu on slot %d resumes after its swap (out %.0f ms, back %s in %.1f ms): it goes on where it was\n",
                 static_cast<unsigned long long>(a.job.id), k, out_ms, drive ? "from the drive" : "from RAM", ms_since(t0));
    return true;
}

void BatchPort::resume_swapped() {
    for (auto& a : active_) {   // (active_ is in admission order: the oldest first)
        if (!slot_[a->slot].swapped || a->ended) continue;   // an ended one drops its images in finish()
        if (!swap_in(*a)) break;                              // a younger one waits behind an older one (one whose image was lost ends)
    }
}

namespace {
int common_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}
}  // namespace

int BatchPort::pick_slot(const GenJob& job, bool others, int& usable) const {
    usable = 0;
    if (!others) return 0;   // an idle engine serves its request on the primary slot (the solo path)
    constexpr int kAffinityMin = BFuzedEngine::kPrefixBoundary;   // resumable snapshots exist only at multiples of this
    int best = -1, best_usable = 0;
    // what the prefix caches compare: the prompt with its pictures standing for their content
    std::vector<int32_t> key;
    if (job.media) key = job.media->key(job.prompt);
    const std::vector<int32_t>& cmp = job.media ? key : job.prompt;
    for (int k = 1; k < parallel_; ++k)   // a parked conversation that shares the longest prefix with the prompt
        if (slot_[k].parked) {
            const int u = std::min(common_prefix(slot_[k].prefix.cached_tokens, cmp), slot_[k].prefix.snap_pos);
            if (u >= kAffinityMin && u > best_usable) { best = k; best_usable = u; }
        }
    int prim_usable = 0;
    if (!slot_[0].used) prim_usable = std::min(common_prefix(engine_.cached_prefix_tokens(), cmp), engine_.prefix_snapshot_pos());
    if (best >= 0 && best_usable > prim_usable) { usable = best_usable; return best; }
    if (!slot_[0].used) { usable = prim_usable; return 0; }
    for (int k = 1; k < parallel_; ++k)
        if (!slot_[k].used && !slot_[k].parked) return k;
    int lru = -1;   // evict the least recently used parked conversation
    for (int k = 1; k < parallel_; ++k)
        if (slot_[k].parked && (lru < 0 || slot_[k].last_used < slot_[lru].last_used)) lru = k;
    return lru;
}

// What the engine calls that act on one sequence need to know about secondary slot k: its state, KV manager, prefix cache and rotary positions.
void BatchPort::fill_binding(int k, BFuzedEngine::SeqBinding& bind) {
    for (int l = 0; l < 30; ++l) {
        bind.gdn_rec[l] = slot_[k].state->rec[l];
        bind.gdn_conv[l] = slot_[k].state->conv[l];
    }
    bind.idx_tail = slot_[k].state->idx_tail;
    bind.ple_hist = slot_[k].state->ple_hist;
    bind.tiers = slot_[k].kv.get();
    bind.prefix = &slot_[k].prefix;
    bind.rope = &slot_[k].rope;
    bind.draft_ctx = drafts_ ? drafts_->context(k) : nullptr;   // its prefill fills its own drafter context
    bind.draft_slot = k;                                        // (MTP: the slot's context in the batch drafter, never the primary's)
}

// Lazy capture: a conversation that keeps its slot is not stored; its latest resumable point goes to the prompt cache when the slot is taken by another
// conversation, released, or the server stops. The slot's KV pages and snapshot must still be intact, so every path that resets or reuses a slot calls this first.
bool BatchPort::capture_slot(int k) {
    if (!engine_.has_prefix_backing()) return false;
    if (slot_[k].swapped) return false;   // its KV pages are in RAM as images: nothing of it is a resumable point now
    if (k == 0) return engine_.capture_sequence();   // the primary sequence is what the engine has bound unless a secondary one is
    Slot& s = slot_[k];
    if (!s.kv || !s.state || s.prefix.snap_pos <= 0) return false;
    BFuzedEngine::SeqBinding bind;
    fill_binding(k, bind);
    engine_.bind_sequence(&bind);
    const bool kept = engine_.capture_sequence();
    engine_.bind_sequence(nullptr);
    return kept;
}

void BatchPort::capture_all() {
    if (!lost_.empty()) return;   // what the card holds is worth nothing any more
    for (int k = 0; k < parallel_; ++k) capture_slot(k);
}

void BatchPort::release_parked() {
    for (int k = 1; k < kBatchMaxSlots; ++k)
        if (slot_[k].parked) {
            capture_slot(k);   // before the slot's memory goes back
            slot_[k].parked = false;
            slot_[k].prefix = BFuzedEngine::PrefixState{};
            release_slot(k);
        }
}

double BatchPort::idle() {
    engine_.window().idle_work();
    if (engine_.activity().working()) engine_.window().drain(), engine_.activity().rest();
    can_go_on();
    return -1;                                                                // whoever has work for this thread wakes it
}

// While nothing runs. Behind a sleep all weights are compared before anything is served.
bool BatchPort::can_go_on() {
    std::string why;
    if (!lost_.empty()) return false;
    if (!rest_.cards_answer(why)) lost_ = card_gone(why);
    else if (rest_.slept()) {
        const Clk_t t0 = Clk::now();
        if (engine_.window().verify_weights(why)) console::detail("  the computer has slept: all weights in memory are as they were (compared in %.1f s)\n", ms_since(t0) / 1e3), engine_.window().idle_work();
        else lost_ = card_emptied(why);
    }
    return lost_.empty();
}

bool BatchPort::admit(GenJob job, std::string& err) {
    if (!engine_.activity().working() && !can_go_on()) { err = lost_; return false; }
    engine_.activity().work();
    retryable_ = false;
    const bool others = !active_.empty();
    if (others && !batch_ready_) { err = "the engine is busy"; return false; }
    if (others && any_swapped()) {   // the room goes to the swapped request first (no admission runs while one waits)
        err = "VramPool: a running request waits for KV room (swapped out); no request is admitted until it is back";
        retryable_ = true;
        return false;
    }
    int usable = 0;
    HotPlan plan;
    AdmitBlock verdict = AdmitBlock::None;
    const int k = choose_slot(job, others, usable, plan, verdict);
    if (k < 0) { err = "no free sequence slot"; retryable_ = true; return false; }
    if (k == 0) {   // a request whose cold KV is more than this machine can ever lock is refused at once: it could never start
        const int planned = std::min<int>(engine_.config().max_seq_len, static_cast<int>(job.prompt.size()) + job.max_new);
        const uint64_t need = engine_.primary_cold_need(planned), most = engine_.cold_lock_ceiling();
        if (need > most) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: the cold KV of this request needs %.0f MiB of page-locked RAM, more than this machine can lock (%.0f MiB)",
                          kInsufficientMemory, static_cast<double>(need) / 1048576.0, static_cast<double>(most) / 1048576.0);
            err = buf;
            return false;
        }
    }
    if (k >= 1 && slot_[k].parked && usable == 0) {   // evicted: the conversation leaves the slot (its latest point goes to the prompt cache first)
        capture_slot(k);
        slot_[k].parked = false;
        slot_[k].prefix = BFuzedEngine::PrefixState{};
        release_slot(k);
    }
    if (others) {   // no solo generation may be in progress while a second request prefills: everything running joins the batch
        start_waiting(nullptr);
        engine_.window().batch_drain();
    }
    // The division of the hot budget with this request (as it stands now: an evicted conversation's slots are free). The running secondary slots
    // whose share shrinks move their oldest hot pages to cold KV first; the pool slots they leave, and the parked conversations', are its room.
    if (!plan_hot(&job, k, true, plan)) {
        err = "VramPool: the hot KV budget cannot give the running requests and this one their smallest share";
        retryable_ = others;
        return false;
    }
    // a refusal from here on gives the running slots their room back (a shrink above may have taken some of it)
    auto refuse = [&](bool retry) {
        retryable_ = retry;
        regrow_shares();
        return false;
    };
    if (others && !apply_hot(plan, false, err)) return refuse(live_others(nullptr) && is_capacity_error(err));
    const size_t ni = active_.size();   // the new request's entry of the division
    reclaim_parked(std::max(0, plan.incoming.vram_slots - slot_held(k)) + promised_slots(), k);
    auto a = std::make_unique<Active>();
    a->job = std::move(job);
    a->slot = k;
    a->kv_tokens = plan.new_tokens;
    a->fixed_slots = plan.new_fixed;
    a->hot_need = plan.new_need;
    a->hot_cap = plan.cap[ni];
    a->reserved_slots = plan.incoming.vram_slots;
    a->reserved_cold = plan.incoming.cold_bytes;
    a->t_prefill = Clk::now();
    const GenJob& j = a->job;
    if (k >= 1) {
        if (!slot_[k].kv && !prepare_slot(k, err)) return refuse(live_others(nullptr) && is_capacity_error(err));
        slot_[k].parked = false;
        if (divide_ && !set_slot_budget(k, a->hot_cap, a->hot_need, 0, err)) {
            slot_[k].prefix = BFuzedEngine::PrefixState{};
            release_slot(k);
            return refuse(live_others(nullptr) && is_capacity_error(err));
        }
        if (!reserve_cold_room(k, a->reserved_cold, promised_cold(), err)) {   // the cold KV of this request needs pinned RAM the engine could not free now
            // it goes back to the queue: offered again when a running request ends, or (nothing else runs: other programs hold the RAM) asked again
            // in a moment; the conversation goes to the prompt cache first
            const bool alone = !live_others(nullptr);
            capture_slot(k);
            slot_[k].prefix = BFuzedEngine::PrefixState{};
            release_slot(k);
            if (alone && kv_cold_short(err)) note_ram_wait(a->job.id, err);
            return refuse(is_capacity_error(err));
        }
    }
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());   // the RAM pool's give-back keeps the cold KV the running requests were promised
    a->hist = j.prompt;
    a->mode = Mode::SoloNew;   // with other requests running, finish_prefill turns it into a batch member
    {   // match the prefix cache, resume from its snapshot; the pieces below prefill the rest
        BFuzedEngine::SeqBinding bind;
        bool bound = false;
        if (k >= 1) {
            fill_binding(k, bind);
            engine_.bind_sequence(&bind);
            bound = true;
        } else {
            engine_.bind_sequence(nullptr);
        }
        // the primary slot locks its cold KV for the whole request at the start of its prefill (prompt + the reply it may produce, as admission
        // prices the other slots), so a reply never stops half way for want of page-locked RAM. A lock the machine cannot give now is not waited
        // for here (the other requests would stall): the request goes back to the queue (nothing of it changed) and is asked again
        const int planned = k == 0 ? std::min<int>(engine_.config().max_seq_len, static_cast<int>(j.prompt.size()) + j.max_new) : 0;
        const bool ok = engine_.begin_prefix_prefill(j.prompt, a->pp, err, a->job.media.get(), planned, 0);
        a->cached = static_cast<int>(engine_.last_prefix_resume_pos());
        if (bound) engine_.bind_sequence(nullptr);
        if (!ok) {
            const bool lock = k == 0 && kv_cold_short(err);   // the lock comes before the prefill touches the sequence: its conversation stays
            if (k >= 1) { slot_[k].prefix = BFuzedEngine::PrefixState{}; release_slot(k); }
            else if (!lock) engine_.reset_sequence();
            if (lock && !live_others(nullptr)) note_ram_wait(a->job.id, err);
            return refuse(lock || (live_others(nullptr) && is_capacity_error(err)));   // (alone, only the RAM of the lock is waited for)
        }
    }
    slot_[k].used = true;
    slot_[k].last_used = ++tick_;
    const bool defer = others && static_cast<int>(j.prompt.size()) - a->pp.pos > interleave_min_tokens_;
    Active* raw = a.get();
    active_.push_back(std::move(a));
    for (auto& x : active_) x->promote_blocked = false;   // the requests changed: a move that failed may succeed now
    n_active_ = active_count();
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());   // its own promise counts from now on (its KV is taken as it grows)
    publish(true);   // the status counts the request from now on (its prefill may run for seconds)
    if (defer) {   // the other requests keep decoding between the pieces: step() runs them
        raw->prefilling = true;
        return true;
    }
    bool prefilled = run_prefill_piece(*raw, 0, err);
    if (!prefilled && prefill_sits_out(*raw, err)) {   // refused, nothing changed: it goes on as a prefill in pieces (step_prefill asks again)
        raw->prefilling = true;
        return true;
    }
    if (!prefilled || !finish_prefill(*raw, err)) {
        raw->failed = true;
        raw->ended = true;
        if (raw->err.empty()) raw->err = err;
        retryable_ = capacity_failure(*raw, raw->err);
        std::vector<JobEnd> ends;
        finish(*raw, ends, false);
        if (!retryable_)   // a request that goes back to the queue is not ended: the server offers it again
            for (JobEnd& e : ends) ended_.push_back(std::move(e));
        active_.erase(std::find_if(active_.begin(), active_.end(), [&](const std::unique_ptr<Active>& x) { return x.get() == raw; }));
        n_active_ = active_count();
        engine_.set_cold_kv_promised(promised_cold(), promised_slots());
        return refuse(retryable_);
    }
    return true;
}

bool BatchPort::run_prefill_piece(Active& a, int max_tokens, std::string& err) {
    BFuzedEngine::SeqBinding bind;
    const int k = a.slot;
    if (k >= 1) {
        fill_binding(k, bind);
        engine_.bind_sequence(&bind);
    }
    reading_ = &a;
    reading_at_ = a.pp.pos;
    const bool ok = engine_.continue_prefix_prefill(a.pp, max_tokens, err, [this](int reached) { reading_at_ = reached; publish(false); });
    reading_ = nullptr;
    if (k >= 1) engine_.bind_sequence(nullptr);
    return ok;
}

std::vector<SeqView> BatchPort::views() const {
    std::vector<SeqView> v;
    v.reserve(active_.size());
    for (const auto& a : active_) v.push_back(SeqView{a->ended, a->prefilling, a->mode == Mode::Batch});
    return v;
}

size_t BatchPort::index_of(const Active* a) const {
    for (size_t i = 0; i < active_.size(); ++i)
        if (active_[i].get() == a) return i;
    return active_.size();
}

// The engine has one logits row, and every prefill piece (and decode window) overwrites it: a request that finished prefilling and is not started yet
// must sample its first token before any other prefill piece runs (runtime/port_rules.hpp).
void BatchPort::start_waiting(const Active* except) {
    for (size_t i : awaiting_before_prefill(views(), index_of(except))) {
        Active& e = *active_[i];
        if (!start_batch_member(e)) {
            e.failed = true;
            e.ended = true;
        }
    }
}

// The prefill of `a` is complete: count the prefill speed and (with other requests running) join the batch. Its KV is taken as the reply grows (the
// windows' ensure_kv), on every slot as on the primary: the experts stay on the card until a token needs their room. What admission reserved for it
// stays a promise in the books (promised_slots), and a RAM give-back keeps the places of the promised slots' experts (set_cold_kv_promised).
bool BatchPort::finish_prefill(Active& a, std::string& err) {
    const int P = static_cast<int>(a.job.prompt.size());
    a.prefilling = false;
    const double s = std::chrono::duration<double>(Clk::now() - a.t_prefill).count();
    const int fresh = P - a.cached;
    if (s > 0.0 && fresh > 0) prefill_tps_ = fresh / s;
    // With any other request live (decoding, or being prefilled in slices) the first token is sampled now: the next slice of the other request
    // would overwrite the logits row this request's first token comes from.
    if (start_at_prefill_end(views(), index_of(&a)) && !start_batch_member(a)) {
        err = a.err;
        return false;
    }
    return true;
}

bool BatchPort::step_prefill() {
    // the oldest prefilling request whose turn it is (one whose last piece was refused waits until pf_retry_at: a younger one may go first)
    Active* p = nullptr;
    Clk_t first_retry = Clk_t::max();
    bool any = false;
    for (auto& x : active_) {
        if (!x->prefilling || x->ended) continue;
        any = true;
        if (x->pf_waits > 0 && Clk::now() < x->pf_retry_at) {
            first_retry = std::min(first_retry, x->pf_retry_at);
            continue;
        }
        p = x.get();
        break;
    }
    if (!any) return false;
    if (!p) {   // every prefilling request waits for room
        bool decoding = false;
        for (auto& x : active_) decoding = decoding || (!x->ended && !x->prefilling && x->mode == Mode::Batch);
        if (!decoding) std::this_thread::sleep_until(first_retry);   // nothing decodes that could give room back: the RAM comes from the machine
        return true;
    }
    start_waiting(p);   // normally none (finish_prefill starts a request at once); a request left waiting would lose its logits row to this piece
    publish(false);
    std::string err;
    if (!run_prefill_piece(*p, piece_tokens_, err)) {
        if (prefill_sits_out(*p, err)) return true;   // refused, nothing changed: it asks again
        p->failed = true;
        p->ended = true;
        p->err = err;
        p->retry = capacity_failure(*p, err);
        return true;
    }
    if (p->pf_waits > 0) {
        console::detail("  [kv] request %llu on slot %d: its prefill goes on after %d refused pieces\n", static_cast<unsigned long long>(p->job.id), p->slot,
                     p->pf_waits);
        p->pf_waits = 0;
    }
    if (p->pp.done && !finish_prefill(*p, err)) {
        p->failed = true;
        p->ended = true;
        if (p->err.empty()) p->err = err;
        p->retry = capacity_failure(*p, p->err);
    }
    return true;
}

bool BatchPort::emit(Active& a, int32_t tok, const float* lprec) {
    const bool more = take(a, tok, lprec);
    deliver(a);
    return more && !a.ended;
}

// A token of a polled record, in order: what the next window needs is decided here (the guard has observed it; a stop token or the last token of
// the budget ends the request); the history, the emitted count and the client's stream follow in deliver().
bool BatchPort::take(Active& a, int32_t tok, const float* lprec) {
    if (a.job.guard) a.job.guard->observe(tok);
    if (is_stop(a.job, tok)) {
        a.hit_stop = true;
        a.ended = true;
        return false;
    }
    a.taken.push_back(Active::Taken{tok, lprec});
    if (a.emitted + static_cast<int>(a.taken.size()) >= a.job.max_new) {
        a.ended = true;
        return false;
    }
    return true;
}

// The taken tokens to the history and the client's stream, in order. A sink that refuses one (the client left, a stop string) or a cancel ends
// the request there: the tokens after it are not sent, and a stop token after them was never reached (as when every token went out on its own).
void BatchPort::deliver(Active& a) {
    PromptLookup* const lk = a.mode == Mode::Batch ? a.lk : nullptr;   // the slot's index follows the history (the solo path keeps its own up to date)
    for (const Active::Taken& t : a.taken) {
        a.hist.push_back(t.tok);
        if (lk) lk->append(t.tok);
        ++a.emitted;
        ++committed_;
        LogprobRow lp;
        if (t.lprec && a.job.logprob_top >= 0) logprob_row_from_record(t.lprec, a.job.logprob_top, lp);
        if (!a.job.sink->on_tokens(&t.tok, 1, t.lprec && a.job.logprob_top >= 0 ? &lp : nullptr) ||
            (a.job.cancel && a.job.cancel->load(std::memory_order_relaxed))) {
            a.host_stop = true;
            a.hit_stop = false;
            a.ended = true;
            break;
        }
    }
    a.taken.clear();
}

void BatchPort::deliver_all() {
    for (auto& a : active_)
        if (!a->taken.empty()) deliver(*a);
}

bool BatchPort::start_batch_member(Active& a) {
    WindowEngine& we = engine_.window();
    std::string err;
    const int P = static_cast<int>(a.job.prompt.size());
    if (a.mode == Mode::SoloNew) {   // prefilled on the primary slot, nothing sampled yet
        WindowRequest rq;
        rq.sampling = a.job.sampling;
        rq.history = a.job.prompt.data();
        rq.n_history = a.job.prompt.size();
        rq.prompt_len = a.job.prompt.size();
        rq.stop_ids = a.job.stop_ids;
        rq.n_stop = a.job.n_stop;
        rq.max_new = a.job.max_new;
        rq.guard = a.job.guard;
        rq.logprob_top = a.job.logprob_top;
        int32_t first = 0;
        if (!we.batch_start_request(a.slot, rq, first, err)) { a.err = err; return false; }
        a.mode = Mode::Batch;
        a.lk = nullptr;
        if (!emit(a, first, we.batch_logprob_record(a.slot, 1)) || a.job.max_new <= 1) return true;   // ended with the first token
        if (!we.batch_begin(a.slot, first, P, P >= 2 ? a.job.prompt[static_cast<size_t>(P) - 2] : -1, P >= 1 ? a.job.prompt[static_cast<size_t>(P) - 1] : -1, err)) {
            a.err = err;
            return false;
        }
        if (drafts_ && drafts_->mtp()) drafts_->begin(a.slot, first, P, we.stream());   // its MTP context's anchor (the solo path's begin of a turn)
    } else {
        // SoloPaused: the accept state is the solo path's (slot 0 shares it); the committed state is exactly after `emitted` tokens
        const size_t n = a.hist.size();
        const int32_t prev0 = n >= 3 ? a.hist[n - 3] : -1, prev1 = n >= 2 ? a.hist[n - 2] : -1;
        if (!we.batch_begin(a.slot, a.hist.back(), static_cast<int>(n) - 1, prev0, prev1, err)) { a.err = err; return false; }
        a.mode = Mode::Batch;
    }
    // its slot's prompt-lookup index holds its history (the conversation, then the token its first window feeds):
    // extended when it holds an earlier part of it (the primary slot's is the solo path's; a parked conversation's next turn), else built again
    a.lk = slot_lookup(a.slot);
    if (a.lk) a.lk->begin(a.hist.data(), a.hist.size());
    return true;
}

PromptLookup* BatchPort::slot_lookup(int slot) {
    if (!drafts_ || slot < 0 || slot >= kBatchMaxSlots) return nullptr;
    return slot == 0 ? decode_.runner.lookup() : lookups_[slot].get();
}

void BatchPort::cancel(uint64_t id) {
    if (Active* a = find_active(id)) {
        a->host_stop = true;
        a->ended = true;
    }
}

void BatchPort::finish(Active& a, std::vector<JobEnd>& finished, bool park) {
    if (a.bd_cycles > 0) {   // how its drafts did in the batch windows
        char acc[96];
        int o = 0;
        acc[0] = 0;
        for (int j = 1; j <= 3; ++j)
            if (a.bd_att[j]) o += std::snprintf(acc + o, sizeof(acc) - static_cast<size_t>(o), " %d:%.2f", j, static_cast<double>(a.bd_acc[j]) / static_cast<double>(a.bd_att[j]));
        char lk[128];
        lk[0] = 0;
        if (a.lk_cycles > 0)
            std::snprintf(lk, sizeof(lk), "; prompt lookup %llu of them, %llu of %llu drafts committed", static_cast<unsigned long long>(a.lk_cycles),
                          static_cast<unsigned long long>(a.lk_acc), static_cast<unsigned long long>(a.lk_drafts));
        console::detail("[server] request %llu (slot %d): %llu drafted batch cycles, AL %.2f, acceptance by position%s%s (batch rounds drafted %llu, one row a request %llu)\n",
                     static_cast<unsigned long long>(a.job.id), a.slot, static_cast<unsigned long long>(a.bd_cycles),
                     static_cast<double>(a.bd_tokens) / static_cast<double>(a.bd_cycles), console::ours(o ? acc : " (none)"), console::ours(lk), static_cast<unsigned long long>(bd_rounds_),
                     static_cast<unsigned long long>(bd_plain_rounds_));
    }
    if (a.kv_waits > 0)
        console::detail("  [kv] request %llu sat out %d batch bursts waiting for KV room (%s)\n", static_cast<unsigned long long>(a.job.id), a.kv_waits,
                     a.failed ? "then stopped" : "then went on");
    JobEnd e;
    e.id = a.job.id;
    e.hit_stop = a.hit_stop;
    e.cancelled = a.host_stop && a.job.cancel && a.job.cancel->load();
    e.failed = a.failed && !a.retry;
    e.retry = a.retry;
    e.err = a.err;
    e.prompt_tokens = static_cast<int>(a.job.prompt.size());
    e.cached_tokens = a.cached;
    e.completion_tokens = a.emitted;
    e.drafted = a.drafted, e.kept = a.kept;
    finished.push_back(std::move(e));
    if (slot_[a.slot].swapped) {   // it ended while out (cancelled): its images go; no page holds it, so nothing of it is parked or captured
        Slot& s = slot_[a.slot];
        std::vector<uint8_t>().swap(s.swap);
        if (s.swap_on_drive && engine_.prefix_backing()) engine_.prefix_backing()->swap_drop(s.swap_id);
        s.swapped = false;
        s.swap_on_drive = false;
        s.swap_pages = 0;
        s.swap_kv_bytes = s.swap_lease_bytes = 0;
        if (a.slot == 0) {
            slot_[0].used = false;
            engine_.window().end_request();
            engine_.release_primary_cold();
            engine_.bind_sequence(nullptr);
            engine_.reset_sequence();   // the primary's prefix cache names pages it no longer holds
        } else {
            s.prefix = BFuzedEngine::PrefixState{};
            release_slot(a.slot);
        }
        return;
    }
    if (a.slot == 0) {
        slot_[0].used = false;
        engine_.window().end_request();   // the primary slot's guard dies with the job
        engine_.release_primary_cold();   // its cold-KV slabs may go back to the system until the next request locks its own
        if (a.failed) engine_.reset_sequence();
    } else if (park && !a.failed && slot_[a.slot].prefix.snap_pos > 0 && !slot_[a.slot].prefix.filling) {   // the conversation stays resident while others run (not one cancelled in the middle of its prefill)
        slot_[a.slot].used = false;
        slot_[a.slot].parked = true;
        slot_[a.slot].last_used = ++tick_;
    } else {   // the last active request, or one that failed: the slot's memory goes back; a conversation that finished well is captured first
        if (!a.failed) capture_slot(a.slot);
        slot_[a.slot].prefix = BFuzedEngine::PrefixState{};
        release_slot(a.slot);
    }
}

void BatchPort::fail_all(const std::string& err) {
    for (auto& a : active_) {
        a->failed = true;
        a->ended = true;
        if (a->err.empty()) a->err = err;
    }
}

bool BatchPort::step_solo(Active& a) {
    SpecRequest rq;
    rq.sampling = a.job.sampling;
    rq.stop_ids = a.job.stop_ids;
    rq.n_stop = a.job.n_stop;
    rq.max_seq = engine_.config().max_seq_len;
    int polls = 0;   // at least a few cycles per step even if the arrival probe stays true (a waiting request that cannot be admitted)
    rq.pause = [this, polls]() mutable {
        if (stop_ && stop_()) return true;
        publish(false);
        ++polls;
        if (room_due_ && !(probe_ && probe_())) return true;   // the others' room goes back to the experts (step) once no request waits for it
        return polls > 16 && active_count() < cap() && arrival_waits();
    };
    if (a.mode == Mode::SoloNew) {
        rq.prompt = a.job.prompt.data();
        rq.n_prompt = a.job.prompt.size();
        rq.max_new = a.job.max_new;
        rq.pos = static_cast<int>(a.job.prompt.size());
    } else {
        const size_t n = a.hist.size();
        rq.resume = true;
        rq.anchor = a.hist.back();
        rq.prev0 = n >= 3 ? a.hist[n - 3] : -1;
        rq.prev1 = n >= 2 ? a.hist[n - 2] : -1;
        rq.pos = a.solo_pos;
        rq.max_new = a.job.max_new - a.emitted;
        rq.prompt = a.hist.data();   // the whole history up to the anchor (the prompt lookup's index continues from it)
        rq.n_prompt = n;
    }
    rq.guard = a.job.guard;
    rq.logprob_top = a.job.logprob_top;
    auto on_tok = [&](int32_t t, const float* lprec) {
        if (a.job.guard) a.job.guard->observe(t);
        a.hist.push_back(t);
        ++a.emitted;
        ++committed_;
        LogprobRow lp;
        if (lprec && a.job.logprob_top >= 0) logprob_row_from_record(lprec, a.job.logprob_top, lp);
        if (!a.job.sink->on_tokens(&t, 1, lprec && a.job.logprob_top >= 0 ? &lp : nullptr)) { a.host_stop = true; return false; }
        if (a.job.cancel && a.job.cancel->load(std::memory_order_relaxed)) { a.host_stop = true; return false; }
        return true;
    };
    GenStats gst;
    std::string err;
    const auto t0 = Clk::now();
    const int e0 = a.emitted;
    const bool generated = decode_.runner.generate(rq, on_tok, gst, err);
    a.drafted += gst.drafted, a.kept += gst.kept;
    if (!generated) {
        console::detail("[server] request %llu was stopped by an error: %s\n", static_cast<unsigned long long>(a.job.id), console::reason(err));
        a.failed = true;
        a.err = err.empty() ? "decode failed" : err;
        a.ended = true;
        return true;
    }
    const double s = std::chrono::duration<double>(Clk::now() - t0).count();
    if (s > 0.0 && a.emitted - e0 > 1) decode_tps_ = (a.emitted - e0) / s;
    last_slice_.job = a.job.id;
    last_slice_.promoted = a.promotions > 0;
    last_slice_.tokens = a.emitted - e0;
    last_slice_.ms = 1000.0 * s;
    last_slice_.st = gst;
    if (a.promotions > 0 && a.emitted > e0) {   // the drafter's context is the one the earlier requests left: how well it drafts after the move
        char acc[160];
        int o = 0;
        acc[0] = 0;
        for (int j = 1; j <= 7 && o < static_cast<int>(sizeof(acc)) - 16; ++j)
            if (gst.pos_att[j]) o += std::snprintf(acc + o, sizeof(acc) - static_cast<size_t>(o), " %d:%.2f", j, static_cast<double>(gst.pos_acc[j]) / static_cast<double>(gst.pos_att[j]));
        console::detail("[server] request %llu after its move to the primary slot: %d tokens in %.0f ms (%.1f tok/s), drafted cycles %llu, AL %.2f, acceptance by position%s\n",
                     static_cast<unsigned long long>(a.job.id), a.emitted - e0, 1000.0 * s, s > 0.0 ? (a.emitted - e0) / s : 0.0,
                     static_cast<unsigned long long>(gst.drafted_cycles),
                     gst.drafted_cycles ? static_cast<double>(gst.drafted_committed) / static_cast<double>(gst.drafted_cycles) : 0.0, console::ours(o ? acc : " (none)"));
    }
    if (gst.paused && !a.host_stop) {
        a.mode = Mode::SoloPaused;
        a.solo_pos = static_cast<int>(a.hist.size()) - 1;   // the anchor (last emitted token) is the committed state's next row
    } else {
        a.hit_stop = gst.hit_stop;
        a.ended = true;
    }
    return true;
}

bool BatchPort::drafts_gain() const {
    // DFlash2, or MTP when the batch keeps every slot's MTP context whole (without it a secondary slot's context was never filled)
    return decode_.runner.drafting() && (decode_.drafters.kind() == DraftKind::DFlash2 || (drafts_ && drafts_->mtp()));
}

// The order matters: the primary slot's last conversation goes to the prompt cache before its KV is given back; the survivor's hot cap grows to its
// whole need (the primary slot is never divided and the solo graphs read the primary's geometry) in the room that frees; only when the KV hand-over is
// possible does anything of the survivor move. Every copy is of committed state between windows, so no token changes.
bool BatchPort::promote(Active& a) {
    const auto t0 = Clk::now();
    const int k = a.slot;
    Slot& s = slot_[k];
    WindowEngine& we = engine_.window();
    std::string err;
    auto refuse = [&](const char* why) {
        console::detail("[server] request %llu stays on slot %d without drafts: %s%s%s\n", static_cast<unsigned long long>(a.job.id), k, console::ours(why),
                     err.empty() ? "" : ": ", console::reason(err));
        a.promote_blocked = true;
        return false;
    };
    if (k < 1 || !s.kv || !s.state || a.in_flight != 0 || we.batch_in_flight(k) != 0) return refuse("its slot is not ready");
    {   // its whole need must fit beside nothing else once the primary slot's last conversation is given back (its own state is still held then)
        const int state_pages = this->state_pages();
        KvShareSlot me;
        me.tokens = a.kv_tokens;
        me.held = std::max(0, slot_held(k) - state_pages) + slot_held(0);
        me.divisible = false;
        auto fits = [&] {
            return kv_share_hot(engine_.pool().page_bytes(), engine_.kv_tier_config(), {me}, static_cast<int64_t>(engine_.pool().grantable_slots()) - kAdmitMarginSlots, 0).ok;
        };
        // parked conversations give their pool slots back for a running request, as for an admission (their latest point goes to the prompt cache
        // first), the least recently used first
        for (int guard = 0; !fits() && guard < parallel_; ++guard) {
            const int before = engine_.pool().free_slots();
            reclaim_parked(before + 1, k);
            if (engine_.pool().free_slots() <= before) break;   // nothing parked is left
        }
        if (!fits()) return refuse("its whole hot need does not fit in the pool now");
    }
    we.batch_drain();
    // 1. the primary slot's last conversation leaves it (its latest point to the prompt cache); the primary sequence holds nothing after this
    engine_.bind_sequence(nullptr);
    capture_slot(0);
    engine_.reset_sequence();
    // 2. the survivor's KV in the primary's geometry: its whole need (the pages it holds keep their slots; the solo path takes the rest as it grows)
    if (divide_ && a.hot_cap < a.hot_need) {
        if (set_slot_budget(k, a.hot_need, a.hot_need, 0, err)) {
            a.hot_cap = a.hot_need;
        } else {   // the geometry may have changed with only the reservation short: the request stays, the batch tables follow the manager's geometry
            const std::string why = err;
            err.clear();
            if (we.batch_ready() && !we.batch_rebind_kv(k, s.kv->view(), err)) {
                a.failed = true;
                a.ended = true;
                a.err = err;
                return false;
            }
            err = why;
            return refuse("its hot budget did not grow to its whole need");
        }
    }
    // 2b. a primary slot planned without cold KV has no staging set to read cold pages through: the survivor's cold pages come back into VRAM
    // first (its whole need is hot now, so they fit; the same bytes, no token changes)
    if (s.kv->has_ram_pages() && !engine_.kv_view().d_decode_stage && !s.kv->rehot_cold_pages(nullptr, err))
        return refuse("its cold KV could not come back into VRAM");
    BFuzedEngine::SeqBinding bind;
    fill_binding(k, bind);
    if (!engine_.can_adopt_sequence(bind, err)) return refuse("its KV cannot be handed to the primary slot");
    // 3. the hand-over: KV pages, state, rotary positions and prefix cache to the primary sequence, then the accept state to the solo path
    const int planned = std::min<int>(engine_.config().max_seq_len, static_cast<int>(a.job.prompt.size()) + a.job.max_new);
    if (!engine_.adopt_sequence(bind, planned, err)) return refuse("the KV hand-over failed");
    if (!we.batch_promote(k, err)) {   // (the KV is the primary's now: the request cannot go back to its slot)
        a.failed = true;
        a.ended = true;
        a.err = err;
        return false;
    }
    if (drafts_) drafts_->move_to_primary(k, we.stream());   // its own drafter context (drafted batches kept it whole) becomes the solo drafter's
    // 4. the secondary slot gives its memory back (its manager holds no page now, its prefix cache moved)
    s.prefix = BFuzedEngine::PrefixState{};
    s.parked = false;
    release_slot(k);
    // 5. the request is the primary slot's: what it is promised follows (no sequence state of its own, its whole need hot)
    const int state_pages = this->state_pages();
    a.slot = 0;
    a.mode = Mode::SoloPaused;
    a.solo_pos = static_cast<int>(a.hist.size()) - 1;   // the anchor (last emitted token) is the committed state's next row
    a.fixed_slots = std::max(0, a.fixed_slots - state_pages);
    a.hot_cap = a.hot_need;
    a.reserved_slots = a.fixed_slots + a.hot_cap;
    a.reserved_cold = kv_tier_demand(kv_tier_geometry(engine_.pool().page_bytes(), engine_.kv_tier_config()), a.kv_tokens).cold_bytes;
    ++a.promotions;
    ++promotions_;
    slot_[0].used = true;
    slot_[0].last_used = ++tick_;
    engine_.set_cold_kv_promised(promised_cold(), promised_slots());
    console::detail("[server] request %llu is alone: it moved from slot %d to the primary slot after %d tokens and continues with the drafter (%.1f ms, move %d of %d)\n",
                 static_cast<unsigned long long>(a.job.id), k, a.emitted, ms_since(t0), a.promotions, kMaxPromotions);
    return true;
}

// Cached KV gives way to experts: the KV side of the pool is the tail of the experts' slots, so the requests of a batch took slots from the experts. When one
// request is left alone, what the others leave goes back to the experts at once instead of when the server is idle: (1) while not every layer expert
// is on the card, the parked conversations leave VRAM into the prompt cache (as release_parked does for an idle server; a follow-up turn finds its
// point there); (2) the KV side is packed (VramPool::compact: the lone request's pages move into the holes the others left) and its free tail goes
// back to the experts; (3) the experts with the best decayed use counts come back into the free slots from their RAM copies
// (ExpertCache::refill_free_slots). A lone request decodes slower while the others' room is held (with
// the default memory settings) and a
// 35K-token conversation goes to the prompt cache in ~0.2 s, so the room goes at once, as the lone request's move to the primary slot does (a
// request that keeps meeting new ones pays the move at most kMaxPromotions times). Bytes move between places only: no value changes.
void BatchPort::room_to_experts(Active& a) {
    if (a.ended || a.prefilling) return;
    ++a.room_steps;
    WindowEngine& we = engine_.window();
    ExpertCache& cache = engine_.expert_cache();
    we.batch_drain();
    cudaDeviceSynchronize();   // (drafts of the last burst on their own streams too: the pool's layout changes below)
    const auto t0 = Clk::now();
    const int na0 = cache.expert_slots();
    int parked = 0;
    cache.leave_device_mode();   // (the host tables say where every expert is now)
    if (!cache.refresh_lm_resident()) {
        for (int k = 1; k < kBatchMaxSlots; ++k) {
            // its latest point to the prompt cache before its memory goes back; one the prompt cache does not take stays in VRAM (nothing is
            // dropped: its next turn would read it all again)
            if (!slot_[k].parked || !capture_slot(k)) continue;
            slot_[k].parked = false;
            slot_[k].prefix = BFuzedEngine::PrefixState{};
            release_slot(k);
            ++parked;
        }
    }
    const double ms_park = ms_since(t0);
    int moved = 0, returned = 0, restored = 0;
    std::string err;
    if (!engine_.pool().compact(we.stream(), moved, returned, err)) {
        console::detail("  [kv] the KV side was not packed for request %llu: %s\n", static_cast<unsigned long long>(a.job.id), console::reason(err));
        err.clear();
    }
    const double ms_pack = ms_since(t0) - ms_park;
    if (!cache.refill_free_slots(we.stream(), restored, err))
        console::detail("  [MoE] the experts did not all come back into the free slots: %s\n", console::reason(err));
    const int na1 = cache.expert_slots();
    if (parked == 0 && na1 == na0 && restored == 0) return;
    room_parked_ += parked;
    room_slots_ += static_cast<uint64_t>(std::max(0, na1 - na0));
    room_experts_ += static_cast<uint64_t>(restored);
    ++room_returns_;
    console::detail("[server] request %llu goes on alone: %d parked conversations went to the prompt cache (%.0f ms), the KV side packed (%d slots "
                         "of its KV moved, %.0f ms), expert slots %d -> %d, %d experts back in VRAM (%.0f ms)\n",
                 static_cast<unsigned long long>(a.job.id), parked, ms_park, moved, ms_pack, na0, na1, restored, ms_since(t0) - ms_park - ms_pack);
}

int BatchPort::record_cycle_event() {
    const int i = cyc_ev_next_;
    if (!cyc_ev_[i] && cudaEventCreate(&cyc_ev_[i]) != cudaSuccess) {
        cyc_ev_[i] = nullptr;
        cudaGetLastError();
        return -1;
    }
    cyc_ev_next_ = (cyc_ev_next_ + 1) % kCycleEvents;
    return cudaEventRecord(cyc_ev_[i], engine_.window().stream()) == cudaSuccess ? i : -1;
}

bool BatchPort::step_batch(double burst_ms) {
    WindowEngine& we = engine_.window();
    // MTP: a draft the paused solo generation queued for a window that never ran changed the solo drafter's context in place (slot 0's): undone
    // before a batch window appends to it
    if (drafts_ && drafts_->mtp()) drafts_->settle_solo(we.stream());
    for (auto& a : active_)
        if (!a->ended && !a->prefilling && a->mode != Mode::Batch && !start_batch_member(*a)) {
            a->failed = true;
            a->ended = true;
        }
    for (auto& a : active_) a->kv_wait = false;   // a slot that sat out the last burst asks the pool again
    const bool can_draft = drafts_ && drafts_->ready();
    if (can_draft)
        if (DraftTap* t0 = drafts_->tap(0)) t0->new_sequence();   // a draft the paused solo generation queued for a window that never ran is not this cycle's
    struct Cyc {
        std::vector<Active*> members;
        std::vector<int> rows;           // rows of each member's segment (1 in a plain cycle)
        std::vector<uint32_t> ticket;    // the draft each member's rows verify (0: none)
        std::vector<int> lk_match;       // a member whose rows verify prompt-lookup drafts: the match behind them (-1 or empty: its drafter's)
        bool drafted = false;            // a drafted cycle (its time feeds the burst's plan)
        int ev = -1;                     // its end on the GPU timeline (record_cycle_event)
    };
    std::deque<Cyc> fifo;
    const auto t0 = Clk::now();
    std::string err;
    int cycles = 0;
    // a drafted burst runs longer: each burst ends with its pipeline drained (an arrival still ends it at once)
    const double burst = can_draft ? std::max(burst_ms, kDraftedBurstMs) : burst_ms;
    auto arrival = [&] { return active_count() < cap() && arrival_waits(); };
    auto timeup = [&] { return cycles >= 2 && (ms_since(t0) >= burst || arrival()); };
    Clk::time_point t_done = Clk::now();   // completion of the latest polled cycle: a cycle's time is completion to completion
    int ev_done = -1;                      // ... and its event: the time on the GPU timeline when both have one (a late host poll does not shorten it)
    bool first_poll = true;
    // deliver_now false (a drafted round): the tokens are only taken (BatchPort::take); the round delivers them once its next window is enqueued
    auto poll_oldest = [&](bool deliver_now = true) -> bool {
        Cyc c = std::move(fifo.front());
        fifo.pop_front();
        int toks = 0;
        for (size_t i = 0; i < c.members.size(); ++i) {
            Active* a = c.members[i];
            AcceptOut out{};
            int spins = 0;
            while (!we.batch_poll(a->slot, out)) {
                if (((++spins) & 0xFFFFF) == 0 && !we.check(err)) {
                    fail_all(err);
                    return false;
                }
            }
            --a->in_flight;
            a->rows_in_flight -= c.rows[i];
            if (a->ended) continue;   // its request ended while this cycle was queued: the rows are discarded
            const int T = c.rows[i];
            const int n = std::clamp(static_cast<int>(out.n_keep), 0, T);
            if (n < 1) { a->failed = true; a->ended = true; a->err = "unexpected batch record"; continue; }
            const float* lprec = we.batch_logprob_record(a->slot, out.seq);
            bool cut = false;
            int got = 0;
            for (int j = 0; j < n; ++j) {
                ++got;
                const float* lp_j = lprec ? lprec + static_cast<size_t>(j) * kLogprobStride : nullptr;
                if (!(deliver_now ? emit(*a, out.tokens[j], lp_j) : take(*a, out.tokens[j], lp_j))) { cut = true; break; }
            }
            toks += got;
            if (T > 1) a->drafted += static_cast<uint64_t>(T - 1), a->kept += static_cast<uint64_t>(std::min(got, n - 1));
            const int lk_match = i < c.lk_match.size() ? c.lk_match[i] : -1;
            if (T > 1 && lk_match >= 0) {   // a segment on prompt-lookup drafts: the lookup's rate learns from it (the drafter's calibration does not)
                ++a->bd_cycles;
                a->bd_tokens += static_cast<uint64_t>(got);
                ++bd_slot_cyc_[a->slot];
                bd_slot_tok_[a->slot] += static_cast<uint64_t>(got);
                const int acc = std::max(0, n - 1);   // draft n - 1 was compared and refused unless the request ended in these rows
                if (a->lk) a->lk->observe(T, acc, lk_match, n < T && !cut);
                ++a->lk_cycles;
                a->lk_drafts += static_cast<uint64_t>(T - 1);
                a->lk_acc += static_cast<uint64_t>(acc);
                ++bd_lk_segs_;
                bd_lk_drafts_ += static_cast<uint64_t>(T - 1);
                bd_lk_acc_ += static_cast<uint64_t>(acc);
                ++bd_slot_lk_[a->slot];
                bd_slot_lk_drafts_[a->slot] += static_cast<uint64_t>(T - 1);
                bd_slot_lk_acc_[a->slot] += static_cast<uint64_t>(acc);
            } else if (T > 1) {   // a drafted segment: the request's acceptance, and the batch rounds' calibration
                ++a->bd_cycles;
                a->bd_tokens += static_cast<uint64_t>(got);
                ++bd_slot_cyc_[a->slot];
                bd_slot_tok_[a->slot] += static_cast<uint64_t>(got);
                for (int j = 1; j <= T - 1 && j <= 3; ++j) {
                    if (j > n || (cut && j == n)) break;
                    ++a->bd_att[j];
                    ++bd_slot_att_[a->slot][j];
                    if (n > j) {
                        ++a->bd_acc[j];
                        ++bd_slot_acc_[a->slot][j];
                    }
                }
                float conf[7] = {};
                DraftTap* tap = drafts_ ? drafts_->tap(a->slot) : nullptr;
                const int nc = tap && c.ticket[i] ? tap->read(c.ticket[i], conf) : 0;
                CycleObs o;
                o.T = T;
                o.n_keep = n;
                o.cut = cut;
                o.conf = conf;
                o.n_conf = nc;
                drafts_->controller().observe(o);
            }
        }
        const auto now = Clk::now();
        double ms = std::chrono::duration<double, std::milli>(now - t_done).count();
        t_done = now;
        if (c.ev >= 0 && ev_done >= 0 && cudaEventSynchronize(cyc_ev_[c.ev]) == cudaSuccess) {   // (its commit is the last work of the cycle: a short wait)
            float g = 0.0f;
            if (cudaEventElapsedTime(&g, cyc_ev_[ev_done], cyc_ev_[c.ev]) == cudaSuccess && g > 0.0f) ms = g;
            else cudaGetLastError();
        }
        ev_done = c.ev;
        if (c.drafted && !first_poll) drafted_cycle_ms_ = drafted_cycle_ms_ > 0.0 ? drafted_cycle_ms_ + 0.1 * (ms - drafted_cycle_ms_) : ms;
        first_poll = false;
        return true;
    };
    // the drafts of the next drafted cycle (each member's drafter, on the engine stream behind everything queued: their records arrive after it)
    std::vector<Active*> ahead;
    std::vector<uint32_t> ahead_ticket;
    // every request drafts, as on the solo path: a lazy guard (a thinking budget) that cannot act within the window's rows takes the plain accept, one that
    // can takes the guarded accept of the drafted rows (WindowEngine::batch_enqueue_drafted), and log probabilities come per row
    auto drafts_for = [](const Active*) { return true; };
    auto launch_drafts = [&](const std::vector<Active*>& ms) {   // side by side, one stream per slot (BatchDrafts::launch)
        ahead = ms;
        ahead_ticket.assign(ms.size(), 0u);
        int ks[kBatchMaxSlots], kk[kBatchMaxSlots];
        bool want[kBatchMaxSlots];
        const int n = static_cast<int>(std::min<size_t>(ms.size(), kBatchMaxSlots));
        // a chain drafter (MTP) drafts what each slot's next window can verify (batch_drafts_ahead of its last window, within its
        // share of the round); DFlash2's block costs the same for any count and drafts them all
        const int round = drafts_->mtp() ? we.batch_round_rows(n) : 0;
        for (int i = 0; i < n; ++i) {
            ks[i] = ms[static_cast<size_t>(i)]->slot;
            want[i] = drafts_for(ms[static_cast<size_t>(i)]);
            kk[i] = drafts_->mtp() ? batch_chain_drafts(ms[static_cast<size_t>(i)]->last_rows, round, n) : kBatchSpecMax;
        }
        drafts_->set_block(batch_block(n, we.batch_round_rows(n)));   // no more drafts a slot than its share of the round verifies
        drafts_->launch(ks, want, n, we.stream(), ahead_ticket.data(), kk);
    };
    // One slot's KV could not grow and nothing was enqueued; true: the loop goes on, false: the
    // burst ends. A refusal of the pool or of a cold slab changed nothing, so the same growth can be asked
    // again. Parked conversations give their slots back first, the longest idle first (their latest point goes to the prompt cache; their cold slabs go
    // with them), and the slot asks again. Then, for a short pool, a secondary slot's hot cap becomes the slots it holds and it goes on beyond them
    // through cold KV (only where pages live changes). With neither, the slot sits out the round while the others go on (it takes no rows, drafted or
    // not), and asks again at the next burst, when a request that ended may have left room (every row of a batch is that request alone, so no token
    // changes). When no other request goes on, swap preemption: the newest waiting one is swapped out at once (its KV to RAM, its pool slots
    // back) and the others ask again; it resumes when the pool backs it (step: resume_swapped). Only when the swap cannot help (one request alone)
    // or cannot be made (no RAM for it) do they wait round after round, up to the wait the engine gives a request for RAM; then the newest ends.
    // Any other failure ends only its request.
    auto kv_refused = [&](int bad, const std::vector<Active*>& ms) -> bool {
        auto it = std::find_if(ms.begin(), ms.end(), [bad](const Active* x) { return x->slot == bad; });
        if (bad < 0 || it == ms.end()) {
            fail_all(err);
            return false;
        }
        Active& w = **it;
        const bool pool_short = kv_pool_short(err);
        if (pool_short || kv_cold_short(err)) {
            err.clear();
            const bool can_hold = pool_short && !w.kv_held && w.slot >= 1 && divide_;   // (a held cap sends more pages to cold KV: no help for a slab)
            if (parked_slots_held(-1) > 0 || can_hold) {   // (nothing may be in flight while memory moves)
                bool ok = true;
                while (ok && !fifo.empty()) ok = poll_oldest();
                if (!ok) return false;
                we.batch_drain();
                if (w.ended) return true;
                if (parked_slots_held(-1) > 0) {
                    const int held = parked_slots_held(-1);
                    reclaim_parked(engine_.pool().grantable_slots() + 1, -1);
                    console::detail("  [kv] request %llu on slot %d: parked conversations gave %d pool slots back for its KV\n",
                                 static_cast<unsigned long long>(w.job.id), bad, held - parked_slots_held(-1));
                    return true;
                }
                if (hold_slot_budget(w)) return true;
            }
            if (w.kv_waits++ == 0)
                console::detail("  [kv] request %llu on slot %d waits for KV room, the other requests go on (%s)\n", static_cast<unsigned long long>(w.job.id),
                             bad, pool_short ? "the pool refused its next pages" : "a cold-KV slab could not be had; nothing changed");
            w.kv_wait = true;
            if (ms.size() > 1 || !fifo.empty()) return true;
            {   // every running request waits: the newest waiting one is swapped out, the others ask again now
                std::vector<Active*> waiting;
                for (auto& x : active_)
                    if (x->kv_wait && !x->ended && !slot_[x->slot].swapped) waiting.push_back(x.get());
                if (waiting.size() >= 2) {
                    we.batch_drain();   // (every cycle was polled: nothing of it is in flight)
                    Active* victim = waiting.back();   // the newest
                    if (swap_out(*victim)) {
                        for (Active* x : waiting) x->kv_wait = false;
                        all_wait_ = false;
                        return true;
                    }
                }
            }
            // the swap cannot help or cannot be made: the round ends here and they ask again at the next one (a request that ends, an expert that
            // moves, RAM that comes back makes room); the newest ends only after kKvRoomWaitMs of nothing but waiting
            if (!all_wait_) {
                all_wait_ = true;
                all_wait_t0_ = Clk::now();
                console::detail("  [kv] every running request waits for KV room: they ask again round after round (up to %.0f s)\n",
                             kKvRoomWaitMs / 1000.0);
            }
            if (ms_since(all_wait_t0_) < kKvRoomWaitMs) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                return false;
            }
            all_wait_ = false;
            Active* newest = nullptr;   // the newest waiting request ends, its memory goes back at the end of the step
            for (auto& x : active_)
                if (x->kv_wait && !x->ended) newest = x.get();
            console::detail("  [kv] the KV room did not come within %.0f s: request %llu on slot %d stops%s\n", kKvRoomWaitMs / 1000.0,
                         static_cast<unsigned long long>(newest->job.id), newest->slot,
                         newest->swap_failed ? " (neither RAM nor the drive could take its image)" : "");
            newest->failed = true;
            newest->ended = true;
            newest->err = std::string("no VRAM left for this conversation beside the running requests");
            newest->retry = capacity_failure(*newest, newest->err);   // nothing sent yet: it goes back to the queue
            return false;
        }
        console::detail("  [kv] request %llu on slot %d stops, the other requests go on: %s\n", static_cast<unsigned long long>(w.job.id), bad, console::reason(err));
        w.failed = true;
        w.ended = true;
        w.err = err;
        err.clear();
        return true;
    };
    bool have_pick = false;
    int pick_arm = -1;
    for (;;) {
        publish(false);
        std::vector<int> slots;
        std::vector<Active*> members;
        if (!timeup())
            for (auto& a : active_)
                if (!a->ended && !a->prefilling && !a->kv_wait && !slot_[a->slot].swapped && a->emitted + a->rows_in_flight < a->job.max_new &&
                    a->mode == Mode::Batch) {
                    slots.push_back(a->slot);
                    members.push_back(a.get());
                }
        if (members.empty()) {
            if (fifo.empty()) break;
            if (!poll_oldest()) break;
            continue;
        }
        const int S = static_cast<int>(members.size());
        if (!have_pick) {   // the arm of the cycle about to be built (one decision per cycle)
            pick_arm = -1;
            // a round drafts when its rows give every slot at least one draft (2 rows a slot within the round's rows, batch_round_rows)
            if (can_draft && S >= 2 && S <= kBatchDraftMaxSlots &&
                2 * S <= we.batch_round_rows(S)) {
                // every round drafts; plain while experts are read from the model file, where
                // --spec auto decodes plain (config/spec_auto.hpp): every drafted row would read its own experts there
                pick_arm = engine_.expert_cache().file_tier() ? 1 : 0;
            }
            have_pick = true;
        }
        if (pick_arm != 0) {
            // ---- a plain cycle: one row a request, up to two queued (the drafts of a drafted cycle that does not come are simply not used)
            ahead.clear();
            // a lazy guard that may act in the next cycle waits until every earlier token of its request is observed
            const bool hold = !fifo.empty() && std::any_of(members.begin(), members.end(), [](Active* a) {
                return a->job.guard && a->job.guard->lazy() && !a->job.guard->idle(a->in_flight + 1);
            });
            if (fifo.size() < 2 && !hold) {
                std::vector<Drafter*> commits;   // with per-slot drafters every slot's context advances by its row (MTP: the window's commit hook)
                if (drafts_ && drafts_->ready() && !drafts_->mtp())
                    for (Active* a : members) commits.push_back(drafts_->committer(a->slot));
                int bad = -1;
                const bool queued = we.batch_enqueue(slots.data(), static_cast<int>(slots.size()), err, &bad, commits.empty() ? nullptr : commits.data());
                if (!queued) {
                    have_pick = false;
                    if (kv_refused(bad, members)) continue;
                    break;
                }
                all_wait_ = false;
                for (Active* a : members) {
                    ++a->in_flight;
                    ++a->rows_in_flight;
                    a->last_rows = 1;
                }
                ++cycles;
                if (pick_arm == 1) ++bd_plain_rounds_;
                Cyc c;
                c.members = std::move(members);
                c.rows.assign(c.members.size(), 1);
                c.ticket.assign(c.members.size(), 0u);
                c.ev = record_cycle_event();
                fifo.push_back(std::move(c));
                have_pick = false;
                continue;
            }
            if (fifo.empty()) break;
            if (!poll_oldest()) break;
            continue;
        }
        // ---- a drafted cycle: every member's drafter drafts, the host splits the rows by the drafts' chances, the window verifies them all
        if (ahead != members) launch_drafts(members);
        {   // the drafts are queued behind every cycle in flight: when their records are there, so are the cycles' results
            uint32_t spins = 0;
            for (size_t i = 0; i < ahead.size(); ++i) {
                DraftTap* t = drafts_->tap(ahead[i]->slot);
                while (ahead_ticket[i] && !t->ready(ahead_ticket[i])) {
                    F16_CPU_RELAX();
                    if ((++spins & 0x3FFu) == 0 && !we.check(err)) {
                        fail_all(err);
                        break;
                    }
                }
            }
            if (!err.empty()) break;
        }
        // The cycles in flight are taken now: their kept tokens, a stop, the budget and the guards' view (what the rows below and the next window
        // need); their tokens go to the clients once the next window is enqueued, while the GPU runs it (the output work of a step runs beside the
        // next step; the drafter ran right behind the last window, so the next window is what runs beside them). Every other way out of this branch
        // delivers them first.
        bool failed = false;
        while (!fifo.empty() && !failed) failed = !poll_oldest(false);
        if (failed) {
            deliver_all();
            break;
        }
        {   // the requests that ended in those cycles leave (their drafts are not used)
            std::vector<Active*> keep;
            std::vector<uint32_t> keep_ticket;
            for (size_t i = 0; i < ahead.size(); ++i)
                if (!ahead[i]->ended && ahead[i]->emitted + static_cast<int>(ahead[i]->taken.size()) < ahead[i]->job.max_new) {
                    keep.push_back(ahead[i]);
                    keep_ticket.push_back(ahead_ticket[i]);
                }
            ahead.swap(keep);
            ahead_ticket.swap(keep_ticket);
        }
        if (static_cast<int>(ahead.size()) < 2 || static_cast<int>(ahead.size()) != S) {   // the composition changed: decide again
            deliver_all();
            ahead.clear();
            have_pick = false;
            continue;
        }
        // the rows of each request's window: the confident shares over the calibrated chances of its drafts (as many as its drafter made: a
        // round's shorter blocks, batch_block, make fewer)
        const int n = static_cast<int>(ahead.size());
        std::vector<std::vector<double>> joint(static_cast<size_t>(n));
        float dconf[kBatchMaxSlots][7] = {};
        int dnc[kBatchMaxSlots] = {};
        for (int i = 0; i < n; ++i) {
            if (!ahead_ticket[static_cast<size_t>(i)]) continue;
            float* conf = dconf[i];
            const int nc = drafts_->tap(ahead[static_cast<size_t>(i)]->slot)->read(ahead_ticket[static_cast<size_t>(i)], conf);
            dnc[i] = nc;
            double ch[kBatchSpecMax] = {};
            drafts_->controller().draft_chances(conf, nc, kBatchSpecMax, ch);
            // only the drafts there are take rows (a chain drafted what its window may verify; DFlash2's block: what the round's block made)
            joint[static_cast<size_t>(i)].assign(ch, ch + std::clamp(nc, 0, kBatchSpecMax));
        }
        // the round's rows (batch_round_rows): every expert on the card -> the whole window, else up to the rows the expert side plans on the device
        const int round_cap = we.batch_round_rows(n);
        std::vector<int> rows = batch_confident_shares(joint, parallel_, round_cap, n);
        const int max_seq = engine_.config().max_seq_len;
        std::vector<int> dslots(static_cast<size_t>(n));
        std::vector<Drafter*> commits(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            Active* a = ahead[static_cast<size_t>(i)];
            const int got = static_cast<int>(a->taken.size());                          // taken above, delivered after the enqueue
            int& r = rows[static_cast<size_t>(i)];
            r = std::clamp(r, 1, WindowEngine::kBatchSegMaxRows);
            r = std::min(r, a->job.max_new - a->emitted - got);                          // the budget (nothing is in flight now)
            r = std::min(r, max_seq - (static_cast<int>(a->hist.size()) + got - 1));     // no row past the context
            r = std::max(r, 1);
            dslots[static_cast<size_t>(i)] = a->slot;
            commits[static_cast<size_t>(i)] = drafts_->committer(a->slot);   // (null with MTP: the window engine's commit hook)
        }
        // Prompt lookup (--suffix-draft, runtime/prompt_lookup.hpp): a request's
        // window verifies the tokens that followed an earlier repeat of its context instead of its drafter's when the lookup's policy prices them
        // higher than its drafter's window (the rows the split gave it). The lookup's first token must be the drafter's first draft (a round of
        // several requests takes no override). The lookup window is the request's whole window (up to 8 rows, its budget and context)
        // within the rows the round gets (WindowEngine::batch_lookup_round_rows). Every row is
        // verified: only which drafts a window verifies changes.
        int32_t lk_draft[kBatchMaxSlots][kCtlMaxT] = {};
        std::vector<int> lk_match(static_cast<size_t>(n), -1);
        bool any_lk = false;
        int round_total = 0;
        for (const int r : rows) round_total += r;
        const int lk_cap = std::max(round_total, we.batch_lookup_round_rows(n));
        for (int i = 0; i < n; ++i) {
            Active* a = ahead[static_cast<size_t>(i)];
            const uint32_t tk = ahead_ticket[static_cast<size_t>(i)];
            const int r = rows[static_cast<size_t>(i)];
            if (!a->lk || !tk || r < 2) continue;
            const int got = static_cast<int>(a->taken.size());
            int lim = std::min({WindowEngine::kBatchSegMaxRows, a->job.max_new - a->emitted - got, max_seq - (static_cast<int>(a->hist.size()) + got - 1)});
            lim = std::min(lim, r + lk_cap - round_total);   // the round's rows for lookup rows
            if (lim < 2) continue;
            constexpr size_t kPendMax = 64;
            int32_t pend[kPendMax];   // the taken tokens follow the delivered history (committed on the device, not delivered yet)
            if (a->taken.size() > kPendMax) continue;
            const int np = static_cast<int>(a->taken.size());
            for (int j = 0; j < np; ++j) pend[j] = a->taken[static_cast<size_t>(j)].tok;
            float lk_conf[kCtlMaxT] = {};
            const PromptLookup::Pick pk = a->lk->choose(pend, np, drafts_->tap(a->slot)->first_token(tk), dconf[i], dnc[i], r, lim,
                                                        drafts_->controller(), lk_draft[i], lk_conf, false);
            ++bd_lk_why_[a->lk->last_outcome()];
            if (pk.t < 2) continue;
            round_total += pk.t - r;
            rows[static_cast<size_t>(i)] = pk.t;
            lk_match[static_cast<size_t>(i)] = pk.match;
            any_lk = true;
        }
        batch_trim_to_class(rows, we.batch_rows());   // down to a captured graph's rows (batch_rows_class), the longest windows' last drafts first
        const int32_t* host_draft[kBatchMaxSlots] = {};
        for (int i = 0; i < n; ++i) {
            if (lk_match[static_cast<size_t>(i)] >= 0 && rows[static_cast<size_t>(i)] < 2) lk_match[static_cast<size_t>(i)] = -1;   // trimmed to its anchor
            if (lk_match[static_cast<size_t>(i)] >= 0) host_draft[i] = lk_draft[i];
        }
        int bad = -1;
        const bool queued = we.batch_enqueue_drafted(dslots.data(), rows.data(), n, commits.data(), err, &bad, any_lk ? host_draft : nullptr);
        if (!queued) {
            deliver_all();
            const std::vector<Active*> ms = ahead;   // its drafts are not used: the next cycle drafts again
            ahead.clear();
            have_pick = false;
            if (kv_refused(bad, ms)) continue;
            break;
        }
        all_wait_ = false;
        for (int i = 0; i < n; ++i) {
            ++ahead[static_cast<size_t>(i)]->in_flight;
            ahead[static_cast<size_t>(i)]->rows_in_flight += rows[static_cast<size_t>(i)];
            ahead[static_cast<size_t>(i)]->last_rows = rows[static_cast<size_t>(i)];
        }
        ++cycles;
        ++bd_rounds_;
        for (const int r : rows) bd_rows_ += static_cast<uint64_t>(r);
        Cyc c;
        c.members = ahead;
        c.rows = rows;
        c.ticket = ahead_ticket;
        for (int i = 0; i < n; ++i)
            if (rows[static_cast<size_t>(i)] < 2 || lk_match[static_cast<size_t>(i)] >= 0) c.ticket[static_cast<size_t>(i)] = 0;   // a draft it did not verify
        if (any_lk) c.lk_match = lk_match;
        c.drafted = true;
        c.ev = record_cycle_event();
        fifo.push_back(std::move(c));
        have_pick = false;
        // the next cycle's drafts right behind this one (its drafters' commits run first), unless the burst ends before it
        const std::vector<Active*> next = ahead;
        ahead.clear();
        const double planned = drafted_cycle_ms_ > 0.0 ? drafted_cycle_ms_ : 10.0;
        if (cycles >= 1 && ms_since(t0) + planned < burst && !arrival()) launch_drafts(next);
        deliver_all();   // the tokens taken above go out while the GPU runs this window and the next drafts
    }
    deliver_all();   // (nothing is left here: every way out of the drafted branch delivered)
    while (!fifo.empty()) poll_oldest();   // (after a failure the records are still polled: the ring stays consistent)
    if (drafts_ && drafts_->mtp()) {   // drafts whose window never ran (the burst ended behind them): every context as its last window left it
        int ks[kBatchMaxSlots];
        int nk = 0;
        for (auto& a : active_)
            if (nk < kBatchMaxSlots) ks[nk++] = a->slot;   // (a swapped slot's context is not in its image: it stays in place)
        drafts_->settle(ks, nk, we.stream());
    }
    return true;
}

bool BatchPort::step(std::vector<JobEnd>& finished) {
    for (JobEnd& e : ended_) finished.push_back(std::move(e));
    ended_.clear();
    if (active_.empty()) return false;
    for (auto& a : active_)
        if (!a->ended && a->job.cancel && a->job.cancel->load(std::memory_order_relaxed)) {
            a->host_stop = true;
            a->ended = true;
        }
    if (any_swapped()) {   // the swapped requests come back first, oldest first, as the pool backs them
        resume_swapped();
        bool running = false;
        Active* newest = nullptr;   // the newest request still out
        for (auto& x : active_) {
            running = running || (!x->ended && !slot_[x->slot].swapped);
            if (!x->ended && slot_[x->slot].swapped) newest = x.get();
        }
        if (!running && newest) {   // nothing runs that could give room back and the pool does not back even the oldest one
            if (!all_wait_) {
                all_wait_ = true;
                all_wait_t0_ = Clk::now();
                console::detail("  [kv] the pool cannot back the swapped requests with nothing else running: they ask again (up to %.0f s)\n",
                             kKvRoomWaitMs / 1000.0);
            }
            if (ms_since(all_wait_t0_) >= kKvRoomWaitMs) {
                all_wait_ = false;
                console::detail("  [kv] the KV room did not come within %.0f s: request %llu on slot %d (swapped out) stops\n", kKvRoomWaitMs / 1000.0,
                             static_cast<unsigned long long>(newest->job.id), newest->slot);
                newest->failed = true;
                newest->ended = true;
                newest->err = std::string("no VRAM came back for this conversation");
                newest->retry = capacity_failure(*newest, newest->err);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }
    if (active_.size() == 1 && batch_ready_ && !swapped(*active_[0])) {   // a request left alone on a secondary slot moves to the primary slot (runtime/port_rules.hpp)
        Active& a = *active_[0];
        LoneView v;
        v.live = a.ended ? 0 : 1;
        v.slot = a.slot;
        v.batch = a.mode == Mode::Batch;
        v.prefilling = a.prefilling;
        v.promotions = a.promotions;
        v.blocked = a.promote_blocked;
        if (promote_lone(v, active_count() < cap() && probe_ && probe_(), drafts_gain())) promote(a);
    }
    if (active_.size() == 1 && active_[0]->slot == 0 && active_[0]->mode == Mode::Batch && !active_[0]->ended && !swapped(*active_[0])) {   // a lone request on the primary slot continues on the solo path
        active_[0]->mode = Mode::SoloPaused;
        active_[0]->solo_pos = static_cast<int>(active_[0]->hist.size()) - 1;
    }
    // a request left alone after a batch: the others' room goes back to the experts (room_to_experts), at once as the move to the primary slot,
    // unless a request waits (its admission takes the room as it is; one that cannot be admitted leaves the probe false, and the room goes then)
    if (room_due_ && (active_.size() != 1 || active_[0]->ended || swapped(*active_[0]))) room_due_ = false;
    if (room_due_ && active_[0]->room_steps >= kMaxPromotions) room_due_ = false;   // (as the move: a request that keeps meeting new ones pays it twice)
    if (room_due_ && !active_[0]->prefilling && !(probe_ && probe_())) {
        room_due_ = false;
        room_to_experts(*active_[0]);
    }
    bool prefilling = false;
    for (auto& x : active_) prefilling = prefilling || (x->prefilling && !x->ended);
    Active* solo = nullptr;
    if (!prefilling && active_.size() == 1 && active_[0]->slot == 0 && active_[0]->mode != Mode::Batch && !active_[0]->ended && !swapped(*active_[0]))
        solo = active_[0].get();
    if (prefilling) {   // one piece of a long prompt, then the other requests decode for a while
        step_prefill();
        bool any = false;
        for (auto& x : active_) any = any || (!x->ended && !x->prefilling && x->mode == Mode::Batch);
        if (any && batch_ready_) step_batch(interleave_burst_ms_);
    } else if (solo) {
        step_solo(*solo);
    } else if (batch_ready_) {
        step_batch(burst_ms_);
    } else {
        fail_all("the engine is in an inconsistent state");
    }
    int alive = 0;
    for (auto& x : active_) alive += x->ended ? 0 : 1;
    bool left = false;
    for (size_t i = 0; i < active_.size();) {
        if (active_[i]->ended) {
            ++ended_n_;
            finish(*active_[i], finished, alive > 0);
            active_.erase(active_.begin() + static_cast<long>(i));
            engine_.set_cold_kv_promised(promised_cold(), promised_slots());
            left = true;
        } else {
            ++i;
        }
    }
    if (active_.empty()) release_parked();   // an idle server gives the memory of parked conversations back
    if (left && active_.size() == 1 && !active_[0]->ended) room_due_ = true;   // one request is left of a batch: the others' room is due back to the experts
    if (left)
        for (auto& x : active_) x->promote_blocked = false;   // the requests changed: a move that failed may succeed now
    if (left) regrow_shares();   // the room of the requests that ended: the shares of the others grow into it (parked conversations keep theirs)
    n_active_ = active_count();
    return true;
}

MemoryRow BatchPort::memory() const {
    const BFuzedEngine::WeightPlaces w = engine_.weight_places();
    MemoryRow m;
    for (int d = 0; d < (w.second ? 2 : 1); ++d) {
        MemoryRow::Card c;
        c.bus = card_address(d);
        c.weights = d ? w.second : w.card;
        c.conversations = d ? 0 : static_cast<uint64_t>(engine_.pool().taken_slots()) * engine_.pool().page_bytes();
        c.process = card_held(d);
        m.cards.push_back(std::move(c));
    }
    m.weights_ram = w.ram;
    m.weights_file = w.file;
    m.conversations_ram = engine_.primary_tiers().stats().cold_ram_used_bytes;
    for (int k = 1; k < parallel_; ++k)
        if (slot_[k].kv) m.conversations_ram += slot_[k].kv->stats().cold_ram_used_bytes;
    for (int k = 0; k < parallel_; ++k) m.conversations_ram += slot_[k].swap.size();
    return m;
}

HealthRow BatchPort::health() const {
    HealthRow h;
    h.on = engine_.window().scrub_on();
    if (!h.on) return h;
    const ScrubStats s = engine_.window().scrub_stats();
    h.passes = std::min(s.vram_passes, s.dense_passes);
    if (s.ram_slots) h.passes = std::min(h.passes, s.ram_passes);
    h.last_pass = passes_.since(h.passes);
    h.repaired = s.repairs;
    h.damaged = s.unrepaired;
    return h;
}

void BatchPort::let_go() {
    if (!active_.empty()) return;
    release_parked();
    capture_slot(0);
    engine_.reset_sequence();
}

PortInfo BatchPort::info() const {
    PortInfo i;
    i.slots = parallel_;
    i.active = n_active_.load();
    i.slot_rows.resize(static_cast<size_t>(parallel_));
    for (int s = 0; s < parallel_; ++s) i.slot_rows[static_cast<size_t>(s)].id = s;
    for (const auto& a : active_) {
        if (a->slot < 0 || a->slot >= parallel_) continue;
        SlotRow& r = i.slot_rows[static_cast<size_t>(a->slot)];
        r.busy = !a->ended;
        r.job = a->job.id;
        r.prompt_tokens = static_cast<int>(a->job.prompt.size());
        r.known_tokens = a->cached;
        r.read_tokens = a->pp.done ? r.prompt_tokens : std::max(a->pp.pos, a.get() == reading_ ? reading_at_ : 0);
        r.generated_tokens = a->emitted;
    }
    i.last_prefill_tps = prefill_tps_.load();
    i.last_decode_tps = decode_tps_.load();
    const PrefixBackingStats bs = engine_.backing_stats();
    i.prefix_hits_disk = bs.disk_hits;
    i.prefix_ram_on = bs.ram_on;
    i.prefix_disk_on = bs.disk_on;
    i.prefix_ram_hits = bs.ram_hits;
    i.prefix_ram_bytes = bs.ram_bytes;
    i.prefix_ram_entries = bs.ram_entries;
    i.prefix_ram_budget = bs.ram_budget;
    i.prefix_disk_bytes = bs.disk_bytes;
    i.prefix_disk_entries = bs.disk_entries;
    i.prefix_disk_budget = bs.disk_budget;
    i.prefix_disk_written_bytes = bs.disk_written_bytes;
    i.prefix_captured = bs.points_captured;
    i.prefix_demoted = bs.points_demoted;
    i.prefix_superseded = bs.points_superseded;
    i.prefix_flushed = bs.points_flushed;
    i.prefix_dropped = bs.points_dropped;
    i.grammar_refusals = engine_.window().guard_refusals();
    i.grammar_mask_seconds = engine_.window().guard_mask_seconds();
    i.kv_pool_free_slots = engine_.pool().free_slots();
    i.kv_pool_promised_slots = promised_slots();
    i.kv_pool_reclaimable_slots = parked_slots_held(-1);
    i.cold_kv_budget_bytes = engine_.cold_kv_budget_bytes();
    i.cold_kv_yield_bytes = engine_.cold_kv_yield_bytes();
    i.cold_kv_promised_bytes = promised_cold();
    return i;
}

}  // namespace bfuzed
