#include "models/muse/parked.hpp"

#include "dense/on_card.hpp"
#include "memory/memory_probe.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace bfuzed::muse {
void check_cells(const Model& m, const KvForms& kv, uint32_t& told) {
    if (kv.k != KvForm::Bfuzed16 && kv.v != KvForm::Bfuzed16) return;
    const uint32_t n = m.dropped_values() - told;
    told += n;
    if (n) console::detail("--kv %s: %u values lay too far below the others of their cell and were stored as nearly zero\n", console::ours(kv_forms_name(kv)), n);
}

RingCells::~RingCells() {
    for (cudaEvent_t e : used) if (e) cudaEventSynchronize(e), cudaEventDestroy(e);
    if (at) cudaFreeHost(at);
}

Parked::~Parked() {
    for (size_t i = 0; i < cards_.size(); ++i) {
        const dense::OnCard on(cards_[i].device);
        if (i < side_.size()) cudaStreamSynchronize(side_[i]), cudaStreamDestroy(side_[i]);
        if (i < read_.size()) cudaEventDestroy(read_[i]);
    }
    if (staging_) cudaFreeHost(staging_);
}

std::unique_ptr<Parked> Parked::make(const std::vector<dense::Stage>& cards, const std::vector<cudaStream_t>& main, const ParkedConfig& c, std::string& err) {
    std::unique_ptr<Parked> made(new Parked);
    Parked& p = *made;
    p.c_ = c;
    p.cards_ = cards;
    p.main_ = main;
    for (const dense::Stage& s : cards) {
        const dense::OnCard on(s.device);
        cudaStream_t side = nullptr;
        cudaEvent_t e = nullptr;
        if (cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) == cudaSuccess) p.side_.push_back(side);
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess) p.read_.push_back(e);
        if (!side || !e) { err = "no memory for the copies of conversations"; return nullptr; }
    }
    return made;
}

size_t Parked::card(int device) const {
    return static_cast<size_t>(std::find_if(cards_.begin(), cards_.end(), [&](const dense::Stage& s) { return s.device == device; }) - cards_.begin());
}

bool Parked::copy(const std::vector<KvCache::Bytes>& cells, uint8_t* ram, bool back, std::string& err) {
    if (!staging_ && cudaHostAlloc(&staging_, 2 * kStaging, cudaHostAllocPortable) != cudaSuccess) { staging_ = nullptr; err = "no pinned RAM to move a conversation"; return false; }
    struct Piece { uint8_t *card, *ram; size_t n; int device; };
    std::vector<Piece> piece;
    for (const KvCache::Bytes& c : cells)
        for (size_t i = 0; i < c.n; i += kStaging, ram += piece.back().n) piece.push_back({c.at + i, ram, std::min(kStaging, c.n - i), c.device});
    // a card copies one half of the staging memory while the host copies the other
    for (size_t i = 0; i <= piece.size(); ++i) {
        uint8_t *const now = staging_ + i % 2 * kStaging, *const other = staging_ + (i + 1) % 2 * kStaging;
        if (back && i < piece.size()) std::memcpy(now, piece[i].ram, piece[i].n);
        cudaError_t e = i ? cudaStreamSynchronize(side_[card(piece[i - 1].device)]) : cudaSuccess;
        if (i < piece.size()) {
            const Piece& p = piece[i];
            const dense::OnCard on(p.device);
            const cudaError_t f = cudaMemcpyAsync(back ? p.card : now, back ? now : p.card, p.n, back ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, side_[card(p.device)]);
            if (e == cudaSuccess) e = f;
        }
        if (e != cudaSuccess) { err = std::string("the card, moving a conversation: ") + cudaGetErrorString(e); return false; }
        if (!back && i) std::memcpy(piece[i - 1].ram, other, piece[i - 1].n);
    }
    return true;
}

void Parked::send(const std::vector<KvCache::Bytes>& cells, RingCells& r, bool back) {
    uint8_t* ram = r.at;
    for (const KvCache::Bytes& c : cells) {
        const dense::OnCard on(c.device);
        cudaMemcpyAsync(back ? c.at : ram, back ? ram : c.at, c.n, back ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, side_[card(c.device)]);
        ram += c.n;
    }
    for (size_t i = 0; i < cards_.size(); ++i) {
        const dense::OnCard on(cards_[i].device);
        cudaEventRecord(r.used[i], side_[i]);
        cudaStreamQuery(side_[i]);                            // Windows: hands the queued work to the card now
    }
}

void Parked::wait(const RingCells& r) const { for (cudaEvent_t e : r.used) cudaEventSynchronize(e); }

bool Parked::ready(const Held& h) const {
    return h.points.empty() || std::all_of(h.points.back().cells->used.begin(), h.points.back().cells->used.end(), [](cudaEvent_t e) { return cudaEventQuery(e) != cudaErrorNotReady; });
}

// Memory for one more point of h: nobody's, new, or that of its oldest one.
std::shared_ptr<RingCells> Parked::room(Held& h) {
    while (h.points.size() >= static_cast<size_t>(kPoints)) h.points.erase(h.points.begin());
    for (;; h.points.erase(h.points.begin())) {
        for (const std::shared_ptr<RingCells>& r : pool_) if (r.use_count() == 1) return r;
        const uint64_t free = host_available_now();
        if (pool_.size() * kBytes < most_bytes(c_.conversations) && (!free || free > c_.ram_floor + kBytes)) {
            const auto r = std::make_shared<RingCells>();
            bool ok = cudaHostAlloc(&r->at, kBytes, cudaHostAllocPortable) == cudaSuccess;
            if (!ok) r->at = nullptr;
            for (const dense::Stage& s : cards_) {
                const dense::OnCard on(s.device);
                ok = ok && cudaEventCreateWithFlags(&r->used.emplace_back(nullptr), cudaEventDisableTiming) == cudaSuccess;
            }
            if (ok) return pool_.emplace_back(r);
        }
        if (h.points.empty()) return nullptr;
    }
}

bool Parked::mark(Held& h, const KvCache& kv) {
    const int64_t at = place_at(h.chunks);
    if (at < kLeast || (!h.points.empty() && h.points.back().at == at)) return true;
    const std::shared_ptr<RingCells> r = room(h);
    if (!r) return false;
    for (size_t i = 0; i < cards_.size(); ++i) {              // behind the chunks, which write what is copied
        const dense::OnCard on(cards_[i].device);
        cudaEventRecord(read_[i], main_[i]);
        cudaStreamWaitEvent(side_[card(cards_[i].device)], read_[i], 0);
    }
    send(kv.ring_of(std::max<int64_t>(0, at - kWindow), at), *r, false);
    h.points.push_back({at, r});
    return true;
}

void Parked::restore(const Held& h, const KvCache& kv) {
    const int64_t at = h.points.back().at;
    send(kv.ring_of(std::max<int64_t>(0, at - kWindow), at), *h.points.back().cells, true);
}

void Parked::report(PortInfo& i) const {
    if (!cache_) return;
    const PrefixBackingStats s = cache_->stats();
    i.prefix_hits_disk = s.disk_hits;
    i.prefix_ram_on = s.ram_on, i.prefix_disk_on = s.disk_on;
    i.prefix_ram_hits = s.ram_hits, i.prefix_ram_bytes = s.ram_bytes, i.prefix_ram_entries = s.ram_entries, i.prefix_ram_budget = s.ram_budget;
    i.prefix_disk_bytes = s.disk_bytes, i.prefix_disk_entries = s.disk_entries, i.prefix_disk_budget = s.disk_budget, i.prefix_disk_written_bytes = s.disk_written_bytes;
    i.prefix_captured = s.points_captured, i.prefix_demoted = s.points_demoted, i.prefix_superseded = s.points_superseded, i.prefix_flushed = s.points_flushed, i.prefix_dropped = s.points_dropped;
}

int64_t Parked::find(const std::vector<int32_t>& prompt, const PromptShape& p) const {
    return cache_ && p.chunks >= kPlace ? cache_->find(prompt.data(), static_cast<size_t>(p.chunks) + 1) : 0;
}

// `point`: where the rings' cells lie in RAM; null: they are in the rings still. What cannot be kept is computed again.
void Parked::store(const std::vector<int32_t>& tokens, int64_t at, const KvCache& kv, const RingCells* point, StateImage& state) {
    std::string err;
    const std::vector<KvCache::Bytes> ring = kv.ring_of(std::max<int64_t>(0, at - kWindow), at);
    const size_t n = KvCache::size(ring) / sizeof(float);
    if (point) {
        wait(*point);
        const float* const x = reinterpret_cast<const float*>(point->at);
        state.gdn.assign(x, x + n);
    } else {
        state.gdn.resize(n);
        if (!copy(ring, reinterpret_cast<uint8_t*>(state.gdn.data()), false, err)) return;
    }
    cache_->store(tokens.data(), static_cast<int>(at), state, [&](int page0, int page1, uint8_t* to, std::string& e) { return copy(kv.rows_of(page0 * kPlace, page1 * kPlace), to, false, e); });
}

// The end of the reply, for a client that sends it back whole, and the end of the last prompt, for one that leaves out the thinking.
void Parked::store(const Held& h, const KvCache& kv) {
    if (!cache_) return;
    const int64_t prompt = h.prompt_end(), least = std::max<int64_t>(cache_->min_tokens(), kPlace);
    for (const int64_t at : {h.drops ? 0 : h.end(), prompt}) {
        if (at < least || cache_->find(h.tokens.data(), static_cast<size_t>(at) + 1) == at) continue;
        const auto p = std::find_if(h.points.begin(), h.points.end(), [&](const Held::Point& x) { return x.at == at; });
        if (p == h.points.end() && at + c_.spare < h.reached) continue;                                             // the rings have moved on
        StateImage state;
        state.keep = static_cast<int>(prompt);
        if (at == prompt && h.end()) state.idxtail = {1.f};   // there was a reply behind it: whoever goes on here has left it out
        store(h.tokens, at, kv, p == h.points.end() ? nullptr : p->cells.get(), state);
    }
}

void Parked::store_shared(const std::vector<int32_t>& prompt, int64_t at, const KvCache& kv) {
    if (!cache_ || at < cache_->min_tokens() || cache_->find(prompt.data(), static_cast<size_t>(at) + 1) == at) return;
    StateImage state;
    state.shared = true;
    store(prompt, at, kv, nullptr, state);
}

bool Parked::load(const std::vector<int32_t>& prompt, int64_t place, Held& h, const KvCache& kv) {
    StateImage state;
    std::string err;
    const std::vector<KvCache::Bytes> ring = kv.ring_of(std::max<int64_t>(0, place - kWindow), place);
    const size_t n = KvCache::size(ring);
    h = Held{};
    if (!cache_->load(prompt.data(), static_cast<int>(place), state, [&](int page0, int page1, const uint8_t* from, std::string& e) {
            return copy(kv.rows_of(page0 * kPlace, page1 * kPlace), const_cast<uint8_t*>(from), true, e);
        }, err) || state.gdn.size() * sizeof(float) != n) return false;
    if (const std::shared_ptr<RingCells> r = room(h)) {       // the way back into the rings is a point of the conversation, too
        wait(*r);
        std::memcpy(r->at, state.gdn.data(), n);
        send(ring, *r, true);
        h.points.push_back({place, r});
    } else if (!copy(ring, reinterpret_cast<uint8_t*>(state.gdn.data()), true, err)) {
        return false;
    }
    h.tokens.assign(prompt.begin(), prompt.begin() + place);
    h.from = h.chunks = h.n = h.reached = h.brought = place;
    h.drops = !state.idxtail.empty();
    return true;
}

}  // namespace bfuzed::muse
