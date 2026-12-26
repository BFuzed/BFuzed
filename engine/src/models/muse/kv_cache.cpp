#include "models/muse/kv_cache.hpp"

#include "dense/on_card.hpp"
#include "memory/vmm.hpp"

#include <algorithm>

namespace bfuzed::muse {
namespace {
constexpr int window_layers(int l) { return l - l / 4; }      // before layer l
int64_t ring_row_of(int first, int last) { return 2 * KvCache::kCell * (window_layers(last) - window_layers(first)); }
int64_t row_of(int first, int last, KvForms f) { return KvRowPlan(f, last / 4 - first / 4).bytes(); }
int64_t pieces_of(int64_t cells, int64_t bytes) { return CardRange::pieces(cells * bytes); }

}  // namespace

CardRange::~CardRange() {
    give_back();
    if (at_) vmm::release_range(at_, static_cast<uint64_t>(room_ * kPiece));
}

bool CardRange::open(int64_t bytes, std::string& err) {
    if (vmm::granularity() != static_cast<uint64_t>(kPiece)) { err = "this driver gives card memory in pieces of another size than 2 MiB"; return false; }
    room_ = pieces(bytes);
    if (room_ && !(at_ = vmm::reserve(static_cast<uint64_t>(room_ * kPiece)))) { err = "no address range of " + std::to_string(room_ * kPiece >> 20) + " MiB"; return false; }
    return true;
}

bool CardRange::back(int64_t bytes, std::string& err) {
    while (pieces() < pieces(bytes)) {
        const unsigned long long h = pieces() < room_ ? vmm::map(at_ + backed(), kPiece) : 0;
        if (!h) { err = "no VRAM"; return false; }
        mem_.push_back(h);
    }
    return true;
}

void CardRange::give_back() {
    for (size_t i = 0; i < mem_.size(); ++i) vmm::unmap(at_ + i * kPiece, kPiece, mem_[i]);
    mem_.clear();
}

int64_t KvCache::pieces(int64_t positions, int first, int last, KvForms global, int ring) {
    return pieces_of(std::min<int64_t>(positions, ring), ring_row_of(first, last)) + pieces_of(positions, row_of(first, last, global));
}

int64_t KvCache::positions(uint64_t room, int first, int last, KvForms global, int ring) {
    int64_t lo = 0, hi = kMaxContext + kSpareCells;
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (bytes(mid, first, last, global, ring) <= room) lo = mid; else hi = mid - 1;
    }
    return lo;
}

int64_t KvCache::pieces() const {
    int64_t n = 0;
    for (size_t c = 0; c < part_.size(); ++c) n += pieces_on(c);
    return n;
}

bool KvCache::open(int64_t context, const std::vector<dense::Stage>& cards, std::string& err, KvForms global, int ring) {
    context_ = context;
    ring_cells_ = ring;
    row_cells_ = context + kSpareCells;
    global_ = global;
    for (const dense::Stage& c : cards) {
        const dense::OnCard on(c.device);
        Part& p = part_.emplace_back();
        p.card = c;
        p.ring_row = ring_row_of(c.first, c.last);
        p.row = row_of(c.first, c.last, global);
        if (!p.ring.open(ring_cells_ * p.ring_row, err) || !p.rows.open(row_cells_ * p.row, err)) return false;
    }
    return true;
}

void KvCache::give_back() {
    for (Part& p : part_) {
        const dense::OnCard on(p.card.device);
        p.ring.give_back();
        p.rows.give_back();
    }
    backed_ = 0;
}

bool KvCache::back(int64_t positions, std::string& err) {
    if (positions > row_cells_) { err = "position " + std::to_string(positions - 1) + " lies past the context of " + std::to_string(context_) + " tokens"; return false; }
    bool ok = true;
    int64_t backed = row_cells_;
    for (Part& p : part_) {
        const dense::OnCard on(p.card.device);
        ok = ok && p.ring.back(std::min(positions, ring_cells_) * p.ring_row, err) && p.rows.back(positions * p.row, err);
        if (p.ring_row && p.ring.backed() < ring_cells_ * p.ring_row) backed = std::min(backed, p.ring.backed() / p.ring_row);
        if (p.row) backed = std::min(backed, p.rows.backed() / p.row);
    }
    backed_ = backed;
    if (!ok) err = "no VRAM for more than " + std::to_string(backed_) + " tokens of context";
    return ok;
}

std::vector<KvCache::Bytes> KvCache::cells(int64_t positions) const {
    std::vector<Bytes> b;
    for (const Part& p : part_) {
        if (p.ring_row) b.push_back({p.card.device, p.ring.at(), static_cast<size_t>(std::min(positions, ring_cells_) * p.ring_row)});
        if (p.row) b.push_back({p.card.device, p.rows.at(), static_cast<size_t>(positions * p.row)});
    }
    return b;
}

std::vector<KvCache::Bytes> KvCache::rows_of(int64_t from, int64_t to) const {
    std::vector<Bytes> b;
    for (const Part& p : part_)
        if (p.row) b.push_back({p.card.device, p.rows.at() + from * p.row, static_cast<size_t>((to - from) * p.row)});
    return b;
}

std::vector<KvCache::Bytes> KvCache::ring_of(int64_t from, int64_t to) const {
    std::vector<Bytes> b;
    for (const Part& p : part_)
        for (int64_t at = from, n = 0; p.ring_row && at < to; at += n) {
            const int64_t cell = at % ring_cells_;
            n = std::min(to - at, ring_cells_ - cell);
            b.push_back({p.card.device, p.ring.at() + cell * p.ring_row, static_cast<size_t>(n * p.ring_row)});
        }
    return b;
}

LayerKv KvCache::layer(int l, bool here) const {
    size_t c = 0;
    while (l >= part_[c].card.last) ++c;
    const Part& p = part_[c];
    const bool global = global_layer(l);
    LayerKv kv;
    kv.form = global ? global_ : kRingForms;
    const int first = global ? p.card.first / 4 : window_layers(p.card.first), last = global ? p.card.last / 4 : window_layers(p.card.last), i = (global ? l / 4 : window_layers(l)) - first;
    const KvRowPlan row(kv.form, last - first);
    const size_t base = !here ? 0 : reinterpret_cast<size_t>(global ? p.rows.at() : p.ring.at());
    kv.k = reinterpret_cast<void*>(base + static_cast<size_t>(row.at(i, 0)));
    kv.v = reinterpret_cast<void*>(base + static_cast<size_t>(row.at(i, 1)));
    kv.k_side = static_cast<int32_t>(row.side(i, 0) - row.at(i, 0)), kv.v_side = static_cast<int32_t>(row.side(i, 1) - row.at(i, 1));
    kv.k_stride = kv.v_stride = global ? p.row : p.ring_row;
    kv.cells = global ? row_cells_ : ring_cells_;
    return kv;
}

}  // namespace bfuzed::muse
