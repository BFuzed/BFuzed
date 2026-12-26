#pragma once
// The keys and values of one conversation of Muse Glimmer on the card. Those of the global layers, one a position, have any two forms (kv/kv_form.hpp); those of the window layers are FP16 words.
// The cells are laid out as the attention kernels take them (models/muse/attention.hpp). Over several cards every layer's cells lie on the card that runs the layer.
#include "dense/split.hpp"
#include "models/muse/attention.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed::muse {
inline constexpr int kSpareCells = 64;       // past the context: a window may start at the last position, its other rows are then not kept

inline constexpr KvForms kRingForms{KvForm::Fp16, KvForm::Fp16};                  // of the window layers' cells, whatever the global ones have: BF16 words would be as long and err more

// A position in `layers` global layers, side by side: the halves of layer after layer (kv/kv_form.hpp), keys, then values; behind them the sides: layer after layer too where those of keys and of
// values are alike, else all of the larger kind first, so that every side lies on a multiple of its size. A reader takes the 16 bytes around a side anyway, so what fills them up is lost once a
// position, not once a layer.
struct KvRowPlan {
    int64_t layers, halves[2], sides[2];                      // bytes of a layer: keys, values
    KvRowPlan(KvForms f, int layers)
        : layers(layers), halves{2 * kv_half_bytes(f.k), 2 * kv_half_bytes(f.v)}, sides{kv_side_bytes(f.k), kv_side_bytes(f.v)} {}
    int64_t bytes() const { return (layers * (halves[0] + halves[1] + sides[0] + sides[1]) + 15) / 16 * 16; }
    int64_t at(int i, int kind) const { return i * (halves[0] + halves[1]) + kind * halves[0]; }                     // of the i-th layer's keys, values
    int64_t side(int i, int kind) const {                                                                            // and of their side
        const int64_t own = sides[kind], other = sides[1 - kind], behind = layers * (halves[0] + halves[1]);
        return behind + (own == other ? (2 * i + kind) * own : i * own + (other > own ? layers * other : 0));
    }
};

// Addresses on a card for the longest a thing may become, memory from their start on as it grows, in pieces: what a graph holds never moves. On the card that is current.
class CardRange {
public:
    static constexpr int64_t kPiece = 2 << 20;
    static constexpr int64_t pieces(int64_t bytes) { return (bytes + kPiece - 1) / kPiece; }

    CardRange() = default;
    CardRange(CardRange&& o) noexcept : at_(std::exchange(o.at_, nullptr)), room_(o.room_), mem_(std::move(o.mem_)) {}
    ~CardRange();
    bool open(int64_t bytes, std::string& err);
    bool back(int64_t bytes, std::string& err);               // memory for the first `bytes` bytes; false: as far as it went
    void give_back();                                         // all of it; nothing on the card may still use it
    uint8_t* at() const { return at_; }
    int64_t backed() const { return static_cast<int64_t>(mem_.size()) * kPiece; }
    int64_t pieces() const { return static_cast<int64_t>(mem_.size()); }

private:
    uint8_t* at_ = nullptr;
    int64_t room_ = 0;                                        // pieces the addresses are for
    std::vector<unsigned long long> mem_;                     // the memory behind piece i
};

// Window layers have a ring; global layers have a cell for every position of the context. The cells of a position lie side by side: on a card those of all its window layers in one
// range of addresses, those of all its global layers in another, both reserved from the start. Memory comes in pieces as the conversation grows, so a short one takes little, and
// nothing a graph holds ever moves.
class KvCache {
public:
    static constexpr int64_t kCell = kKvDim * 2;                                  // bytes of a position's keys in a window layer, and of its values
    static constexpr int64_t kRingRow = 2 * kWindowLayers * kCell;                // of a position in all window layers: 39,936
    static constexpr int64_t kPiece = CardRange::kPiece;
    static constexpr uint32_t kLayout = 2;                                        // of these rows: a conversation stored in another one is not taken
    static constexpr int kRing = (kWindow + 2048 + 95) / 96 * 96;                 // cells of a ring: the window and the longest call, whole tiles of the prompt attention's keys

    KvCache() = default;
    ~KvCache() { give_back(); }
    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;

    // Addresses only. `cards`: of the model's layers (Model::stages).
    bool open(int64_t context, const std::vector<dense::Stage>& cards, std::string& err, KvForms global = {}, int ring = kRing);
    bool back(int64_t positions, std::string& err);                               // gives the cells of positions 0 .. positions - 1 their memory
    void give_back();                                                             // all of it; nothing on a card may still use the cells
    int64_t context() const { return context_; }
    const KvForms& forms() const { return global_; }                              // of the global layers' cells
    int64_t backed() const { return backed_; }                                    // positions whose cells have memory
    int64_t pieces() const;                                                       // the memory it holds, on all cards
    int64_t pieces_on(size_t card) const { return part_[card].ring.pieces() + part_[card].rows.pieces(); }
    LayerKv layer(int l) const { return layer(l, true); }
    LayerKv layer_in_any(int l) const { return layer(l, false); }                 // for KvRows with a table: conversations of one shape have a layer at the same offsets
    struct Bytes { int device; uint8_t* at; size_t n; };
    std::vector<Bytes> cells(int64_t positions) const;                            // where the cells of positions 0 .. positions - 1 lie, for a copy of the conversation
    std::vector<Bytes> rows_of(int64_t from, int64_t to) const;                   // those of positions from .. to - 1 in the global layers
    std::vector<Bytes> ring_of(int64_t from, int64_t to) const;                   // and in the window layers: the last ones written, at most a ring full of them
    static size_t size(const std::vector<Bytes>& b) { size_t n = 0; for (const Bytes& x : b) n += x.n; return n; }
    uint8_t* ring(size_t card = 0) const { return part_[card].ring.at(); }        // the two ranges on a card
    uint8_t* rows(size_t card = 0) const { return part_[card].rows.at(); }

    // What `positions` positions of these layers take, on their card; and the most positions that fit in so much memory.
    static int64_t pieces(int64_t positions, int first = 0, int last = kLayers, KvForms global = {}, int ring = kRing);
    static uint64_t bytes(int64_t positions, int first = 0, int last = kLayers, KvForms global = {}, int ring = kRing) {
        return static_cast<uint64_t>(pieces(positions, first, last, global, ring) * kPiece);
    }
    static int64_t positions(uint64_t bytes, int first = 0, int last = kLayers, KvForms global = {}, int ring = kRing);
    static int64_t token_bytes(KvForms global) { return KvRowPlan(global, kGlobalLayers).bytes(); }                              // of one more position, once the rings are full

private:
    struct Part {                                                                 // on a card
        dense::Stage card;
        int64_t ring_row = 0, row = 0;                                            // bytes of a position in its window layers, in its global layers
        CardRange ring, rows;
    };
    LayerKv layer(int l, bool here) const;
    int64_t context_ = 0, ring_cells_ = 0, row_cells_ = 0, backed_ = 0;
    KvForms global_;
    std::vector<Part> part_;
};

}  // namespace bfuzed::muse
