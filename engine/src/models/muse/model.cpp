// Loading (models/muse/model.hpp): the tables, the heads of all blobs, the placement, then one walk over the file that puts every byte where it belongs. No second copy of the
// file is ever in RAM: a piece goes from the disk into a pinned buffer and from there to the card.
#include "models/muse/model.hpp"

#include "cache/range_reader.hpp"
#include "cache/tensor_walk.hpp"
#include "dense/on_card.hpp"
#include "memory/memory_probe.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <future>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <utility>

namespace bfuzed::muse {
namespace {
double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr char kPrefix[] = "model.language_model.";
constexpr uint64_t kMovable = 4u << 20;                       // a smaller part is not worth a copy of its own in every window
constexpr uint64_t kTables = 16u << 20;                       // norms, rotary tables and a counter of a card
constexpr double kBusGbps = 25;                               // from RAM to a card whose link nobody knows, for the split alone: any number far below the cards' own memory gives the same cut

struct Role { const char* name; int rows, cols; Step step; dense::Matrix Layer::* at; };
const Role kRoles[] = {                                       // in the order a window reads them
    {"self_attn.q_proj", kQDim, kWidth, kStepAttn, &Layer::q},         {"self_attn.k_proj", kKvDim, kWidth, kStepAttn, &Layer::k},
    {"self_attn.v_proj", kKvDim, kWidth, kStepAttn, &Layer::v},        {"self_attn.gate_proj", kQDim, kWidth, kStepAttn, &Layer::gate},
    {"self_attn.o_proj", kWidth, kQDim, kStepOut, &Layer::o},          {"mlp.gate_proj", kFfn, kWidth, kStepMlp, &Layer::mlp_gate},
    {"mlp.up_proj", kFfn, kWidth, kStepMlp, &Layer::mlp_up},           {"mlp.down_proj", kWidth, kFfn, kStepDown, &Layer::mlp_down},
};
struct Norm { const char* name; const float* Layer::* at; };
const Norm kNorms[] = {{"input_layernorm", &Layer::w_in}, {"post_attention_layernorm", &Layer::w_post_attn}, {"pre_feedforward_layernorm", &Layer::w_pre_mlp}, {"post_feedforward_layernorm", &Layer::w_post_mlp}};

template <class F>
void on_threads(uint32_t n, F&& fn) {
    std::atomic<uint32_t> next{0};
    std::mutex mu;
    std::exception_ptr bad;
    const auto work = [&] {
        try {
            for (uint32_t k; (k = next.fetch_add(1)) < n;) fn(k);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(mu);
            bad = std::current_exception();
            next = n;
        }
    };
    std::vector<std::thread> t;
    try {
        for (unsigned i = 1, m = std::clamp(std::thread::hardware_concurrency() * 3 / 4, 1u, 32u); i < m; ++i) t.emplace_back(work);
    } catch (const std::exception&) {                         // no more threads: those that there are do it, and this one
    }
    work();
    for (std::thread& x : t) x.join();
    if (bad) std::rethrow_exception(bad);
}

float of_bf16(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

struct ModelLoader {
    const ModelConfig& c;
    Model& m;
    std::string& err;

    BFuzedHeader header{};
    std::vector<BFuzedDenseEntry> table;
    F16Sums sums;
    std::unordered_map<std::string, int> by_name;

    struct Blob {                                             // a matrix of the file: what stays on the card and what may stream, parts 2 i and 2 i + 1 of the placement
        int entry = 0;
        dense::Matrix* out = nullptr;
        int rows = 0, cols = 0, step = 0;
        alignas(8) uint8_t head[128] = {};
        uint64_t fixed_at = 0, fixed = 0, moving_at = 0, moving = 0;   // offsets inside the blob, bytes
        bool planes = false;                                  // fixed: the high planes. They may stream too, but only where the low ones alone are not enough
    };
    std::vector<Blob> blob;
    std::vector<TensorPlace> segment;                         // which bytes of the file go where

    bool fail(const std::string& what) { err = "'" + c.file + "': " + what; return false; }
    bool cuda(cudaError_t e, const char* what) { return e == cudaSuccess || fail(std::string(what) + ": " + cudaGetErrorString(e)); }

    int find(const std::string& name, uint64_t rows, uint64_t cols) {   // cols 0: a vector
        const auto it = by_name.find(name);
        if (it == by_name.end()) { fail("no tensor '" + name + "'"); return -1; }
        const BFuzedDenseEntry& e = table[static_cast<size_t>(it->second)];
        if (e.dtype != kDtypeBf16 || e.ndim != (cols ? 2u : 1u) || e.shape[0] != rows || (cols && e.shape[1] != cols)) { fail("tensor '" + name + "' has another shape"); return -1; }
        return it->second;
    }

    bool read_tables(RangeReader& f) {
        if (!f.read(0, &header, sizeof header, err)) return false;
        if (std::memcmp(header.magic, "FUSED16\0", 8) != 0 || header.version != kFormatVersionArch || header.arch != kArchMuseGlimmer30b) return fail("is not a BFuzed file of this model, or it was made for another version of this program");
        if (header.n_dense_tensors > 1u << 20) return fail("the file is damaged. Download it again");
        table.resize(header.n_dense_tensors);
        if (!f.read(header.dense_table_offset, table.data(), table.size() * sizeof(BFuzedDenseEntry), err)) return false;
        for (const BFuzedDenseEntry& e : table)
            if (e.ndim > std::size(e.shape) || e.file_offset > f.size() || e.byte_len > f.size() - e.file_offset) return fail("the file is damaged or not complete. Download it again");
        for (size_t i = 0; i < table.size(); ++i) by_name[std::string(table[i].name, strnlen(table[i].name, sizeof table[i].name))] = static_cast<int>(i);
        return !c.verify || (sums.load(c.sums.empty() ? f16sum_path(c.file) : c.sums, err) && sums.matches(header, {}, table, f.size(), err));
    }

    // The matrices of this part of the model, in the order a window reads them.
    bool list(RangeReader& f) {
        m.layer_.resize(kLayers);
        for (int l = m.first_; l < m.last_; ++l)
            for (const Role& r : kRoles)
                if (!add(kPrefix + ("layers." + std::to_string(l)) + "." + r.name + ".weight", r.rows, r.cols, step_of(l, r.step), &(m.layer_[static_cast<size_t>(l)].*r.at))) return false;
        return (m.first_ || add("lm_head.weight", kVocab, kWidth, kHeadStep, &m.head_)) && read_heads(f);
    }

    const Model::Tables* known = nullptr;                     // for a plan: what an earlier one has read of the same file
    bool read();

    // Which card gets which layers: from the sizes in the file, and the room and the speed of the cards.
    bool split(const std::vector<CardHas>& have, std::vector<dense::Stage>& stage) {
        if (!read()) return false;
        std::vector<dense::SplitLayer> layer(static_cast<size_t>(m.layers_));
        uint64_t head = 0, high = 0;                          // high: what high planes could stream
        for (const Blob& b : blob) {
            const uint64_t bytes = dense::part_span(b.fixed) + dense::part_span(b.moving);
            if (b.step == kHeadStep) { head = bytes; continue; }
            dense::SplitLayer& l = layer[static_cast<size_t>(b.step / 4)];
            l.weights += bytes;
            if (b.moving >= kMovable) l.movable += b.moving;
            if (b.planes && b.fixed >= kMovable) high += b.fixed;
        }
        const auto with_caches = [&](int64_t tokens) {
            std::vector<dense::SplitLayer> v = layer;
            for (int l = 0; l < m.layers_; ++l) v[static_cast<size_t>(l)].cache = KvCache::bytes(tokens + kSpareCells, l, l + 1, c.split.kv);
            return v;
        };
        std::vector<dense::SplitCard> card;
        for (size_t i = 0; i < c.split.card.size(); ++i) {
            const uint64_t own = c.split.window + kTables + (i ? 0 : head + c.beside);
            uint64_t room = room_on_card(have[i].free, c.later);
            if (c.card_limit) room = std::min(room, c.card_limit);
            card.push_back({c.split.card[i], room > own ? room - own : 0, i < c.split.speed.size() ? c.split.speed[i] : have[i].memory_gbps, i < c.split.bus.size() ? c.split.bus[i] : kBusGbps, i ? 0 : head + c.split.reads});
        }
        dense::Split s = dense::split_layers(with_caches(c.split.context), c.split.wished > c.split.context ? with_caches(c.split.wished) : std::vector<dense::SplitLayer>{}, card, c.split.if_needed);
        if (!s.error.empty() && high) {                       // as in decide()
            for (const Blob& b : blob)
                if (b.step != kHeadStep && b.planes && b.fixed >= kMovable) layer[static_cast<size_t>(b.step / 4)].movable += b.fixed;
            s = dense::split_layers(with_caches(c.split.context), card);
        }
        if (!s.error.empty()) return fail(s.error);
        stage = s.stage;
        return true;
    }

    bool add(const std::string& name, int rows, int cols, int step, dense::Matrix* out) {
        Blob b;
        if ((b.entry = find(name, static_cast<uint64_t>(rows), static_cast<uint64_t>(cols))) < 0) return false;
        b.out = out;
        b.rows = rows;
        b.cols = cols;
        b.step = step;
        blob.push_back(b);
        return true;
    }

    bool read_heads(RangeReader& f) {
        std::vector<RangeReader::Piece> p;
        for (Blob& b : blob) p.push_back({table[static_cast<size_t>(b.entry)].file_offset, b.head, sizeof b.head});
        if (!f.read_many(p.data(), p.size(), err)) return false;
        for (Blob& b : blob) {
            const BFuzedDenseEntry& e = table[static_cast<size_t>(b.entry)];
            if (e.codec_id == kCodecPlanes16x64) {
                const planes::PlanesHeader* h = planes::header_of(b.head, e.byte_len);   // reads the header alone
                if (!h || h->rows != static_cast<uint32_t>(b.rows) || h->cols != static_cast<uint32_t>(b.cols)) return fail(std::string("the file is damaged ('") + e.name + "'). Download it again");
                b.fixed_at = 0, b.fixed = b.moving_at = h->off_low, b.moving = e.byte_len - h->off_low;
                b.planes = true;
            } else if (e.codec_id == kCodecBFuzedQ) {
                dense::Exl3Header h;
                std::memcpy(&h, b.head, sizeof h);
                b.rows = (b.rows + 127) / 128 * 128;          // the head: padded
                const uint64_t trellis = static_cast<uint64_t>(b.rows) * static_cast<uint64_t>(b.cols) * h.bits / 8;
                if (h.magic != dense::kExl3Magic || h.mode != 3 || h.bits < 2 || h.bits > 8 || h.off_trellis != sizeof h || h.off_su != h.off_trellis + trellis || h.off_sv != h.off_su + 2ull * b.cols ||
                    h.off_sv + 2ull * b.rows > e.byte_len)
                    return fail(std::string("the file is damaged ('") + e.name + "'). Download it again");
                b.moving_at = h.off_trellis, b.moving = trellis;
                b.fixed_at = h.off_su, b.fixed = e.byte_len - h.off_su;   // the scales: the call BEFORE the product reads the input scale already
            } else {
                return fail(std::string("tensor '") + e.name + "' is stored in a form this model does not have");
            }
        }
        return true;
    }

    // The low planes of a lossless head in pieces: piece k begins at row k * kPieceRows.
    static constexpr uint32_t kPieceRows = (kVocab / planes::kRows + kHeadPieces - 1) / kHeadPieces * planes::kRows;
    static constexpr uint64_t kPieceBytes = static_cast<uint64_t>(kPieceRows / planes::kRows) * (kWidth / planes::kCols) * planes::kLowBytes;

    // Every matrix' addresses, and which bytes of the file go there. The head comes last; more places than two a matrix are those of its pieces.
    void bind() {
        const auto add = [&](const Blob& b, uint64_t from, uint64_t bytes, size_t part) {                          // `from`: inside the blob
            const Model::Home& h = m.home_[part];
            segment.push_back({b.entry, table[static_cast<size_t>(b.entry)].file_offset + from, bytes, h.ram ? nullptr : const_cast<uint8_t*>(m.address(part)), h.ram});
            if (c.verify) m.checked_.back().stretch.push_back({bytes, static_cast<int>(part)});
        };
        const bool pieces = m.part_.size() > 2 * blob.size();
        m.head_piece_.reserve(kHeadPieces);
        for (size_t i = 0; i < blob.size(); ++i) {
            const Blob& b = blob[i];
            const BFuzedDenseEntry& e = table[static_cast<size_t>(b.entry)];
            const uint8_t *const fixed = m.address(2 * i), *const moving = m.address(2 * i + 1);
            if (c.verify) m.checked_.push_back(stored(b.entry));
            if (e.codec_id == kCodecPlanes16x64) {
                *b.out = dense::matrix_of(e.codec_id, b.head, static_cast<uint32_t>(b.rows), static_cast<uint32_t>(b.cols), fixed, moving);
                add(b, b.fixed_at, b.fixed, 2 * i);
                if (b.step != kHeadStep || !pieces) {
                    add(b, b.moving_at, b.moving, 2 * i + 1);
                    m.home_[2 * i + 1].low_of.push_back(b.out);
                    continue;
                }
                for (uint32_t k = 0; k < kHeadPieces; ++k) {
                    const size_t part = 2 * i + 1 + k;
                    add(b, b.moving_at + k * kPieceBytes, m.part_[part].bytes, part);
                    m.head_piece_.push_back(dense::rows_of(*b.out, k * kPieceRows, std::min(kPieceRows, static_cast<uint32_t>(b.rows) - k * kPieceRows), m.address(part)));
                    m.home_[part].low_of.push_back(&m.head_piece_.back());
                }
                b.out->planes.low = nullptr;
            } else {
                dense::Exl3Header h;
                std::memcpy(&h, b.head, sizeof h);
                dense::Matrix& w = *b.out;
                w.codec = dense::Codec::Exl3;
                w.bits = h.bits;
                w.rows = static_cast<uint32_t>(b.rows);
                w.cols = static_cast<uint32_t>(b.cols);
                w.trellis = reinterpret_cast<const uint32_t*>(moving);
                w.su = reinterpret_cast<const uint16_t*>(fixed);
                w.sv = reinterpret_cast<const uint16_t*>(fixed + (h.off_sv - h.off_su));
                segment.push_back({b.entry, e.file_offset, sizeof h, nullptr, nullptr});
                if (c.verify) m.checked_.back().stretch.push_back({sizeof h, -1, nullptr, false, register_of(b.head, sizeof h)});
                add(b, b.moving_at, b.moving, 2 * i + 1);
                add(b, b.fixed_at, b.fixed, 2 * i);
            }
        }
        if (m.first_ == 0 && !pieces) {
            m.head_piece_.push_back(m.head_);
            if (blob.back().planes) m.home_.back().low_of.push_back(&m.head_piece_.back());
        }
    }

    Checked stored(int entry) const { return as_stored(c.file, table[static_cast<size_t>(entry)], sums.dense[static_cast<size_t>(entry)]); }

    // The word table as the card reads it, out of the file's copy, in runs of rows with a sum each: so damage is found where it is, and these rows alone are decoded anew.
    bool make_embedding(const uint8_t* packed, int entry) {
        static constexpr uint32_t kRun = 256, kRuns = (kVocab + kRun - 1) / kRun, kBlocks = kRun / planes::kRows;
        const size_t size = table[static_cast<size_t>(entry)].byte_len, first = m.checked_.size();
        uint16_t* const out = reinterpret_cast<uint16_t*>(m.embedding_.at());
        Checked whole;
        if (c.verify) whole = stored(entry), m.checked_.resize(first + kRuns);
        const auto note = [&](uint32_t k) {
            const uint32_t from = k * kRun, to = std::min<uint32_t>(from + kRun, kVocab);
            const uint16_t* const x = out + static_cast<size_t>(from) * kWidth;
            const size_t bytes = static_cast<size_t>(to - from) * kWidth * sizeof *x;
            Checked& w = m.checked_[first + k];
            w.name = whole.name + ", rows " + std::to_string(from) + " to " + std::to_string(to - 1);
            w.sum = crc32c(x, bytes);
            w.stretch.push_back({bytes, -1, reinterpret_cast<const uint8_t*>(x), true});
            w.make = [read = whole.make, size, from, to, bytes](uint8_t* out, std::string& err) {
                const std::unique_ptr<uint8_t[]> packed(new (std::nothrow) uint8_t[size]);
                const std::unique_ptr<uint16_t[]> rows(new (std::nothrow) uint16_t[static_cast<size_t>(kVocab) * kWidth]);                 // of all of them these alone are touched
                if (!packed || !rows) err = "there is no RAM for the file's copy";
                if (!packed || !rows || !read(packed.get(), err)) return false;
                planes::decode(packed.get(), size, kVocab, kWidth, rows.get(), [&](uint32_t, auto&& fn) { for (uint32_t b = from / planes::kRows; b < to / planes::kRows; ++b) fn(b); });
                std::memcpy(out, rows.get() + static_cast<size_t>(from) * kWidth, bytes);
                return true;
            };
        };
        return planes::decode(packed, size, kVocab, kWidth, out, [&](uint32_t n, auto&& fn) {
            on_threads(kRuns, [&](uint32_t k) {
                for (uint32_t b = k * kBlocks; b < std::min(n, (k + 1) * kBlocks); ++b) fn(b);
                if (c.verify) note(k);
            });
        });
    }

    // The norms, the rotary tables and a counter in the last 64 bytes: behind the matrices, in the same block.
    static constexpr int64_t kPositions = kMaxContext + kSpareCells;
    uint64_t tables_bytes() const { return (4ull * (m.last_ - m.first_) + (m.last_ == m.layers_)) * kWidth * sizeof(float) + rope_bytes(kPositions) + 64; }

    // Which parts lie on the card and which in RAM, when so much of the card is free.
    bool decide(const CardFree& free, std::vector<dense::Part>& part, dense::Placement& p) {
        const bool whole = m.first_ == 0 && m.last_ == m.layers_;
        for (const Blob& b : blob) {
            part.push_back({b.step, b.fixed, false});
            part.push_back({b.step, b.moving, b.moving >= kMovable && (whole || b.step != kHeadStep)});   // on several cards the head runs in a graph of its own, past the ring's
        }
        const uint64_t tables = tables_bytes();
        const auto limited = [&](uint64_t room) { return c.card_limit ? std::min(room, c.card_limit) : room; };
        const uint64_t room = limited(room_on_card(free, c.later));
        const uint64_t others = tables + (m.first_ ? 0 : c.beside) + (c.split.card.size() > 1 ? c.split.window + KvCache::bytes(c.split.context + kSpareCells, m.first_, m.last_, c.split.kv) : 0);
        const auto place = [&](const std::vector<dense::Part>& what, uint64_t beside, uint64_t room) { return dense::place(what, room > beside ? room - beside : 0); };
        p = place(part, others, room);
        if (p.ram_bytes || !p.error.empty()) {
            dense::Placement all = place(part, others, limited(room_on_card(free, c.later, kLess)));
            if (!all.ram_bytes && all.error.empty()) p = std::move(all), m.info_.less = kLess;
        }
        m.info_.level = header_level(header.level);
        if (whole && (p.ram_bytes || !p.error.empty()) && m.info_.level == kLevelLossless && blob.back().planes) {
            const auto use = [&](const std::vector<dense::Part>& what, uint64_t beside, uint64_t room) {
                dense::Placement q = place(what, beside, room);
                if (!q.error.empty()) return false;
                part = what, p = std::move(q);
                return true;
            };
            // Low planes stream, those that do not fit. The others have memory of their own, for they may have to go while the engine runs (Model::give_back)
            std::vector<dense::Part> one = part;
            for (size_t i = 1; i + 1 < one.size(); i += 2) one[i].own = one[i].movable;                             // but the head's: a drafter beside one clock reads it whole
            // the same for the two clocks: all low planes are free to go, those of k and v in the copies of q and gate, those of the head in pieces
            std::vector<dense::Part> two(one.begin(), one.end() - 1);
            for (size_t i = 1; i < two.size(); i += 2) two[i].movable = true;
            for (int k = 0; k < kHeadPieces; ++k) two.push_back({kHeadStep + k, std::min(kPieceBytes, blob.back().moving - k * kPieceBytes), true, true});
            // Each of them first beside all that comes later: else the first long conversation makes low planes leave in its middle (CardRoom), and the reply waits for new graphs. `beside_ram` has the driver's part in it.
            const ByCount more{c.later.own > c.later.card ? c.later.own - c.later.card : 0, 0};
            for (size_t i = 0; i < c.beside_ram.size() && !m.info_.two_clocks; ++i)
                if (use(two, tables + c.beside_ram[i], limited(room_on_card(free, more))) || use(two, tables + c.beside_ram[i], limited(room_on_card(free)))) m.info_.two_clocks = static_cast<int>(i) + 1;
            // For the longest conversations, or beside a program that holds much of the card, no margin is left. Caches grow as they are used, so most of them never fill the card; and one clock makes every reply three to
            // four times slower. So as much as the runtime would give decides whether the two clocks fit, and then every low plane lies in RAM.
            if (!m.info_.two_clocks && !c.beside_ram.empty() && use(two, tables + c.beside_ram.back(), limited(free.own > kOwnKeeps ? free.own - kOwnKeeps : 0))) {
                std::vector<char> ram;
                for (const dense::Part& x : part) ram.push_back(x.movable);
                p = dense::lay_out(part, ram, 0);
                m.info_.two_clocks = static_cast<int>(c.beside_ram.size());
            }
            if (!m.info_.two_clocks) use(one, others, room);
        }
        if (!p.error.empty()) {                               // a conversation as long as this leaves no room for all the high planes: spread evenly over the window, like the low ones
            bool more = false;
            for (size_t i = 0; i < blob.size(); ++i)
                if (blob[i].planes && blob[i].fixed >= kMovable && (whole || blob[i].step != kHeadStep)) more = part[2 * i].movable = true;
            if (more) p = place(part, others, room), m.info_.high_in_ram = true;
        }
        if (!p.error.empty()) return fail(p.error);
        m.info_.slot_bytes = p.slot_bytes * dense::kSlots;
        return true;
    }

    bool run() {
        const double t0 = seconds();
        if (!read()) return false;
        CardFree free;
        if (!card_free(free)) return fail("the card does not say how much memory it has");
        std::vector<dense::Part> part;
        dense::Placement p;
        if (!decide(free, part, p) || (c.room_in_ram && !c.room_in_ram(p.ram_bytes, err))) return false;
        const uint64_t tables = tables_bytes();
        if (!cuda(cudaMalloc(&m.card_, p.card_bytes + tables), "VRAM for the weights")) return false;
        if (p.ram_bytes && !m.ram_.take(p.ram_bytes)) return fail("there is no RAM for the weights that do not fit in VRAM");
        if (p.ram_bytes && !cuda(cudaMalloc(&m.slots_, m.info_.slot_bytes), "the streaming slots")) return false;
        const uint64_t block = p.card_bytes;
        m.home_.resize(part.size());
        for (size_t i = 0; i < part.size(); ++i) {
            Model::Home& h = m.home_[i];
            if (p.part[i].unit >= 0) h.ram = m.ram_.at() + p.unit[static_cast<size_t>(p.part[i].unit)].at + p.part[i].at;
            else if (!part[i].own) h.block = m.card_ + p.part[i].at;
            else if (!h.own.open(static_cast<int64_t>(part[i].bytes), err) || !h.own.back(static_cast<int64_t>(part[i].bytes), err)) return fail(err);
        }
        m.part_ = std::move(part);
        m.place_ = std::move(p);
        if (!m.lay_out(err)) return false;
        bind();

        // the small tensors and the embedding go through host memory
        struct Vector { const float** out; int entry; bool plus_one; };
        std::vector<Vector> vec;
        for (int l = m.first_; l < m.last_; ++l)
            for (const Norm& n : kNorms) vec.push_back({&(m.layer_[static_cast<size_t>(l)].*n.at), find(kPrefix + ("layers." + std::to_string(l)) + "." + n.name + ".weight", kWidth, 0), true});
        if (m.last_ == m.layers_) vec.push_back({&m.norm_, find(kPrefix + std::string("norm.weight"), kWidth, 0), false});
        std::vector<uint16_t> small(vec.size() * kWidth);
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i].entry < 0) return false;
            const BFuzedDenseEntry& e = table[static_cast<size_t>(vec[i].entry)];
            if (e.codec_id != kCodecRawBf16 || e.byte_len != kWidth * 2u) return fail(std::string("tensor '") + e.name + "' is not stored as it is");
            segment.push_back({vec[i].entry, e.file_offset, e.byte_len, nullptr, reinterpret_cast<uint8_t*>(&small[i * kWidth])});
        }
        LockedRam packed;                                     // the embedding, on the main card's part; never locked, for no card reads it
        int emb = -1;
        if (m.first_ == 0) {
            emb = find(kPrefix + std::string("embed_tokens.weight"), kVocab, kWidth);
            if (emb < 0) return false;
            const BFuzedDenseEntry& e = table[static_cast<size_t>(emb)];
            if (e.codec_id != kCodecPlanes16x64) return fail("the embedding is stored in a form this model does not have");
            if (!packed.take(e.byte_len) || !m.embedding_.take(static_cast<size_t>(kVocab) * kWidth * sizeof(uint16_t))) return fail("there is no RAM for the word table");
            segment.push_back({emb, e.file_offset, e.byte_len, nullptr, packed.at()});
        }

        const double t1 = seconds();
        bool made = emb < 0;
        std::string why;
        const auto make = [&] {
            try {
                made = make_embedding(packed.at(), emb) && m.embedding_.lock(why);
            } catch (const std::exception& e) {
                why = e.what();
            }
            packed.give_back();
        };
        std::promise<bool> there;                             // the word table: it comes first and is decoded while the others come. False: it does not come any more
        bool heard = false;
        std::thread maker([&, right = there.get_future()]() mutable {
            const dense::OnCard on(m.device_);
            if (right.get()) make();
        });
        const bool ok = TensorWalk{c.file, c.verify ? sums.dense.data() : nullptr, tensor_names(table), c.keep, kWalkThreads, c.stop}.run(segment, err, emb, [&](int entry) { if (entry == emb) heard = true, there.set_value(true); });
        if (!heard) there.set_value(false);
        maker.join();
        if (!ok) return false;
        for (const TensorPlace& s : segment) m.info_.read_bytes += s.bytes;
        m.info_.read_seconds = seconds() - t1;
        if (!made) return fail(why.empty() ? "the embedding does not decode" : "pinned RAM for the embedding: " + why);
        if (m.ram_.at() && !m.ram_.lock(why)) return fail("pinned RAM for the weights: " + why);

        std::vector<float> f(tables / sizeof(float));
        for (size_t i = 0; i < small.size(); ++i) f[i] = of_bf16(small[i]) + (vec[i / kWidth].plus_one ? 1.0f : 0.0f);
        const size_t lo = small.size(), hi = lo + 256 * kHeadDim;   // (cos, sin) of 64 pairs for 256 positions, then the other table
        rope_tables(kPositions, &f[lo], &f[hi]);
        float* const norms = reinterpret_cast<float*>(m.card_ + block);
        if (!cuda(cudaMemcpy(norms, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice), "a copy to the card") || !cuda(cudaStreamSynchronize(nullptr), "a copy to the card")) return false;
        for (size_t i = 0; i < vec.size(); ++i) *vec[i].out = norms + i * kWidth;
        m.rope_ = {norms + lo, norms + hi};
        m.dropped_ = reinterpret_cast<uint32_t*>(norms + f.size() - 16);          // zero, as f was
        if (c.verify) {
            for (size_t i = 0; i < vec.size(); ++i) m.checked_.push_back(as_floats(stored(vec[i].entry), kWidth, vec[i].plus_one ? 1.0f : 0.0f, &f[i * kWidth], norms + i * kWidth));
            m.checked_.push_back(as_rope(kPositions, &f[lo], norms + lo));
        }
        m.info_.seconds = seconds() - t0;
        return true;
    }
};

struct Model::Tables {
    BFuzedHeader header{};
    std::vector<ModelLoader::Blob> blob;                      // of the whole model, the head's last
};

bool ModelLoader::read() {
    if (known) {
        header = known->header;
        m.layer_.resize(kLayers);
        for (const Blob& b : known->blob)
            if (b.step == kHeadStep ? !m.first_ : b.step >= 4 * m.first_ && b.step < 4 * m.last_) blob.push_back(b);
        return true;
    }
    RangeReader f;
    return f.open(c.file, err) && read_tables(f) && list(f);
}

bool Model::plan(const ModelConfig& c, const std::vector<CardHas>& card, std::vector<Planned>& out, std::string& err, std::shared_ptr<const Tables>* kept) {
    const int layers = c.layers > 0 ? std::min(c.layers, kLayers) : kLayers;
    std::vector<dense::Stage> part(1);
    part[0].last = layers;
    std::shared_ptr<const Tables> known = kept ? *kept : nullptr;
    if (!known) {
        Model all;
        all.layers_ = all.last_ = layers;
        ModelLoader l{c, all, err};
        if (!l.read()) return false;
        known = std::make_shared<const Tables>(Tables{l.header, std::move(l.blob)});
        if (kept) *kept = known;
    }
    if (c.split.card.size() > 1) {
        Model sizes;
        sizes.layers_ = sizes.last_ = layers;
        ModelLoader l{c, sizes, err};
        l.known = known.get();
        if (!l.split(card, part)) return false;
    }
    out.clear();
    for (const dense::Stage& s : part) {
        size_t i = 0;
        while (i + 1 < c.split.card.size() && c.split.card[i] != s.device) ++i;
        Model m;
        m.layers_ = layers, m.first_ = s.first, m.last_ = s.last;
        ModelLoader l{c, m, err};
        l.known = known.get();
        std::vector<dense::Part> parts;
        dense::Placement p;
        if (!l.read() || !l.decide(card[i].free, parts, p)) return false;
        m.info_.card_bytes = p.card_bytes + p.own_bytes, m.info_.ram_bytes = p.ram_bytes, m.info_.units = static_cast<int>(p.unit.size());
        out.push_back({s, m.info_, l.tables_bytes()});
    }
    return true;
}

std::shared_ptr<Model> Model::load(const ModelConfig& c, std::string& err) {
    int here = 0;
    cudaGetDevice(&here);
    const int layers = c.layers > 0 ? std::min(c.layers, kLayers) : kLayers;
    std::vector<dense::Stage> part(1);
    part[0].device = here;
    part[0].last = layers;
    if (c.split.card.size() > 1 && c.split.cut.empty()) {
        std::vector<CardHas> have;
        for (const int device : c.split.card) {
            const dense::OnCard on(device);
            CardHas h;
            int clock = 0, bus = 0;                           // kHz and bits: the memory's data rate is twice its clock
            if (!card_free(h.free)) { err = "a card does not say how much memory it has"; return nullptr; }
            cudaDeviceGetAttribute(&clock, cudaDevAttrMemoryClockRate, device);
            cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, device);
            h.memory_gbps = 2.0 * clock * bus / 8e6;
            have.push_back(h);
        }
        Model sizes;
        sizes.layers_ = sizes.last_ = layers;
        if (!ModelLoader{c, sizes, err}.split(have, part)) return nullptr;
    } else if (c.split.card.size() > 1) {
        part.clear();
        for (size_t i = 0; i < c.split.card.size(); ++i) {
            dense::Stage s;
            s.device = c.split.card[i], s.first = i ? c.split.cut[i - 1] : 0, s.last = i < c.split.cut.size() ? c.split.cut[i] : layers;
            part.push_back(s);
        }
    }
    std::shared_ptr<Model> all;
    for (size_t i = part.size(); i-- > 0;) {                  // the last part first: each one holds the next
        const dense::OnCard on(part[i].device);
        std::shared_ptr<Model> m(new Model);
        m->device_ = part[i].device;
        m->layers_ = layers;
        m->first_ = part[i].first;
        m->last_ = part[i].last;
        if (!ModelLoader{c, *m, err}.run()) return nullptr;
        m->next_ = std::move(all);
        all = std::move(m);
    }
    return all;
}

std::vector<dense::Stage> Model::stages() const {
    std::vector<dense::Stage> v;
    for (const Model* m = this; m; m = m->next_.get()) {
        dense::Stage s;
        s.device = m->device_, s.first = m->first_, s.last = m->last_;
        v.push_back(s);
    }
    return v;
}

void Model::set_bytes(bool on) {
    for (Model* p = this; p; p = p->next_.get()) {
        for (Layer& l : p->layer_)
            for (dense::Matrix* m : {&l.q, &l.k, &l.v, &l.gate, &l.o, &l.mlp_gate, &l.mlp_up, &l.mlp_down}) m->bytes = on;
        p->head_.bytes = on;
        for (dense::Matrix& m : p->head_piece_) m.bytes = on;
    }
}

uint32_t Model::dropped_values() const {
    uint32_t n = 0;
    for (const Model* m = this; m; m = m->next_.get()) {
        const dense::OnCard on(m->device_);
        uint32_t here = 0;
        cudaMemcpy(&here, m->dropped_, sizeof here, cudaMemcpyDeviceToHost);
        n += here;
    }
    return n;
}

Spot Model::where(int part) const {
    const Home& h = home_[static_cast<size_t>(part)];
    return {h.ram ? h.ram : h.own.at() ? h.own.at() : h.block, h.ram != nullptr};
}

const uint8_t* Model::address(size_t part) const {
    const Home& h = home_[part];
    return h.ram ? ring_.address(place_.part[part]) : h.own.at() ? h.own.at() : h.block;
}

bool Model::lay_out(std::string& err) {
    std::vector<char> in_ram;
    std::vector<const uint8_t*> ram;
    for (const Home& h : home_) in_ram.push_back(h.ram != nullptr), ram.push_back(h.ram);
    place_ = dense::lay_out(part_, in_ram, place_.slot_bytes);
    if (!ring_.init(place_, part_, ram, kSteps, slots_, err)) return false;
    for (size_t i = 0; i < home_.size(); ++i)
        for (dense::Matrix* m : home_[i].low_of) m->planes.low = address(i);
    info_.card_bytes = place_.card_bytes + place_.own_bytes;
    info_.ram_bytes = place_.ram_bytes;
    info_.units = static_cast<int>(place_.unit.size());
    return true;
}

uint64_t Model::can_give() const {
    std::vector<char> in_ram;
    for (const Home& h : home_) in_ram.push_back(h.ram != nullptr);
    const std::vector<char> can = dense::can_leave(part_, in_ram, place_.slot_bytes);
    uint64_t n = 0;
    for (size_t i = 0; i < can.size(); ++i) n += can[i] ? dense::own_span(part_[i].bytes) : 0;
    return n;
}

uint64_t Model::given() const {
    uint64_t n = 0;
    for (size_t i = 0; i < home_.size(); ++i) n += home_[i].given ? dense::own_span(part_[i].bytes) : 0;
    return n;
}

bool Model::give_back(uint64_t bytes, uint64_t ram_floor, std::string& err) {
    const dense::OnCard on(device_);
    const auto lock = still();
    std::vector<char> in_ram;
    for (const Home& h : home_) in_ram.push_back(h.ram != nullptr);
    const std::vector<char> go = dense::spread(part_, dense::can_leave(part_, in_ram, place_.slot_bytes), bytes, true);
    bool ok = true;
    for (size_t i = 0; ok && i < go.size(); ++i) {
        if (!go[i]) continue;
        Home& h = home_[i];
        const uint64_t span = dense::part_span(part_[i].bytes), free = host_available_now();
        uint8_t* ram = nullptr;
        if (free && free < span + ram_floor) ok = false, err = "RAM is nearly full, too";
        else if (cudaHostAlloc(&ram, span, cudaHostAllocDefault) != cudaSuccess) ok = false, err = "no pinned RAM", cudaGetLastError();
        else if (const cudaError_t e = cudaMemcpy(ram, h.own.at(), part_[i].bytes, cudaMemcpyDeviceToHost); e != cudaSuccess) ok = false, err = std::string("the card: ") + cudaGetErrorString(e), cudaFreeHost(ram);
        if (!ok) break;
        h.own.give_back();
        h.ram = ram;
        h.given = true;
    }
    std::string why;
    if (lay_out(why)) return ok;
    err = why;
    return false;
}

bool Model::take_again(uint64_t bytes, std::string& err) {
    const dense::OnCard on(device_);
    const auto lock = still();
    std::vector<char> given;
    for (const Home& h : home_) given.push_back(h.given);
    const std::vector<char> come = dense::spread(part_, given, bytes, false);
    bool ok = true;
    for (size_t i = 0; ok && i < come.size(); ++i) {
        if (!come[i]) continue;
        Home& h = home_[i];
        ok = h.own.back(static_cast<int64_t>(part_[i].bytes), err);
        if (const cudaError_t e = ok ? cudaMemcpy(h.own.at(), h.ram, part_[i].bytes, cudaMemcpyHostToDevice) : cudaSuccess; e != cudaSuccess) ok = false, err = std::string("the card: ") + cudaGetErrorString(e);
        if (!ok) { h.own.give_back(); break; }
        cudaStreamSynchronize(nullptr);
        cudaFreeHost(std::exchange(h.ram, nullptr));
        h.given = false;
    }
    std::string why;
    if (lay_out(why)) return ok;
    err = why;
    return false;
}

Model::~Model() {
    if (!card_) return;                                       // of a plan alone: the runtime is not asked for anything
    const dense::OnCard on(device_);
    for (Home& h : home_) if (h.given) cudaFreeHost(h.ram);
    home_.clear();
    if (card_) cudaFree(card_);
    if (slots_) cudaFree(slots_);
    ram_.give_back();
    embedding_.give_back();
}

}  // namespace bfuzed::muse
