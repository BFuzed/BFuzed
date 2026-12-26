// The DFlash2 drafter on the card (models/muse/drafter.hpp): its file, its memory and the order of its launches. The products are the model's (dense/product.hpp), the steps between
// them kernels/draft_block.cu, the choice of the drafts kernels/draft_select.cu.
#include "models/muse/kernels/draft_kernels.hpp"
#include "models/muse/kv_cache.hpp"

#include "cache/direct_file.hpp"
#include "cache/range_reader.hpp"
#include "cache/tensor_walk.hpp"
#include "memory/locked_ram.hpp"
#include "platform/file_facts.hpp"
#include "weights/f16sum.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstring>
#include <filesystem>
#include <future>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace bfuzed::muse {
using dense::Matrix;
using dense::Target;
using dense::target_of;
using dense::Term;

class DrafterWeights {
public:
    struct Layer {
        Matrix conv_a, q, k, v, o, conv_m, gate, up, down;    // conv_*: what computes a convolution's weights from its input
        const float *attn_norm = nullptr, *mlp_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_m = nullptr;     // [before, after the sublayer][the row, the row before it][6656]
    };
    Matrix fc, selector;
    Layer layer[kDraftLayers];
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t *pred = nullptr, *succ = nullptr;          // the selector's codebooks [vocab][256] in `ram`, where the card sees them: a draft reads 465 rows of them
    RopeTables rope;

    uint8_t* card = nullptr;                                  // everything above but the codebooks
    size_t card_bytes = 0;
    LockedRam ram;
    std::vector<Checked> checked;
    std::future<bool> coming;                                 // its bytes, while they still come,
    bool there = true;                                        // and whether they did,
    std::string why;                                          // or why not
    std::atomic<bool>* stop = nullptr;

    DrafterWeights() = default;
    DrafterWeights(const DrafterWeights&) = delete;
    DrafterWeights& operator=(const DrafterWeights&) = delete;
    ~DrafterWeights() {
        if (coming.valid() && stop) *stop = true;
        if (coming.valid()) coming.wait();
        if (card) cudaFree(card);
    }
};

namespace {
constexpr size_t round_up(size_t n) { return (n + 255) / 256 * 256; }

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter, ") + what + ": " + cudaGetErrorString(e));
}

// ---- the file: matrices as EXL3 blobs, everything else BF16 as in the creators' checkpoint, their names
// begin(): every address, and the memory behind them. fill(): the bytes, by threads of its own, so that the model can be read at the same time.
struct Loader {
    const std::string file, sums_file;                        // of the checksums; empty: no check
    const bool keep;                                          // TensorWalk::keep
    DrafterWeights& w;
    BFuzedHeader header{};
    std::vector<BFuzedDenseEntry> table;
    std::unordered_map<std::string, size_t> by_name;
    F16Sums sums;
    std::vector<TensorPlace> place;
    std::vector<uint16_t> raw;                                // the vectors as they are stored, one behind the other,
    struct Made { size_t entry, from, at, n; };               // `n` values of `raw` from `from` on are those of `small` from `at` on
    std::vector<Made> made;
    size_t small_at = 0, small_values = 0, lo = 0, hi = 0;    // of what is FP32 on the card: the vectors, and at lo and hi the rotary tables

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error("the drafter's file '" + file + "': " + what); }

    void note(size_t i, const void* at, bool ram) {           // the tensor lies there as it does in the file
        if (sums_file.empty()) return;
        w.checked.push_back(as_stored(file, table[i], sums.dense[i]));
        w.checked.back().stretch.push_back({table[i].byte_len, -1, static_cast<const uint8_t*>(at), ram});
    }

    struct Mat { const char* name; Matrix* to; uint32_t rows, cols; };
    struct Vec { std::string name; const float** to; std::vector<uint64_t> shape; };

    size_t find(const std::string& name, const std::vector<uint64_t>& shape) const {
        const auto it = by_name.find(name);
        if (it == by_name.end()) fail("no tensor '" + name + "'");
        const BFuzedDenseEntry& e = table[it->second];
        if (e.dtype != kDtypeBf16 || e.ndim != shape.size() || !std::equal(shape.begin(), shape.end(), e.shape)) fail("tensor '" + name + "' has another shape");
        return it->second;
    }

    void begin() {
        std::string err;
        RangeReader f;
        const auto read = [&](uint64_t at, void* to, size_t n) { if (!f.read(at, to, n, err)) fail(err); };
        if (!f.open(file, err)) fail(err);
        read(0, &header, sizeof header);
        if (std::memcmp(header.magic, "FUSED16\0", 8) != 0 || header.version != kFormatVersionArch || header.arch != kArchMuseGlimmer30b) fail("is not the drafter of this model, or it was made for another version of this program");
        table.resize(header.n_dense_tensors);
        read(header.dense_table_offset, table.data(), table.size() * sizeof(BFuzedDenseEntry));
        for (size_t i = 0; i < table.size(); ++i) by_name[std::string(table[i].name, strnlen(table[i].name, sizeof table[i].name))] = i;
        if (!sums_file.empty() && (!sums.load(sums_file, err) || !sums.matches(header, {}, table, f.size(), err))) fail(err);

        std::vector<std::pair<std::string, Mat>> mats = {{"fc", {"", &w.fc, kWidth, kTapWidth}}, {"candidate_selector.hidden_projection", {"", &w.selector, kSelectorRank, kWidth}}};
        std::vector<Vec> vecs = {{"hidden_norm.weight", &w.hidden_norm, {kWidth}}, {"norm.weight", &w.norm, {kWidth}}};
        for (int l = 0; l < kDraftLayers; ++l) {
            DrafterWeights::Layer& L = w.layer[l];
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const Mat& m : {Mat{"attention_conv.kernel_projection", &L.conv_a, kConvDim, kWidth}, Mat{"self_attn.q_proj", &L.q, kQDim, kWidth}, Mat{"self_attn.k_proj", &L.k, kDraftKvDim, kWidth},
                                 Mat{"self_attn.v_proj", &L.v, kDraftKvDim, kWidth}, Mat{"self_attn.o_proj", &L.o, kWidth, kQDim}, Mat{"mlp_conv.kernel_projection", &L.conv_m, kConvDim, kWidth},
                                 Mat{"mlp.gate_proj", &L.gate, kFfn, kWidth}, Mat{"mlp.up_proj", &L.up, kFfn, kWidth}, Mat{"mlp.down_proj", &L.down, kWidth, kFfn}})
                mats.push_back({p + m.name, m});
            vecs.push_back({p + "input_layernorm.weight", &L.attn_norm, {kWidth}});
            vecs.push_back({p + "post_attention_layernorm.weight", &L.mlp_norm, {kWidth}});
            vecs.push_back({p + "self_attn.q_norm.weight", &L.q_norm, {kHeadDim}});
            vecs.push_back({p + "self_attn.k_norm.weight", &L.k_norm, {kHeadDim}});
            vecs.push_back({p + "attention_conv.base_kernel", &L.base_a, {2, 2, kWidth}});
            vecs.push_back({p + "mlp_conv.base_kernel", &L.base_m, {2, 2, kWidth}});
        }

        // the card's memory: the blobs, then the vectors and the rotary tables in FP32
        std::vector<std::pair<size_t, size_t>> blob;          // entry, offset
        size_t at = 0;
        for (const auto& [name, m] : mats) {
            blob.push_back({find(name + ".weight", {m.rows, m.cols}), at});
            at += round_up(table[blob.back().first].byte_len);
        }
        small_at = at;
        size_t values_in = 0;
        for (const Vec& v : vecs) {
            const size_t i = find(v.name, v.shape);
            size_t n = 1;
            for (const uint64_t d : v.shape) n *= d;
            if (table[i].codec_id != kCodecRawBf16 || table[i].byte_len != n * 2) fail("tensor '" + v.name + "' is not stored as it is");
            made.push_back({i, values_in, small_values, n});
            values_in += n;
            small_values = round_up((small_values + n) * sizeof(float)) / sizeof(float);
        }
        lo = small_values, hi = lo + 256 * kHeadDim;          // (cos, sin) of 64 pairs for 256 positions, then the other table
        small_values = lo + rope_bytes(kMaxContext + kBlock) / sizeof(float);
        w.card_bytes = small_at + small_values * sizeof(float);
        check(cudaMalloc(&w.card, w.card_bytes), "VRAM for its weights");
        // used once: only then does the driver count this memory, by which the model beside it is laid out
        check(cudaMemsetAsync(w.card, 0, w.card_bytes, nullptr), "VRAM for its weights");
        check(cudaStreamSynchronize(nullptr), "VRAM for its weights");
        const float* const there = reinterpret_cast<const float*>(w.card + small_at);
        raw.resize(values_in);
        for (size_t k = 0; k < vecs.size(); ++k) {
            *vecs[k].to = there + made[k].at;
            place.push_back({static_cast<int>(made[k].entry), table[made[k].entry].file_offset, table[made[k].entry].byte_len, nullptr, reinterpret_cast<uint8_t*>(&raw[made[k].from])});
        }
        w.rope = {there + lo, there + hi};

        std::vector<dense::Exl3Header> head(mats.size());
        std::vector<RangeReader::Piece> pieces;
        for (size_t m = 0; m < mats.size(); ++m) pieces.push_back({table[blob[m].first].file_offset, &head[m], sizeof head[m]});
        if (!f.read_many(pieces.data(), pieces.size(), err)) fail(err);
        for (size_t m = 0; m < mats.size(); ++m) {
            const auto [i, to] = blob[m];
            const Mat& x = mats[m].second;
            const dense::Exl3Header& h = head[m];
            const uint64_t trellis = static_cast<uint64_t>(x.rows) * x.cols * h.bits / 8;
            if (table[i].codec_id != kCodecBFuzedQ || h.magic != dense::kExl3Magic || h.mode != 3 || h.bits < 3 || h.bits > 8 || h.off_trellis != sizeof h || h.off_su != h.off_trellis + trellis ||
                h.off_sv != h.off_su + 2ull * x.cols || h.off_sv + 2ull * x.rows > table[i].byte_len)
                fail(std::string("a damaged header in '") + table[i].name + "'");
            *x.to = dense::matrix_of(kCodecBFuzedQ, &h, x.rows, x.cols, w.card + to);
            place.push_back({static_cast<int>(i), table[i].file_offset, table[i].byte_len, w.card + to, nullptr});
            note(i, w.card + to, false);
        }

        const size_t values = static_cast<size_t>(kVocab) * kSelectorRank * sizeof(uint16_t);
        if (!w.ram.take(2 * values)) fail("there is no RAM for its codebooks");
        for (const auto& [name, to] : {std::pair<const char*, uint8_t*>{"predecessor", w.ram.at()}, {"successor", w.ram.at() + values}}) {
            const size_t i = find(std::string("candidate_selector.") + name + "_codebook", {kVocab, kSelectorRank});
            if (table[i].codec_id != kCodecRawBf16 || table[i].byte_len != values) fail("a codebook is not stored as it is");
            place.push_back({static_cast<int>(i), table[i].file_offset, table[i].byte_len, nullptr, to});
            note(i, to, true);
        }
    }

    void fill() {
        std::string err;
        constexpr int kThreads = 4;                           // beside those of the model's walk
        if (!TensorWalk{file, sums_file.empty() ? nullptr : sums.dense.data(), tensor_names(table), keep, kThreads, w.stop}.run(place, err)) throw std::runtime_error(err.compare(0, 15, "the model file ") == 0 ? "the drafter's file " + err.substr(15) : err);
        if (!w.ram.lock(err)) fail("pinned RAM for its codebooks: " + err);
        w.pred = reinterpret_cast<const uint16_t*>(w.ram.on_card());
        w.succ = w.pred + static_cast<size_t>(kVocab) * kSelectorRank;

        std::vector<float> small(small_values);
        for (const Made& v : made)
            for (size_t k = 0; k < v.n; ++k) {
                const uint32_t bits = static_cast<uint32_t>(raw[v.from + k]) << 16;
                std::memcpy(&small[v.at + k], &bits, 4);
            }
        rope_tables(kMaxContext + kBlock, &small[lo], &small[hi]);
        const float* const there = reinterpret_cast<const float*>(w.card + small_at);
        check(cudaMemcpy(w.card + small_at, small.data(), small.size() * sizeof(float), cudaMemcpyHostToDevice), "a copy to the card");
        check(cudaStreamSynchronize(nullptr), "a copy to the card");
        if (sums_file.empty()) return;
        for (const Made& v : made) w.checked.push_back(as_floats(as_stored(file, table[v.entry], sums.dense[v.entry]), v.n, -0.0f, &small[v.at], there + v.at));             // -0: what changes no number
        w.checked.push_back(as_rope(kMaxContext + kBlock, &small[lo], there + lo));
    }
};

// ---- the working memory of the calls, for passes of up to `blocks` conversations and `rows` rows, and the order of their launches
constexpr int kContextRows = dense::kMaxRows;                 // rows of the context that go through the products together
constexpr size_t rows_bytes(int rows, int width) { return static_cast<size_t>(rows) * static_cast<size_t>(width) * sizeof(float); }

class Passes {
public:
    Passes(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, int blocks, int rows) : w_(std::move(w)), b_(b), blocks_(blocks), rows_(rows) {
        lay();
        check(cudaMalloc(&card_, bytes_), "its VRAM");
        lay();
        check(cudaMemcpy(mask_row_, b_.embedding + static_cast<size_t>(kMaskToken) * kWidth, kWidth * sizeof(uint16_t), cudaMemcpyDefault), "the mask token's row");
    }
    ~Passes() {
        for (auto& g : graph_)
            if (g.second) cudaGraphExecDestroy(g.second);
        if (card_) cudaFree(card_);
    }
    Passes(const Passes&) = delete;
    Passes& operator=(const Passes&) = delete;
    static size_t bytes(int blocks, int rows) { return Passes(blocks, rows).bytes_; }
    const std::shared_ptr<DrafterWeights>& weights() const { return w_; }

    void append(const float* taps, const int32_t* pos, const DraftSeats& who, int rows, bool again, cudaStream_t s) {
        run({taps, pos, who.of, rows, 0, 0, false}, again, s, [&] { append_rows(taps, pos, who, rows, s); });
    }
    void draft(const DraftSeats& who, int blocks, bool tree, cudaStream_t s) {
        run({nullptr, nullptr, who.of, 0, blocks, who.block, tree}, true, s, [&] { draft_blocks(who, blocks, tree, s); });
    }

private:
    Passes(int blocks, int rows) : blocks_(blocks), rows_(rows) { lay(); }

    // The first call of a kind launches one kernel after the other, the second one captures the same launches as a graph, and from then on a call is one launch of it. Inside a capture
    // of the caller's: the kernels, so they become part of the caller's graph.
    struct Kind {
        const void *taps, *pos, *of;
        int rows, blocks, block;
        bool tree;
        auto operator<=>(const Kind&) const = default;
    };
    template <class F>
    void run(const Kind& k, bool again, cudaStream_t s, F&& kernels) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(s, &capturing), "the stream");
        if (!again || capturing != cudaStreamCaptureStatusNone) return kernels();
        const auto [it, first] = graph_.try_emplace(k, nullptr);
        if (first) return kernels();
        if (!it->second) {
            cudaGraph_t g = nullptr;
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "a capture");
            try {
                kernels();
            } catch (...) {
                cudaStreamEndCapture(s, &g);
                if (g) cudaGraphDestroy(g);
                throw;
            }
            check(cudaStreamEndCapture(s, &g), "a capture");
            const cudaError_t e = cudaGraphInstantiate(&it->second, g, 0);
            cudaGraphDestroy(g);
            check(e, "a graph");
        }
        check(cudaGraphLaunch(it->second, s), "a graph");
    }

    void product(const Matrix& m, const void* x, float* y, int64_t stride, int rows, cudaStream_t s) {
        const Term t{&m, x, y, stride, b_.high_only, b_.high_only};
        dense::products(&t, 1, rows, b_.scratch, s);
    }

    void append_rows(const float* taps, const int32_t* pos, const DraftSeats& who, int rows, cudaStream_t s) {
        const DrafterWeights& w = *w_;
        const Target fc = target_of(w.fc, taps_op_);
        dense::pack(taps, kTapWidth, rows, kTapWidth, &fc, 1, s);
        product(w.fc, taps_op_, c_, kWidth, rows, s);
        Target t[kContextTargets];
        Term kv[kContextTargets];
        DraftStore store;
        for (int l = 0; l < kDraftLayers; ++l) {
            const DrafterWeights::Layer& L = w.layer[l];
            for (int i = 0; i < 2; ++i) {
                const Matrix& m = i ? L.v : L.k;
                const int n = 2 * l + i;
                t[n] = target_of(m, context_op_[n]);
                kv[n] = {&m, context_op_[n], context_kv_[n], kDraftKvDim};
            }
            store.k[l] = context_kv_[2 * l], store.v[l] = context_kv_[2 * l + 1];
            store.k_norm[l] = L.k_norm;
        }
        draft_context_norm(c_, w.hidden_norm, t, rows, s);
        for (int i = 0; i < kContextTargets; i += dense::kMaxTerms) dense::products(kv + i, std::min(dense::kMaxTerms, kContextTargets - i), rows, b_.scratch, s);
        store.pos = pos;
        store.who = who;
        store.rope = w.rope;
        draft_context_store(store, rows, s);
    }

    void draft_blocks(const DraftSeats& who, int blocks, bool tree, cudaStream_t s) {
        const DrafterWeights& w = *w_;
        const int block = who.block, rows = blocks * block, drafts = blocks * (block - 1);
        draft_begin({b_.embedding, mask_row_, who, w.layer[0].attn_norm, x_, xn_, target_of(w.layer[0].conv_a, op_[0])}, blocks, s);
        for (int l = 0; l < kDraftLayers; ++l) {
            const DrafterWeights::Layer& L = w.layer[l];
            product(L.conv_a, op_[0], dyn_, kConvDim, rows, s);
            draft_conv({xn_, dyn_, L.base_a, {target_of(L.q, op_[0]), target_of(L.k, op_[1]), target_of(L.v, op_[2])}, 3, block}, blocks, s);
            const Term qkv[3] = {{&L.q, op_[0], q_, kQDim}, {&L.k, op_[1], k_, kDraftKvDim}, {&L.v, op_[2], v_, kDraftKvDim}};
            dense::products(qkv, 3, rows, b_.scratch, s);
            draft_prep({q_, k_, v_, L.q_norm, L.k_norm, who, l, w.rope, q_heads_}, blocks, s);
            draft_attend({q_heads_, who, l, attend_, target_of(L.o, op_[0])}, blocks, s);
            product(L.o, op_[0], y_, kWidth, rows, s);
            draft_finish({y_, dyn_, L.base_a + 2 * kWidth, L.mlp_norm, x_, xn_, {target_of(L.conv_m, op_[0])}, 1, 0, block}, blocks, s);

            product(L.conv_m, op_[0], dyn_, kConvDim, rows, s);
            draft_conv({xn_, dyn_, L.base_m, {target_of(L.gate, op_[0]), target_of(L.up, op_[1])}, 2, block}, blocks, s);
            dense::swiglu({&L.gate, op_[0]}, {&L.up, op_[1]}, target_of(L.down, wide_op_), nullptr, 0, rows, b_.scratch, s);
            product(L.down, wide_op_, y_, kWidth, rows, s);
            if (l + 1 < kDraftLayers) draft_finish({y_, dyn_, L.base_m + 2 * kWidth, w.layer[l + 1].attn_norm, x_, xn_, {target_of(w.layer[l + 1].conv_a, op_[0])}, 1, 0, block}, blocks, s);
            else draft_finish({y_, dyn_, L.base_m + 2 * kWidth, w.norm, x_, nullptr, {target_of(*b_.head, op_[0]), target_of(w.selector, op_[1])}, 2, 1, block}, blocks, s);   // all but the anchors
        }
        product(*b_.head, op_[0], logits_, kHeadRows, drafts, s);
        product(w.selector, op_[1], h_, kSelectorRank, drafts, s);
        draft_select({logits_, h_, w.pred, w.succ, who, select_, tree}, blocks, s);
    }

    // Every buffer's place in one block of the card's memory; called without the block it only counts.
    void lay() {
        size_t at = 0;
        const int rows = rows_, drafts = rows_ / kBlock * kDrafts;                    // a shorter block has a smaller share of them
        const auto take = [&](auto*& p, size_t n) {
            p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(card_ ? card_ + at : nullptr);
            at += round_up(n);
        };
        take(mask_row_, kWidth * sizeof(uint16_t));
        for (float** p : {&x_, &xn_, &y_}) take(*p, rows_bytes(rows, kWidth));
        take(dyn_, rows_bytes(rows, kConvDim));
        take(q_, rows_bytes(rows, kQDim));
        take(k_, rows_bytes(rows, kDraftKvDim));
        take(v_, rows_bytes(rows, kDraftKvDim));
        take(q_heads_, draft_q_bytes(blocks_));
        for (uint8_t*& p : op_) take(p, dense::operand_bytes(kWidth, rows));
        take(wide_op_, dense::operand_bytes(kFfn, rows));
        take(attend_, draft_attend_bytes(rows));
        take(logits_, rows_bytes(drafts, kHeadRows));
        take(h_, rows_bytes(drafts, kSelectorRank));
        take(select_, draft_select_bytes(blocks_));
        take(taps_op_, dense::operand_bytes(kTapWidth, kContextRows));
        take(c_, rows_bytes(kContextRows, kWidth));
        for (uint8_t*& p : context_op_) take(p, dense::operand_bytes(kWidth, kContextRows));
        for (float*& p : context_kv_) take(p, rows_bytes(kContextRows, kDraftKvDim));
        bytes_ = at;
    }

    std::shared_ptr<DrafterWeights> w_;
    DrafterBind b_;
    const int blocks_, rows_;
    uint8_t* card_ = nullptr;
    size_t bytes_ = 0;
    std::map<Kind, cudaGraphExec_t> graph_;                   // null: a kind has run once

    uint16_t* mask_row_ = nullptr;
    float *x_ = nullptr, *xn_ = nullptr, *y_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;   // the blocks' rows
    uint32_t* q_heads_ = nullptr;
    uint8_t *op_[3] = {}, *wide_op_ = nullptr;                // operands of the blocks
    uint8_t *attend_ = nullptr, *select_ = nullptr;
    float *logits_ = nullptr, *h_ = nullptr;
    uint8_t *taps_op_ = nullptr, *context_op_[kContextTargets] = {};
    float *c_ = nullptr, *context_kv_[kContextTargets] = {};  // rows of the context: k and v of layer l at 2 l and 2 l + 1
};

// ---- one conversation
class OnCard final : public Drafter {
public:
    OnCard(std::shared_ptr<DrafterWeights> w, const DrafterBind& b) : pass_(std::move(w), b, 1, kBlock) {
        check(cudaMalloc(&own_, sizeof(Own) + kRingCells * kDraftCell), "its VRAM");
        check(cudaMemset(own_, 0, sizeof(Own) + kRingCells * kDraftCell), "its VRAM");
        check(cudaStreamSynchronize(nullptr), "its VRAM");       // no other stream waits for the default one
        check(cudaHostAlloc(&host_, sizeof(DraftOut), cudaHostAllocMapped), "its record");
        *host_ = DraftOut{};
    }
    ~OnCard() override {
        if (own_) cudaFree(own_);
        if (host_) cudaFreeHost(host_);
    }
    static size_t bytes() { return Passes::bytes(1, kBlock) + sizeof(Own) + kRingCells * kDraftCell; }

    void append(const float* taps, const int32_t* pos, int rows, cudaStream_t s) override {
        sit(anchor_, pos_, s);
        const int skip = std::max(0, rows - kRingCells);      // older rows would only be written over by later ones of the same call
        for (int r = skip; r < rows; r += kContextRows) pass_.append(taps + static_cast<size_t>(r) * kTapWidth, pos + r, who(), std::min(kContextRows, rows - r), rows <= kBlock, s);
    }
    void draft(const int32_t* anchor, const int32_t* pos, cudaStream_t s) override {
        sit(anchor, pos, s);
        pass_.draft(who(), 1, tree_rows_ > 0, s);
    }
    void set_tree(int rows) override { tree_rows_ = std::clamp(rows, 0, kTreeRows), seated_ = false; }
    const DraftTree* tree() const override { return &own_->tree; }
    void reset(cudaStream_t s) override { check(cudaMemsetAsync(&own_->context, 0, sizeof(DraftContext), s), "reset"); }
    void set_draw(const DraftDraw* d) override { draw_ = d, seated_ = false; }
    const DraftOut* out() const override { return &own_->out; }
    const DraftOut* host_out() const override { return host_; }
    std::shared_ptr<const DrafterWeights> weights() const override { return pass_.weights(); }

private:
    struct Own {                                              // on the card, the ring behind it
        DraftSeat seat;
        int32_t of[kContextRows];                             // zeros: every row is the one conversation's
        DraftContext context;
        DraftOut out;
        DraftTree tree;
        alignas(256) uint8_t ring[256];
    };
    DraftSeats who() const { return {&own_->seat, own_->of}; }
    void sit(const int32_t* anchor, const int32_t* pos, cudaStream_t s) {
        if (seated_ && anchor == anchor_ && pos == pos_) return;
        const DraftSeat seat{anchor_ = anchor, pos_ = pos, own_->ring, &own_->context, &own_->out, host_, draw_, tree_rows_ ? &own_->tree : nullptr, tree_rows_};
        check(cudaMemcpyAsync(&own_->seat, &seat, sizeof seat, cudaMemcpyHostToDevice, s), "its record");             // from the stack: taken before the call returns
        seated_ = true;
    }
    Passes pass_;
    Own* own_ = nullptr;
    DraftOut* host_ = nullptr;
    const int32_t *anchor_ = nullptr, *pos_ = nullptr;
    const DraftDraw* draw_ = nullptr;
    int tree_rows_ = 0;
    bool seated_ = false;
};

// ---- several conversations
class OnCards final : public Drafters {
public:
    OnCards(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, const std::vector<DraftPlace>& place)
        : pass_(std::move(w), b, std::min(kPassBlocks, static_cast<int>(place.size())), std::min(kPassRows, static_cast<int>(place.size()) * kBlock)), ring_(place.size()) {
        const size_t n = place.size();
        check(cudaMalloc(&seat_, n * (sizeof(DraftSeat) + sizeof(DraftContext)) + kPassBlocks * sizeof(int32_t)), "the conversations' records");
        context_ = reinterpret_cast<DraftContext*>(seat_ + n);
        who_ = reinterpret_cast<int32_t*>(context_ + n);
        check(cudaMemset(context_, 0, n * sizeof(DraftContext)), "the conversations' records");
        check(cudaHostAlloc(&host_, n * sizeof(DraftOut), cudaHostAllocMapped), "the conversations' records");
        std::vector<DraftSeat> seat(n);
        std::string err;
        for (size_t i = 0; i < n; ++i) {
            host_[i] = DraftOut{};
            if (!ring_[i].open(kRingCells * kDraftCell, err)) throw std::runtime_error(err);
            seat[i] = {place[i].anchor, place[i].pos, ring_[i].at(), context_ + i, place[i].out, host_ + i, place[i].draw, place[i].tree, place[i].tree ? kTreeRows : 0};
            tree_ = tree_ || place[i].tree;
        }
        check(cudaMemcpy(seat_, seat.data(), n * sizeof(DraftSeat), cudaMemcpyHostToDevice), "the conversations' records");
        check(cudaStreamSynchronize(nullptr), "the conversations' records");   // no other stream waits for the default one
    }
    ~OnCards() override {
        if (seat_) cudaFree(seat_);
        if (host_) cudaFreeHost(host_);
    }
    void append(const float* taps, const int32_t* pos, const int32_t* of, int rows, bool again, cudaStream_t s) override {
        for (int r = 0; r < rows; r += kContextRows) pass_.append(taps + static_cast<size_t>(r) * kTapWidth, pos + r, {seat_, of + r}, std::min(kContextRows, rows - r), again, s);
    }
    void draft(const int* who, int n, int block, cudaStream_t s) override {
        for (int i = 0; i < n; i += kPassRows / block) {
            const int blocks = std::min(kPassRows / block, n - i);
            int32_t list[kPassBlocks] = {};
            std::copy_n(who + i, blocks, list);
            draft_who(list, who_, s);
            pass_.draft({seat_, who_, block}, blocks, tree_, s);
        }
    }
    void reset(int who, cudaStream_t s) override { check(cudaMemsetAsync(context_ + who, 0, sizeof(DraftContext), s), "reset"); }
    const DraftOut* host(int who) const override { return host_ + who; }
    int64_t pieces(int64_t positions) const override { return CardRange::pieces(std::min<int64_t>(positions, kRingCells) * static_cast<int64_t>(kDraftCell)); }
    int64_t held(int who) const override { return ring_[static_cast<size_t>(who)].pieces(); }
    bool back(int who, int64_t positions, std::string& err) override { return ring_[static_cast<size_t>(who)].back(std::min<int64_t>(positions, kRingCells) * static_cast<int64_t>(kDraftCell), err); }
    void give_back(int who) override { ring_[static_cast<size_t>(who)].give_back(); }
    std::shared_ptr<const DrafterWeights> weights() const override { return pass_.weights(); }

private:
    Passes pass_;
    std::vector<CardRange> ring_;
    DraftSeat* seat_ = nullptr;                               // [conversations] on the card, then their contexts, then the conversations of a pass
    DraftContext* context_ = nullptr;
    int32_t* who_ = nullptr;
    DraftOut* host_ = nullptr;
    bool tree_ = false;                                       // some of them get trees
};

}  // namespace

std::string drafter_beside(const std::string& model_file) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(model_file).parent_path(), usual = dir / "Muse-Glimmer-1.5-30B-DFlash2.bfuzed";
    std::error_code none;
    if (fs::is_regular_file(usual, none)) return usual.string();
    std::vector<fs::path> found;
    for (fs::directory_iterator it(dir.empty() ? fs::path(".") : dir, none), end; !none && it != end; it.increment(none))
        if (const std::string name = it->path().filename().string(); name.size() > 15 && name.ends_with("-DFlash2.bfuzed")) found.push_back(it->path());
    return (found.size() == 1 ? found[0] : usual).string();
}

std::shared_ptr<DrafterWeights> load_drafter(const std::string& file, std::string& err, const std::optional<std::string>& sums) {
    std::shared_ptr<DrafterWeights> w = begin_drafter(file, err, sums);
    return w && drafter_there(*w, err) ? w : nullptr;
}

std::shared_ptr<DrafterWeights> begin_drafter(const std::string& file, std::string& err, const std::optional<std::string>& sums, std::atomic<bool>* stop) {
    const auto w = std::make_shared<DrafterWeights>();
    w->stop = stop;
    try {
        const auto l = std::make_shared<Loader>(Loader{file, sums ? *sums : f16sum_path(file), cached_reads_for(file), *w});
        l->begin();
        int device = 0;
        cudaGetDevice(&device);
        w->coming = std::async(std::launch::async, [l, device] {
            try {
                cudaSetDevice(device);
                l->fill();
            } catch (const std::exception& e) {
                l->w.why = e.what();
                return false;
            }
            return true;
        });
        if (files::drive_kind(file) == files::DriveKind::Disk) w->coming.wait();
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
    return w;
}

bool drafter_there(DrafterWeights& w, std::string& err) {
    if (w.coming.valid()) w.there = w.coming.get();
    if (!w.there) err = w.why;
    return w.there;
}

size_t drafter_bytes(const DrafterWeights& w) { return w.card_bytes + OnCard::bytes(); }

size_t drafter_bytes(const std::string& file) {
    RangeReader f;
    BFuzedHeader h{};
    std::string none;
    if (!f.open(file, none) || !f.read(0, &h, sizeof h, none) || std::memcmp(h.magic, "FUSED16\0", 8) != 0 || h.n_dense_tensors > 1u << 16) return 0;
    std::vector<BFuzedDenseEntry> table(h.n_dense_tensors);
    if (!f.read(h.dense_table_offset, table.data(), table.size() * sizeof(BFuzedDenseEntry), none)) return 0;
    size_t all = rope_bytes(kMaxContext + kBlock);
    for (const BFuzedDenseEntry& t : table) {
        if (std::string(t.name, strnlen(t.name, sizeof t.name)).ends_with("_codebook")) continue;                      // in RAM
        all += round_up(t.codec_id == kCodecRawBf16 ? 2 * t.byte_len : t.byte_len);                                     // vectors lie there in FP32
    }
    return all + OnCard::bytes();
}

void set_bytes(DrafterWeights& w, bool on) {
    w.fc.bytes = w.selector.bytes = on;
    for (DrafterWeights::Layer& l : w.layer)
        for (Matrix* m : {&l.conv_a, &l.q, &l.k, &l.v, &l.o, &l.conv_m, &l.gate, &l.up, &l.down}) m->bytes = on;
}
const std::vector<Checked>& checked_of(const DrafterWeights& w) { return w.checked; }
size_t drafter_context_bytes() { return kRingCells * kDraftCell; }

template <class T, class... A>
static std::unique_ptr<T> made(std::string& err, std::shared_ptr<DrafterWeights> w, const DrafterBind& b, const A&... more) {
    if (!w || !b.embedding || !b.head || !b.scratch.data) {
        err = "drafter: no weights, embedding, head or scratch";
        return nullptr;
    }
    try {
        return std::make_unique<T>(std::move(w), b, more...);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}
std::unique_ptr<Drafter> Drafter::make(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, std::string& err) { return made<OnCard>(err, std::move(w), b); }
std::unique_ptr<Drafters> Drafters::make(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, const std::vector<DraftPlace>& place, std::string& err) { return made<OnCards>(err, std::move(w), b, place); }

}  // namespace bfuzed::muse
