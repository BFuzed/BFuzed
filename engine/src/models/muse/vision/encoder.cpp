// The tower on the card (vision.hpp). Two weight slots stream in turn, the rows go in chunks. The stored planes go to the card as the file holds them, a matrix is decoded there to FP16 times one power of two
// (exact), its input is FP16 (an eighth of the rounding of the creators' BF16) and every sum, norm and the residual are FP32.
#include "models/muse/vision/kernels.hpp"
#include "models/muse/vision/preprocess.hpp"

#include "bfuzed_format.hpp"
#include "cache/direct_file.hpp"
#include "cache/range_reader.hpp"
#include "vision/cpu_parallel.hpp"
#include "weights/f16sum.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <thread>
#include <tuple>

namespace bfuzed::muse {
using namespace tower;

namespace {
constexpr int kVisionLayers = 50, kAdapter = 4096, kChunk = 2048;                 // kChunk: rows of a product
constexpr int kFineLayers = 10;                                                   // see pass()
constexpr int kUnits = 1 + kVisionLayers + 3;                                     // the ends of the tower; the layers; the adapter's two matrices and the projection
constexpr size_t kSlotBytes = 54ull << 20;                                        // the largest unit that streams
constexpr size_t kEndsBytes = 6ull << 20;
constexpr size_t kProductScratch = 32ull << 20;
constexpr int kSmallest = 4;                                                      // patches of the smallest picture

bool full_layer(int l) { return l % 4 == 3 || l == kVisionLayers - 1; }           // the others attend in windows of 32 x 32 patches
size_t pad(size_t b) { return (b + 255) & ~size_t{255}; }
size_t page(size_t b) { return (b + 4095) & ~size_t{4095}; }

struct DeviceGuard {
    int before = 0;
    explicit DeviceGuard(int d) { cudaGetDevice(&before); if (before != d) cudaSetDevice(d); }
    ~DeviceGuard() { cudaSetDevice(before); }
};

bool ok_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    cudaGetLastError();
    if (err.empty()) err = std::string("the image encoder: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

struct Tensor {
    size_t at = 0;                                                                // from the start of its unit
    uint32_t entry = 0;                                                           // in the file's table
    planes::PlanesHeader h{};                                                     // matrices in planes
    int top = 0;                                                                  // their largest exponent, as BF16 holds it
};
struct Unit {
    uint64_t file_at = 0;                                                         // a whole number of pages
    size_t bytes = 0;
    size_t ram_at = 0;
};
struct Layer { Tensor q, k, v, o, up, down, bq, bk, bv, bo, bup, bdown, n1w, n1b, n2w, n2b; };

// The power of two that brings weights below 2^(top - 126) under 2^15.
float scale_of(int top) { return std::ldexp(1.f, 15 - (top - 126)); }

// The largest exponent of a stored matrix: the tables name the ten most frequent, the rest lie raw behind each unit's codes.
int top_exponent(const uint8_t* blob, const planes::PlanesHeader& h) {
    int top = 0;
    for (uint8_t e : h.exp1) top = std::max<int>(top, e);
    for (uint8_t e : h.exp2) top = std::max<int>(top, e);
    const uint32_t* const index = reinterpret_cast<const uint32_t*>(blob + h.off_index);
    for (uint32_t u = 0; u < h.units; ++u) {
        const uint64_t* id = reinterpret_cast<const uint64_t*>(blob + h.off_fixed + static_cast<size_t>(u) * planes::kFixedBytes + planes::kOffIds);
        uint32_t n = 0;
        for (int i = 0; i < 32; ++i) n += static_cast<uint32_t>(std::popcount(id[i] & (id[i] >> 1) & 0x5555555555555555ull));
        const uint8_t* const codes = blob + h.off_codes + 4ull * index[u];
        for (uint32_t i = (3u * n + 7u) / 8u, end = 4u * (index[u + 1] - index[u]); i < end; ++i) top = std::max<int>(top, codes[i]);
    }
    return top;
}

// y [rows][outs] = scale * (x + lo) [rows][ins] w^T for w [outs][ins]: FP16 x FP16 with FP32 sums; lo may be null. One algorithm a shape, chosen once.
class Products {
public:
    ~Products() {
        for (auto& [k, p] : plans_) {
            cublasLtMatmulDescDestroy(p.op);
            for (cublasLtMatrixLayout_t l : {p.a, p.b, p.c}) cublasLtMatrixLayoutDestroy(l);
        }
        if (lt_) cublasLtDestroy(lt_);
    }
    bool run(const uint16_t* x, const uint16_t* lo, const uint16_t* w, float* y, int rows, int ins, int outs, float scale, void* scratch, cudaStream_t s, std::string& err) {
        const auto check = [&](cublasStatus_t e, const char* what) {
            if (e != CUBLAS_STATUS_SUCCESS && err.empty()) err = std::string("the image encoder: ") + what + ": cuBLAS status " + std::to_string(static_cast<int>(e));
            return e == CUBLAS_STATUS_SUCCESS;
        };
        if (!lt_ && !check(cublasLtCreate(&lt_), "cublasLtCreate")) return false;
        auto it = plans_.find({rows, ins, outs});
        if (it == plans_.end()) {
            Plan p;
            const cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
            const size_t most = kProductScratch;
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulHeuristicResult_t r{};
            int found = 0;
            const bool ok = check(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "a product") &&
                            check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t), "a product") &&
                            check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n), "a product") &&
                            check(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16F, ins, outs, ins), "a product") &&
                            check(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16F, ins, rows, ins), "a product") &&
                            check(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, outs, rows, outs), "a product") && check(cublasLtMatmulPreferenceCreate(&pref), "a product") &&
                            check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &most, sizeof most), "a product") &&
                            check(cublasLtMatmulAlgoGetHeuristic(lt_, p.op, p.a, p.b, p.c, p.c, pref, 1, &r, &found), "a product's algorithm");
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            p.algo = r.algo;
            p.scratch = r.workspaceSize;
            it = plans_.emplace(std::make_tuple(rows, ins, outs), p).first;
            if (!ok || !found) {
                if (err.empty()) err = "the image encoder: no algorithm for a product";
                return false;
            }
        }
        const Plan& p = it->second;
        const float zero = 0.f, one = 1.f;
        return check(cublasLtMatmul(lt_, p.op, &scale, w, p.a, x, p.b, &zero, y, p.c, y, p.c, &p.algo, scratch, p.scratch, s), "a product") &&
               (!lo || check(cublasLtMatmul(lt_, p.op, &scale, w, p.a, lo, p.b, &one, y, p.c, y, p.c, &p.algo, scratch, p.scratch, s), "a product"));
    }

private:
    struct Plan {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulAlgo_t algo{};
        size_t scratch = 0;
    };
    cublasLtHandle_t lt_ = nullptr;
    std::map<std::tuple<int, int, int>, Plan> plans_;
};

// The borrowed region for N patches in one pass. `wide` serves three uses in turn: at the start the frames and the embedded patches, in a layer first q, k, v, then the wide side
// of the MLP; at the end the final rows.
struct Region {
    uint8_t *ends, *slot[2], *wide;
    uint16_t *dense, *table, *rows, *rows_lo, *h, *h_lo;
    float *x, *g;
    int32_t *order, *place;
    Span* spans;
    float2* turns;
    void* scratch;
    size_t bytes;
    static constexpr size_t kQkvParts = 5;                                        // q, k, v and the second parts of q and k
    static Region carve(uint8_t* base, int patches) {
        Region r{};
        size_t at = 0;
        const auto take = [&](size_t b) { uint8_t* p = base ? base + at : nullptr; at += pad(b); return p; };
        const size_t n = patches, chunk = std::min<size_t>(n, kChunk), w = kWide, f = kInner;
        r.ends = take(kEndsBytes);
        r.slot[0] = take(kSlotBytes);
        r.slot[1] = take(kSlotBytes);
        r.dense = reinterpret_cast<uint16_t*>(take((w * w + 2 * w * f) * 2));     // o, up and down of a layer; or q, k and v; or a matrix of the adapter
        r.table = reinterpret_cast<uint16_t*>(take(kTable * kTable * w * 2));
        r.x = reinterpret_cast<float*>(take(n * w * 4));                          // the residual
        r.wide = take(std::max(n * w * 2 * kQkvParts, chunk * f * (4 + 2 + 2)));
        r.rows = reinterpret_cast<uint16_t*>(take(n * w * 2));                    // the attention's output; the patch rows; the merged rows
        r.rows_lo = reinterpret_cast<uint16_t*>(take(n * w * 2));
        r.g = reinterpret_cast<float*>(take(chunk * 3 * w * 4));                  // a chunk's products
        r.h = reinterpret_cast<uint16_t*>(take(chunk * w * 2));                   // normed rows
        r.h_lo = reinterpret_cast<uint16_t*>(take(chunk * w * 2));
        r.order = reinterpret_cast<int32_t*>(take(n * 4));
        r.place = reinterpret_cast<int32_t*>(take(n * 4));
        r.spans = reinterpret_cast<Span*>(take(n * sizeof(Span)));
        r.turns = reinterpret_cast<float2*>(take(n / 2 * 24 * sizeof(float2)));
        r.scratch = take(kProductScratch);
        r.bytes = at;
        return r;
    }
};

}  // namespace

struct MuseVision::Impl {
    int device = 0;
    std::string file;
    bool in_ram = true;
    Unit unit[kUnits];
    Layer layer[kVisionLayers];
    Tensor patch, table, pre_w, pre_b, post_w, post_b, adapter[3];
    uint8_t* host = nullptr;                                                      // pinned: every unit, or three slots the file is read into
    size_t host_bytes = 0;
    DirectFile direct;
    Products products;
    cudaStream_t s = nullptr, copies = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {}, sent[3] = {};
    vision::RegionLender lender;
    uint8_t* region = nullptr;
    bool lent = false;
    int room = 0;                                                                 // patches the open region holds

    ~Impl() {
        DeviceGuard g(device);
        close_region();
        direct.close();
        for (cudaEvent_t e : {ready[0], ready[1], freed[0], freed[1], sent[0], sent[1], sent[2]}) if (e) cudaEventDestroy(e);
        if (s) cudaStreamDestroy(s);
        if (copies) cudaStreamDestroy(copies);
        if (host) cudaFreeHost(host);
    }

    bool read_unit(int u, uint8_t* to, std::string& err) {                        // from the file, many requests at once
        constexpr size_t kPiece = 4u << 20;
        const size_t bytes = page(unit[u].bytes);
        int in_flight = 0;
        for (size_t at = 0; at < bytes; at += kPiece, ++in_flight)
            if (!direct.submit(unit[u].file_at + at, to + at, static_cast<uint32_t>(std::min(kPiece, bytes - at)), at, err)) return false;
        bool ok = true;
        for (Completion c[16]; in_flight > 0;) {
            const int n = direct.wait(c, 16, 60000);
            if (n <= 0) { err = "the image encoder: the model file does not answer: " + direct.pending_report(); return false; }
            for (int i = 0; i < n; ++i, --in_flight) ok &= c[i].ok && c[i].tag + c[i].bytes >= std::min<uint64_t>(c[i].tag + kPiece, unit[u].bytes);
        }
        if (!ok) err = "the image encoder: reading the model file failed";
        return ok;
    }

    void close_region() {
        if (!region) return;
        cudaStreamSynchronize(s);
        cudaStreamSynchronize(copies);
        if (!lent) cudaFree(region);
        else if (lender.give_back) lender.give_back();
        region = nullptr;
        room = 0;
    }

    // A region for `best` patches a pass, or, when that much is not to be had, for the `least` one picture needs.
    bool open_region(int best, int least, std::string& err) {
        if (region && room >= least) return true;
        close_region();
        for (int n : {best, least}) {
            err.clear();
            const size_t bytes = Region::carve(nullptr, n).bytes;
            if (lender.lend) region = static_cast<uint8_t*>(lender.lend(bytes, err));
            else if (cudaMalloc(reinterpret_cast<void**>(&region), bytes) != cudaSuccess) { cudaGetLastError(); region = nullptr; }
            if (region) {
                lent = static_cast<bool>(lender.lend);
                room = n;
                const Region r = Region::carve(region, n);
                if (!in_ram && !read_unit(0, host, err)) break;
                if (ok_cuda(cudaMemcpy(r.ends, host, unit[0].bytes, cudaMemcpyHostToDevice), "its tables", err) && ok_cuda(cudaStreamSynchronize(nullptr), "its tables", err)) return true;
                break;
            }
            if (err.empty()) err = "no device memory for the image encoder (" + std::to_string(bytes >> 20) + " MiB)";
            if (best == least) break;
        }
        close_region();
        return false;
    }

    bool pass(const MediaFrames* const* pics, float* const* out, int count, int patches, std::string& err);
};

MuseVision::MuseVision() : impl_(std::make_unique<Impl>()) {}
MuseVision::~MuseVision() = default;

// ---------------------------------------------------------------- opening a model file

std::unique_ptr<MuseVision> MuseVision::open(const std::string& model_file, bool in_ram, std::string& err) {
    std::unique_ptr<MuseVision> v(new MuseVision);
    Impl& m = *v->impl_;
    m.file = model_file;
    m.in_ram = in_ram;
    if (!ok_cuda(cudaGetDevice(&m.device), "no card", err)) return nullptr;
    BFuzedHeader hd;
    std::vector<BFuzedDenseEntry> t;
    {
        RangeReader r;
        if (!r.open(model_file, err) || !r.read(0, &hd, sizeof hd, err)) return nullptr;
        if (std::memcmp(hd.magic, "FUSED16\0", 8) != 0 || hd.version != kFormatVersionArch || hd.arch != kArchMuseGlimmer30b) { err = "'" + model_file + "' is not a Muse Glimmer model file"; return nullptr; }
        if (hd.n_dense_tensors > 1u << 20) { err = "'" + model_file + "' has a damaged header"; return nullptr; }
        t.resize(hd.n_dense_tensors);
        if (!r.read(hd.dense_table_offset, t.data(), t.size() * sizeof t[0], err)) return nullptr;
    }
    std::map<std::string, uint32_t> by_name;
    for (uint32_t i = 0; i < t.size(); ++i)
        if (std::strstr(t[i].name, "vision")) by_name.emplace(std::string(t[i].name, strnlen(t[i].name, sizeof t[i].name)), i);
    if (by_name.empty()) { err = "the model file holds no vision tower"; return nullptr; }

    // the tensors of each unit; a unit is the span of the file they lie in
    std::vector<Tensor*> in_unit[kUnits];
    const auto want = [&](int u, Tensor& x, const std::string& name, uint64_t rows, uint64_t cols, bool coded) {
        const auto it = by_name.find("model." + name);
        if (it == by_name.end()) { if (err.empty()) err = "the model file has no tensor model." + name; return; }
        const BFuzedDenseEntry& e = t[it->second];
        const bool shape = cols ? e.ndim == 2 && e.shape[0] == rows && e.shape[1] == cols : e.ndim == 1 && e.shape[0] == rows;
        if (e.dtype != kDtypeBf16 || !shape || e.codec_id != (coded ? kCodecPlanes16x64 : kCodecRawBf16) || (!coded && e.byte_len != rows * std::max<uint64_t>(cols, 1) * 2)) {
            if (err.empty()) err = "tensor model." + name + " does not have the shape or the storage of the model's vision tower";
            return;
        }
        x.entry = it->second;
        in_unit[u].push_back(&x);
    };
    const std::string V = "vision_tower.";
    want(0, m.patch, V + "patch_embedder.patch_embedding.weight", kWide, kPatchValues, false);
    want(0, m.table, V + "patch_embedder.position_embedding_table.weight", kTable * kTable, kWide, true);
    want(0, m.pre_w, V + "ln_pre.weight", kWide, 0, false);
    want(0, m.pre_b, V + "ln_pre.bias", kWide, 0, false);
    want(0, m.post_w, V + "ln_post.weight", kWide, 0, false);
    want(0, m.post_b, V + "ln_post.bias", kWide, 0, false);
    for (int l = 0; l < kVisionLayers; ++l) {
        const std::string p = V + "layers." + std::to_string(l) + ".";
        Layer& y = m.layer[l];
        const struct { Tensor& w; Tensor& b; const char* name; int rows, cols; } mats[] = {
            {y.q, y.bq, "attn.q_proj", kWide, kWide}, {y.k, y.bk, "attn.k_proj", kWide, kWide}, {y.v, y.bv, "attn.v_proj", kWide, kWide}, {y.o, y.bo, "attn.proj", kWide, kWide},
            {y.up, y.bup, "mlp.fc1", kInner, kWide}, {y.down, y.bdown, "mlp.fc2", kWide, kInner}};
        for (const auto& a : mats) {
            want(1 + l, a.w, p + a.name + ".weight", a.rows, a.cols, true);
            want(1 + l, a.b, p + a.name + ".bias", a.rows, 0, false);
        }
        want(1 + l, y.n1w, p + "norm1.weight", kWide, 0, false);
        want(1 + l, y.n1b, p + "norm1.bias", kWide, 0, false);
        want(1 + l, y.n2w, p + "norm2.weight", kWide, 0, false);
        want(1 + l, y.n2b, p + "norm2.bias", kWide, 0, false);
    }
    want(kVisionLayers + 1, m.adapter[0], "vision_adapter.fc1.weight", kAdapter, 4 * kWide, true);
    want(kVisionLayers + 2, m.adapter[1], "vision_adapter.fc2.weight", kAdapter, kAdapter, true);
    want(kVisionLayers + 3, m.adapter[2], "vision_projection.weight", kWidth, kAdapter, true);
    if (!err.empty()) return nullptr;
    size_t largest = 0, all = 0;
    for (int u = 0; u < kUnits; ++u) {
        uint64_t lo = ~0ull, hi = 0;
        for (const Tensor* x : in_unit[u]) {
            lo = std::min(lo, t[x->entry].file_offset);
            hi = std::max(hi, t[x->entry].file_offset + t[x->entry].byte_len);
        }
        lo &= ~4095ull;
        m.unit[u] = {lo, static_cast<size_t>(hi - lo), all};
        for (Tensor* x : in_unit[u]) {
            x->at = static_cast<size_t>(t[x->entry].file_offset - lo);
            if (x->at % 256) { err = "the vision tower's tensors are not aligned as this engine reads them"; return nullptr; }
        }
        all += page(m.unit[u].bytes);
        largest = std::max(largest, page(m.unit[u].bytes));
        if (m.unit[u].bytes > (u ? kSlotBytes : kEndsBytes)) { err = "a part of the vision tower is larger than its slot"; return nullptr; }
    }

    DeviceGuard g(m.device);
    m.host_bytes = in_ram ? all : 3 * largest;
    if (!ok_cuda(cudaHostAlloc(reinterpret_cast<void**>(&m.host), m.host_bytes, cudaHostAllocDefault), "pinned memory for its weights", err)) return nullptr;
    if (!m.direct.open(model_file, err)) return nullptr;
    F16Sums sums;
    std::string none;
    const bool checked = sums.load(f16sum_path(model_file), none) && sums.dense.size() == t.size();
    const int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 16);
    for (int u = 0; u < kUnits; ++u) {                                            // every byte is read once, checked, and the scale of each matrix found
        uint8_t* const at = in_ram ? m.host + m.unit[u].ram_at : m.host;
        if (!m.read_unit(u, at, err)) return nullptr;
        std::vector<uint8_t> bad(in_unit[u].size(), 0);
        vision::parallel_items(threads, static_cast<long long>(in_unit[u].size()), [&](long long i) {
            Tensor& x = *in_unit[u][static_cast<size_t>(i)];
            const BFuzedDenseEntry& e = t[x.entry];
            const uint8_t* const b = at + x.at;
            if (checked && crc32c(b, e.byte_len) != sums.dense[x.entry]) { bad[static_cast<size_t>(i)] = 1; return; }
            if (e.codec_id != kCodecPlanes16x64) return;
            const planes::PlanesHeader* const h = planes::header_of(b, e.byte_len);
            if (!h || h->rows != e.shape[0] || h->cols != e.shape[1]) { bad[static_cast<size_t>(i)] = 1; return; }
            x.h = *h;
            x.top = top_exponent(b, *h);
        });
        for (size_t i = 0; i < bad.size(); ++i)
            if (bad[i]) { err = std::string("tensor ") + t[in_unit[u][i]->entry].name + " is damaged in '" + model_file + "'"; return nullptr; }
    }
    if (in_ram) m.direct.close();
    bool ok = ok_cuda(cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking), "a stream", err) && ok_cuda(cudaStreamCreateWithFlags(&m.copies, cudaStreamNonBlocking), "a stream", err);
    for (cudaEvent_t* e : {&m.ready[0], &m.ready[1], &m.freed[0], &m.freed[1], &m.sent[0], &m.sent[1], &m.sent[2]})
        ok = ok && ok_cuda(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "an event", err);
    if (!ok) return nullptr;
    return v;
}

size_t MuseVision::host_bytes() const { return impl_->host_bytes; }
size_t MuseVision::region_bytes(int patches) { return Region::carve(nullptr, std::max(patches, kSmallest)).bytes; }
void MuseVision::set_lender(vision::RegionLender lender) { impl_->lender = std::move(lender); }
void MuseVision::release() { DeviceGuard g(impl_->device); impl_->close_region(); }

std::string MuseVision::describe() const {
    const auto mib = [](size_t b) { return std::to_string((b + (1u << 19)) >> 20) + " MiB"; };
    return "vision on: " + mib(impl_->host_bytes) + (impl_->in_ram ? " of weights in pinned RAM" : " of pinned RAM, the weights stay in the model file") + "; an image borrows " +
           mib(region_bytes(1024)) + " to " + mib(region_bytes(kPassPatches)) + " of VRAM while it is read";
}

bool MuseVision::warm_up(std::string& err) {
    MediaFrames p;
    p.rows = p.cols = 24;                                                         // more patches than a chunk of rows, so both shapes of every product run
    p.a.assign(static_cast<size_t>(p.width()) * p.height() * 3, 127);
    std::vector<float> rows(static_cast<size_t>(p.tokens()) * kWidth);
    const bool ok = encode(p, rows.data(), err);
    release();
    return ok;
}

// ---------------------------------------------------------------- encoding

bool MuseVision::encode(const std::vector<const MediaFrames*>& pics, const std::vector<float*>& out, std::string& err) {
    err.clear();
    Impl& m = *impl_;
    int64_t all = 0;
    int largest = 0;
    for (const MediaFrames* p : pics) {
        const int n = p->patches();
        const size_t frame = static_cast<size_t>(p->width()) * p->height() * 3;
        if (p->rows < 1 || p->cols < 1 || p->tokens() > (p->video ? kMaxGroupCells : kMaxImageCells) || p->a.size() != frame || p->b.size() != (p->video ? frame : 0)) {
            err = "the image encoder: an image that was not prepared for it";
            return false;
        }
        all += n;
        largest = std::max(largest, n);
    }
    if (pics.empty()) return true;
    DeviceGuard g(m.device);
    if (!m.open_region(static_cast<int>(std::min<int64_t>(all, kPassPatches)), largest, err)) return false;
    for (size_t i = 0; i < pics.size();) {
        size_t j = i;
        int n = 0;
        while (j < pics.size() && n + pics[j]->patches() <= m.room) n += pics[j++]->patches();
        const bool ok = m.pass(&pics[i], &out[i], static_cast<int>(j - i), n, err);
        const bool done = ok_cuda(cudaStreamSynchronize(m.s), "a pass", err) & ok_cuda(cudaStreamSynchronize(m.copies), "a copy", err);
        if (!ok || !done) { m.close_region(); return false; }
        i = j;
    }
    return true;
}

bool MuseVision::Impl::pass(const MediaFrames* const* pics, float* const* out, int count, int patches, std::string& err) {
    const Region r = Region::carve(region, room);
    struct Pic { int at, n, gh, gw, cells, spans, windows, whole; };               // rows [at, at + n) of the residual; from `spans` on in the table: its windows, then the whole
    std::vector<Pic> pic;
    std::vector<int32_t> order, place(static_cast<size_t>(patches));
    std::vector<Span> spans;
    int side = 0;
    uint8_t* const frames = r.wide + pad(static_cast<size_t>(patches) * kWide * 4);
    size_t frame_at = 0;
    for (int i = 0; i < count; ++i) {
        const MediaFrames& p = *pics[i];
        Pic q{static_cast<int>(order.size()), p.patches(), p.height() / 14, p.width() / 14, p.tokens(), static_cast<int>(spans.size()), 0, 0};
        std::vector<int32_t> o;
        std::vector<int> windows;
        window_order(q.gh, q.gw, o, windows);
        int k = 0;
        for (int len : windows) {
            for (int a = 0; a < len; a += 64) spans.push_back({k + a, k + std::min(a + 64, len), k, k + len});
            k += len;
        }
        q.windows = static_cast<int>(spans.size()) - q.spans;
        for (int a = 0; a < q.n; a += 64) spans.push_back({a, std::min(a + 64, q.n), 0, q.n});
        q.whole = static_cast<int>(spans.size()) - q.spans - q.windows;
        for (int a = 0; a < q.n; ++a) place[static_cast<size_t>(q.at + o[a])] = a;
        order.insert(order.end(), o.begin(), o.end());
        side = std::max({side, q.gh, q.gw});
        for (const std::vector<uint8_t>* f : {&p.a, p.b.empty() ? &p.a : &p.b}) {
            if (!ok_cuda(cudaMemcpyAsync(frames + frame_at, f->data(), f->size(), cudaMemcpyHostToDevice, s), "an image", err)) return false;
            frame_at += f->size();
        }
        pic.push_back(q);
    }
    std::vector<float2> turns(static_cast<size_t>(side) * 24);
    for (int p = 0; p < side; ++p)
        for (int j = 0; j < 24; ++j) {
            const double a = (p + 1) * std::pow(10000.0, -2.0 * j / 48);
            turns[static_cast<size_t>(p) * 24 + j] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
        }
    if (!ok_cuda(cudaMemcpyAsync(r.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice, s), "a table", err) ||
        !ok_cuda(cudaMemcpyAsync(r.place, place.data(), place.size() * 4, cudaMemcpyHostToDevice, s), "a table", err) ||
        !ok_cuda(cudaMemcpyAsync(r.spans, spans.data(), spans.size() * sizeof(Span), cudaMemcpyHostToDevice, s), "a table", err) ||
        !ok_cuda(cudaMemcpyAsync(r.turns, turns.data(), turns.size() * sizeof(float2), cudaMemcpyHostToDevice, s), "a table", err)) return false;

    // the units stream: unit u goes to slot u % 2 when the work on unit u - 2 is done
    const auto fetch = [&](int u) {
        if (u >= kUnits) return true;
        const uint8_t* from = host + unit[u].ram_at;
        if (!in_ram) {
            uint8_t* const to = host + static_cast<size_t>(u % 3) * (host_bytes / 3);
            if (u > 3 && !ok_cuda(cudaEventSynchronize(sent[u % 3]), "a copy", err)) return false;
            if (!read_unit(u, to, err)) return false;
            from = to;
        }
        if (u > 2) cudaStreamWaitEvent(copies, freed[u % 2], 0);
        if (!ok_cuda(cudaMemcpyAsync(r.slot[u % 2], from, unit[u].bytes, cudaMemcpyHostToDevice, copies), "a copy", err)) return false;
        cudaEventRecord(ready[u % 2], copies);
        if (!in_ram) cudaEventRecord(sent[u % 3], copies);
        return true;
    };
    const auto begin = [&](int u) { cudaStreamWaitEvent(s, ready[u % 2], 0); return static_cast<const uint8_t*>(r.slot[u % 2]); };
    const auto end = [&](int u) { cudaEventRecord(freed[u % 2], s); return fetch(u + 2) && ok_cuda(cudaGetLastError(), "a kernel", err); };
    const auto raw = [](const uint8_t* at, const Tensor& x) { return reinterpret_cast<const uint16_t*>(at + x.at); };
    const auto decode = [&](const uint8_t* at, const Tensor& x, float scale, uint16_t* to) {
        decode_fp16(planes::view(x.h, at + x.at, at + x.at + x.h.off_low), x.h.rows, x.h.cols, scale, to, s);
    };
    const auto product = [&](const uint16_t* x, const uint16_t* lo, const uint16_t* w, float* y, int rows, int ins, int outs, float scale) {
        return products.run(x, lo, w, y, rows, ins, outs, scale, r.scratch, s, err);
    };
    const auto chunks = [&](auto&& fn) {                                          // a picture's rows, kChunk at a time; a chunk never holds rows of two pictures
        for (const Pic& p : pic)
            for (int a = 0; a < p.n; a += kChunk) if (!fn(p, a, std::min(kChunk, p.n - a))) return false;
        return true;
    };
    if (!fetch(1) || !fetch(2)) return false;

    // patches -> rows of the tower
    {
        const uint8_t* const e = r.ends;
        constexpr float kPatchScale = 4096.f;
        const float table_scale = scale_of(table.top);
        widen_fp16(raw(e, patch), static_cast<size_t>(kWide) * kPatchValues, kPatchScale, r.dense, s);
        decode(e, table, table_scale, r.table);
        frame_at = 0;
        for (const Pic& p : pic) {
            const size_t frame = static_cast<size_t>(p.n) * 14 * 14 * 3;
            float* const rows = reinterpret_cast<float*>(r.wide) + static_cast<size_t>(p.at) * kWide;
            uint16_t* const px = r.rows + static_cast<size_t>(p.at) * kWide;
            patch_rows(frames + frame_at, frames + frame_at + frame, p.gw, p.n, px, s);
            frame_at += 2 * frame;
            if (!product(px, nullptr, r.dense, rows, p.n, kPatchValues, kWide, 1.f / (255.f * kPatchScale))) return false;
            embed(rows, r.order + p.at, r.table, table_scale, raw(e, pre_w), raw(e, pre_b), r.x + static_cast<size_t>(p.at) * kWide, p.n, p.gh, p.gw, s);
        }
    }

    // Second FP16 parts go where the rounding is what moves the tower's output: into the scores in every layer, and into every product of the first layers, whose rounding passes
    // through all the rest. (Measured with the exact tower: any later ten layers move it a third to a fifth as far as the first ten; v, the probabilities and the inputs of the
    // adapter hardly at all.)
    constexpr size_t W = kWide;
    uint16_t* const qkv = reinterpret_cast<uint16_t*>(r.wide);
    const size_t chunk = std::min(patches, kChunk);
    float* const wide = reinterpret_cast<float*>(r.wide);                         // a chunk's product with up, then down's input and its second part
    uint16_t *const inner = reinterpret_cast<uint16_t*>(wide + chunk * kInner), *const inner_lo = inner + chunk * kInner;
    for (int l = 0; l < kVisionLayers; ++l) {
        const Layer& y = layer[l];
        const uint8_t* const at = begin(1 + l);
        const auto second = [&](uint16_t* lo) { return l < kFineLayers ? lo : nullptr; };
        const float in = scale_of(std::max({y.q.top, y.k.top, y.v.top}));
        decode(at, y.q, in, r.dense);
        decode(at, y.k, in, r.dense + W * W);
        decode(at, y.v, in, r.dense + 2 * W * W);
        const uint16_t* const bias[3] = {raw(at, y.bq), raw(at, y.bk), raw(at, y.bv)};
        if (!chunks([&](const Pic& p, int a, int n) {
                norm_rows(r.x + (p.at + a) * W, nullptr, nullptr, raw(at, y.n1w), raw(at, y.n1b), r.h, second(r.h_lo), n, s);
                if (!product(r.h, second(r.h_lo), r.dense, r.g, n, kWide, 3 * kWide, 1.f / in)) return false;
                split_qkv(r.g, bias, r.order + p.at, r.turns, p.gw, a, n, p.n, qkv + p.at * Region::kQkvParts * W, s);
                return true;
            })) return false;
        for (const Pic& p : pic) {
            const bool whole = full_layer(l);
            attention(qkv + p.at * Region::kQkvParts * W, r.spans + p.spans + (whole ? p.windows : 0), whole ? p.whole : p.windows, p.n, r.rows + p.at * W, second(r.rows_lo + p.at * W), s);
        }
        const float so = scale_of(y.o.top), su = scale_of(y.up.top), sd = scale_of(y.down.top);
        uint16_t *const up = r.dense + W * W, *const down = up + W * kInner;
        decode(at, y.o, so, r.dense);
        decode(at, y.up, su, up);
        decode(at, y.down, sd, down);
        if (!chunks([&](const Pic& p, int a, int n) {
                const size_t row = (p.at + a) * W;
                if (!product(r.rows + row, second(r.rows_lo + row), r.dense, r.g, n, kWide, kWide, 1.f / so)) return false;
                norm_rows(r.x + row, r.g, raw(at, y.bo), raw(at, y.n2w), raw(at, y.n2b), r.h, second(r.h_lo), n, s);
                if (!product(r.h, second(r.h_lo), up, wide, n, kWide, kInner, 1.f / su)) return false;
                gelu_rows(wide, raw(at, y.bup), n, kInner, inner, second(inner_lo), s);
                if (!product(inner, second(inner_lo), down, r.g, n, kInner, kWide, 1.f / sd)) return false;
                add_rows(r.x + row, r.g, raw(at, y.bdown), n, s);
                return true;
            })) return false;
        if (!end(1 + l)) return false;
    }

    // out of the tower: merge, adapter, projection; a picture at a time through each matrix
    const auto merged_at = [&](const Pic& p) { return static_cast<size_t>(p.at) * W; };
    for (int i = 0; i < count; ++i) {
        const Pic& p = pic[i];
        merge_rows(r.x + p.at * W, r.place + p.at, raw(r.ends, post_w), raw(r.ends, post_b), p.gh, p.gw, pics[i]->video ? 2 : 1, r.rows + merged_at(p), s);
    }
    float* const rows = reinterpret_cast<float*>(r.wide);
    for (int k = 0; k < 3; ++k) {
        const int u = kVisionLayers + 1 + k, ins = k ? kAdapter : 4 * kWide, outs = k == 2 ? kWidth : kAdapter;
        const uint8_t* const at = begin(u);
        const float sc = scale_of(adapter[k].top);
        decode(at, adapter[k], sc, r.dense);
        size_t cell = 0;
        for (const Pic& p : pic) {
            uint16_t* const in = r.rows + merged_at(p);                          // [cells][ins], replaced by [cells][outs]
            if (k < 2) {
                for (int a = 0; a < p.cells; a += kChunk) {
                    const int n = std::min(kChunk, p.cells - a);
                    if (!product(in + static_cast<size_t>(a) * ins, nullptr, r.dense, r.g, n, ins, outs, 1.f / sc)) return false;
                    gelu_rows(r.g, nullptr, n, outs, in + static_cast<size_t>(a) * outs, nullptr, s);
                }
            } else {
                if (!product(in, nullptr, r.dense, rows + cell * kWidth, p.cells, ins, outs, 1.f / sc)) return false;
                unit_rows(rows + cell * kWidth, p.cells, kWidth, kEps, s);
            }
            cell += static_cast<size_t>(p.cells);
        }
        if (!end(u)) return false;
    }
    size_t cell = 0;
    for (int i = 0; i < count; ++i) {
        const size_t n = static_cast<size_t>(pic[i].cells);
        if (!ok_cuda(cudaMemcpyAsync(out[i], rows + cell * kWidth, n * kWidth * 4, cudaMemcpyDefault, s), "the rows", err)) return false;
        cell += n;
    }
    return true;
}

}  // namespace bfuzed::muse
