// products() and swiglu() of dense/product.hpp: which matrices share a launch, the scratch.
//
// All matrices of a codec that belong to one step share a launch, whatever their bits. Lossless matrices beside compressed ones (k and v) go first: their launch starts when
// the operands are complete, so the launch behind it needs no wait for its own input, and the short products run in the shade of the long ones.
#include "dense/exl3_window.cuh"
#include "dense/glue.hpp"
#include "dense/planes_window.cuh"

#include <algorithm>
#include <atomic>
#include <utility>
#include <vector>

namespace bfuzed::dense {
namespace {
// The scratch: tickets of the row blocks, counters of the claims | the FP32 rows of a gate and an up whose products do not end in one kernel | partial sums
constexpr size_t kTickets = 16384;                            // row blocks of a launch: the lossless head has 12,628 of 16 rows
constexpr uint32_t kCounters = 1024;
constexpr size_t kZeros = (kTickets + kCounters) * sizeof(uint32_t);
constexpr size_t kRowsWidth = 19968;
constexpr size_t rows_bytes(int T) { return 2 * static_cast<size_t>(T) * kRowsWidth * sizeof(float); }
struct Room {
    uint32_t* tickets;
    float* rows;
    float4* part;
    size_t part_bytes;
};
Room room_of(const Scratch& w, int T) {
    const size_t at = kZeros + rows_bytes(T);
    if (!w.data || w.bytes <= at) throw std::invalid_argument("dense product: scratch too small");
    char* const p = static_cast<char*>(w.data);
    return {reinterpret_cast<uint32_t*>(p), reinterpret_cast<float*>(p + kZeros), reinterpret_cast<float4*>(p + at), w.bytes - at};
}

uint32_t* next_counter(const Room& room) {                    // launches that may overlap have different ones
    static std::atomic<uint32_t> launches{0};
    return room.tickets + kTickets + launches.fetch_add(1) % kCounters;
}

void check_term(const Term& t) {
    if (!t.w || !t.x || t.w->rows == 0) throw std::invalid_argument("dense product: a term without a matrix or an operand");
    if (t.w->codec == Codec::Exl3 ? t.w->rows % 128 || t.w->cols % 128 || t.w->cols < 512 || t.w->bits < 3 || t.w->bits > 8 : t.w->rows % 16 || t.w->cols % 64)
        throw std::invalid_argument("dense product: a shape or a bit count without a kernel");
    if (t.w->codec == Codec::Planes && !t.high_only && !t.w->planes.low) throw std::invalid_argument("dense product: the low parts are not on the card");
}

exl3::Mat exl3_mat(const Term& t) {
    exl3::Mat m{};
    m.w = reinterpret_cast<const uint8_t*>(t.w->trellis);
    m.x = static_cast<const uint8_t*>(t.x);
    m.sv = t.w->sv;
    m.bits = static_cast<int>(t.w->bits);
    m.y = t.y;
    m.stride = t.stride;
    m.rows = static_cast<int>(t.w->rows);
    m.cols = static_cast<int>(t.w->cols);
    return m;
}
void launch_exl3(exl3::WindowArgs& a, int T, const Room& room, cudaStream_t s) {
    a.T = T;
    a.tickets = room.tickets;
    a.counter = next_counter(room);
    a.part = room.part;
    exl3::launch_window(a, room.part_bytes, s);
}

// T <= kMaxRows
void products_window(const Term* t, int n, int T, const Room& room, cudaStream_t s) {
    using planes::Source;
    bool ready = false;
    for (const Source src : {Source::Exact, Source::High, Source::Rough}) {
        planes::WindowArgs a;
        for (int i = 0; i < n; ++i) {
            if (t[i].w->codec != Codec::Planes || src != (!t[i].high_only ? Source::Exact : t[i].rough ? Source::Rough : Source::High)) continue;
            planes::WindowMat& m = a.m[a.mats++];
            m.w = t[i].w->planes;
            m.x = static_cast<const uint4*>(t[i].x);
            m.y = t[i].y;
            m.stride = t[i].stride;
            m.rows = t[i].w->rows;
            m.cols = t[i].w->cols;
            m.slices = t[i].w->uncut;
        }
        if (!a.mats) continue;
        a.T = static_cast<uint32_t>(T);
        a.tickets = room.tickets;
        a.part = room.part;
        const auto launch = src == Source::Exact ? planes::launch_window<Source::Exact> : src == Source::High ? planes::launch_window<Source::High> : planes::launch_window<Source::Rough>;
        launch(a, room.part_bytes, s);
        ready = true;
    }
    for (const bool bytes : {false, true}) {
        exl3::WindowArgs a{};
        for (int i = 0; i < n; ++i)
            if (t[i].w->codec == Codec::Exl3 && t[i].w->bytes == bytes) a.m[a.mats++] = exl3_mat(t[i]);
        if (!a.mats) continue;
        a.bytes = bytes;
        a.ready = ready;
        launch_exl3(a, T, room, s);
        ready = true;
    }
}

// The rows from r0 on (a multiple of 8) as a window of their own
Term from_row(Term t, int r0) {
    t.x = static_cast<const uint8_t*>(t.x) + operand_bytes(t.w->cols, r0, t.w->codec == Codec::Exl3 ? kExl3Record : kPlanesRecord);
    t.y = t.y ? t.y + r0 * t.stride : nullptr;
    return t;
}

}  // namespace

size_t scratch_bytes(int rows) {
    using Shape = std::pair<uint32_t, uint32_t>;              // outputs, inputs of the steps with the largest sums
    using Steps = std::vector<std::vector<Shape>>;
    static const Steps kModel = {{{4096, 6656}, {4096, 6656}, {256, 6656}, {256, 6656}}, {{6656, 4096}}, {{19968, 6656}, {19968, 6656}}, {{6656, 19968}}, {{202112, 6656}}};
    static const Steps kContext = {{{6656, 33280}}, std::vector<Shape>(kMaxTerms, {1024, 6656})};
    const auto need = [](const Steps& steps, int T) {
        size_t part = 0;
        for (const auto& step : steps) {
            exl3::WindowArgs e{};
            planes::WindowArgs p;
            e.T = T;
            p.T = static_cast<uint32_t>(T);
            for (const auto& [r, c] : step) {
                e.m[e.mats].rows = static_cast<int>(r), e.m[e.mats++].cols = static_cast<int>(c);
                p.m[p.mats].rows = r, p.m[p.mats++].cols = c;
            }
            part = std::max({part, static_cast<size_t>(planes::plan(p).part), exl3::plan(e).part});
        }
        return rows_bytes(T) + part * sizeof(float4);
    };
    // a drafter's context goes through its products in pieces of kMaxRows, whatever the rows of the window beside it
    return kZeros + std::max(need(kModel, std::min(rows, kMaxRows)), need(kContext, kMaxRows)) + 256;
}

void scratch_init(const Scratch& w, cudaStream_t s) {
    room_of(w, 0);
    check(cudaMemsetAsync(w.data, 0, kZeros, s), "scratch");
}

void products(const Term* t, int n, int rows, const Scratch& w, cudaStream_t s) {
    if (n < 1 || n > kMaxTerms) throw std::invalid_argument("dense product: 1 to " + std::to_string(kMaxTerms) + " terms");
    for (int i = 0; i < n; ++i) {
        check_term(t[i]);
        if (!t[i].y) throw std::invalid_argument("dense product: a term without its rows");
    }
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        Term u[kMaxTerms];
        for (int i = 0; i < n; ++i) u[i] = from_row(t[i], r0);
        products_window(u, n, std::min(rows - r0, kMaxRows), room_of(w, std::min(rows, kMaxRows)), s);
    }
}

void swiglu(const Term& gate, const Term& up, const Target& next, float* h, int64_t h_stride, int rows, const Scratch& w, cudaStream_t s) {
    check_term(gate);
    check_term(up);
    if (gate.w->rows != up.w->rows || gate.w->rows > kRowsWidth || !next.operand) throw std::invalid_argument("dense swiglu: shapes");
    const Room room = room_of(w, std::min(rows, kMaxRows));
    const bool g = gate.w->codec == Codec::Exl3, u = up.w->codec == Codec::Exl3;
    const int width = static_cast<int>(gate.w->rows);
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int T = std::min(rows - r0, kMaxRows);
        const Target to = {next.su, static_cast<char*>(next.operand) + operand_bytes(gate.w->rows, r0, next.su ? kExl3Record : kPlanesRecord), next.rows};
        float* const hr = h ? h + r0 * h_stride : nullptr;
        Term both[2] = {from_row(gate, r0), from_row(up, r0)};
        for (int i = 0; i < 2; ++i) both[i].y = room.rows + static_cast<size_t>(i) * T * width, both[i].stride = width;
        if (!g && !u) {
            products_window(both, 2, T, room, s);
            swiglu_rows(both[0].y, both[1].y, width, T, width, to, hr, h_stride, s);
            continue;
        }
        exl3::WindowArgs a{};
        if (g && u && gate.w->cols == up.w->cols && gate.w->bytes == up.w->bytes) {
            for (const Term& t : both) a.m[a.mats++] = exl3_mat(t);
        } else {                                              // one product ends first, its rows in the scratch; the other, a compressed one, ends the MLP
            const int last = u ? 1 : 0;
            products_window(&both[1 - last], 1, T, room, s);
            a.m[a.mats++] = exl3_mat(both[last]);
            a.other = both[1 - last].y;
            a.other_is_gate = last == 1;
            a.ready = true;
        }
        a.bytes = (u ? up : gate).w->bytes;
        a.next = to;
        a.h = hr;
        a.h_stride = h_stride;
        launch_exl3(a, T, room, s);
    }
}

}  // namespace bfuzed::dense
