#pragma once
// The products of a dense model's window and the glue between them: what a layer of a window of 1..kMaxRows rows is made of, whatever the codec of a matrix, its bits and the
// place of its parts. All values are FP32 rows [rows][width] on the card; a product's input is an operand (dense/matrix.hpp) written by the call before it.
//
//   * A row's bits depend on nothing but the row: not on the number of rows, its place among them, the card, or where a matrix lies.
//   * Every call only enqueues kernels on the stream (capture-safe, no host wait), chained by programmatic dependent launch: a kernel loads its weights while the kernel
//     before it ends.
//   * The caller owns every buffer. One Scratch serves all calls of a stream.
#include "dense/matrix.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed::dense {
inline constexpr int kRows = 16;                              // rows of one request's window
inline constexpr int kMaxRows = 64;                           // rows of several requests' window: up to here a launch reads every weight once
inline constexpr int kMaxTerms = 10;

struct Scratch {                                              // partial sums and the counters of the row blocks (zero before the first call)
    void* data = nullptr;
    size_t bytes = 0;
};
size_t scratch_bytes(int rows);                               // enough for every call of this file with up to `rows` rows on the shapes of a layer and the head, and for the context of a drafter beside it
void scratch_init(const Scratch& w, cudaStream_t s);

struct Term {                                                 // y = W x for every row
    const Matrix* w = nullptr;
    const void* x = nullptr;                                  // operand
    float* y = nullptr;                                       // row r at y + r * stride
    int64_t stride = 0;
    bool high_only = false;                                   // Planes: compute with the high part alone
    bool rough = false;                                       // with high_only: and with the first part of the operand alone, for a draft
};

// Up to kMaxTerms independent products. Matrices of one codec share a launch.
void products(const Term* t, int n, int rows, const Scratch& w, cudaStream_t s);

// h = silu(gate) * up, the two products of an MLP, as the input of `next` (the down matrix). `h`, when not null, also gets it as FP32 rows. The terms' y is not used.
void swiglu(const Term& gate, const Term& up, const Target& next, float* h, int64_t h_stride, int rows, const Scratch& w, cudaStream_t s);

// x += rms(y) * w_post, rms(v) = v / sqrt(mean(v^2) + eps); then rms(x) * w_next as the input of the products that follow (n targets) and, when `xn` is set, as FP32 rows.
struct Residual {
    float* x = nullptr;                                       // [rows][width], updated in place; y null: only the second half
    const float* y = nullptr;
    const float* w_post = nullptr;
    float eps_post = 1e-8f;
    const float* w_next = nullptr;                            // null: only the first half
    float eps_next = 1e-5f;
    Target target[kMaxTargets];
    int n = 0;
    float* xn = nullptr;
    float* copy = nullptr;                                    // the updated x also here, row r at copy + r * copy_stride (what a drafter reads)
    int64_t copy_stride = 0;
};
void residual(const Residual& r, int rows, int width, cudaStream_t s);

// FP32 rows as they are -> operands (the drafter's inputs).
void pack(const float* x, int64_t stride, int rows, int width, const Target* t, int n, cudaStream_t s);

// out[r] = rms(table[tokens[r]]) (norm false: the row as it is). `table`: BF16 rows the card can read, its own memory or pinned RAM.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float eps, bool norm, float* out, cudaStream_t s);

// out[r][i] = cap * tanh(in[r][i] * mult / cap), i < n
void softcap_rows(const float* in, int64_t in_stride, int rows, int64_t n, float mult, float cap, float* out, cudaStream_t s);

}  // namespace bfuzed::dense
