#pragma once
// The products of a prompt chunk: y = W x for hundreds to thousands of rows at once, whatever the codec of a matrix, its bits and the place of its parts. Now the Tensor Cores are
// the bound and no longer the memory (dense/product.hpp), and that decides the design:
//
//   * The input is one FP16 part a value (RowForm::Fp16): 2^-12 relative, an eighth of BF16's rounding, at the speed of BF16. The products of 64 inputs are summed up in FP16, which the Tensor
//     Cores do at twice the rate, everything else in FP32. Together a fifth or less of the error of BF16 inputs and outputs.
//   * Or, when the caller says so and for EXL3 matrices, one INT8 part a value (RowForm::Int8), the weights in 8 bits too, the sums of 128 inputs in whole numbers: about 1.6 times as fast, because the card's
//     power bounds these products and one of them takes little more than half of it. The error of an output is 3e-3 to 1e-2, the creators' BF16 way makes 2e-3.
//   * One kernel does everything between two rows of FP16 inputs. A warp decodes the weights again for every 256 rows beside its products, and does the output Hadamard and the SwiGLU behind them.
//     No matrix is ever written out.
//   * A row's bits depend on the row alone: its sums run through the inputs in one fixed order, in one place. So the rows can be shared out among the blocks as it suits the card.
#include "dense/matrix.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed::dense {
inline constexpr int kPromptTerms = 4;

// Where the kernel ahead leaves the input of matrix m: FP16 [rows][cols], or `fast` and for an EXL3 matrix, rows in INT8 of the same size. All lossless matrices with this input read the same rows, an
// EXL3 matrix its own.
inline RowForm prompt_form(const Matrix& m, bool fast) { return fast && m.codec == Codec::Exl3 ? RowForm::Int8 : RowForm::Fp16; }
inline Target prompt_target(const Matrix& m, uint16_t* x, bool fast = false) { return {m.codec == Codec::Exl3 ? m.su : nullptr, x, prompt_form(m, fast)}; }

struct PromptTerm {                                           // y = W x for every row
    const Matrix* w = nullptr;
    const uint16_t* x = nullptr;                              // prompt_target
    float* y = nullptr;                                       // FP32, row r at y + r * stride
    int64_t stride = 0;
    RowForm form = RowForm::Fp16;                             // of x: prompt_form
};

// Up to kPromptTerms independent products of matrices with the same number of inputs, in one launch.
void prompt_products(const PromptTerm* t, int n, int rows, cudaStream_t s);

// silu(gate) * up, the two products of an MLP, as the input `next` of the down matrix. `low` [rows][outputs]: scratch; the gate's sums wait there and in next's own place for up's.
void prompt_swiglu(const PromptTerm& gate, const PromptTerm& up, const Target& next, uint16_t* low, int rows, cudaStream_t s);

}  // namespace bfuzed::dense
