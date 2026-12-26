#pragma once
// One weight matrix W [rows x cols] of a dense model as the product kernels read it (dense/product.hpp). The layers above see only y = W x: how W is stored and where its
// parts lie (this card, a slot that streams from RAM) is data in here. Host code; the pointers are device addresses.
#include "bfuzed_format.hpp"
#include "dense/planes_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bfuzed::dense {
enum class Codec : uint32_t { Planes = kCodecPlanes16x64, Exl3 = kCodecBFuzedQ };

// The blob of a compressed matrix (codec 5 of a dense file): header | trellis i16 [cols / 16][rows / 16][16 bits] | su fp16 [cols] | sv fp16 [rows], offsets from its start.
// W^T = diag(su) H T H diag(sv): T the values of the trellis (MUL1 codebook), H the Hadamard transform of 128 over sqrt(128), on both sides.
struct Exl3Header {
    uint32_t magic, mode, bits, one;                          // "EXL3", 3, 2..8, 1
    uint32_t off_trellis, z0, off_su, z1, off_sv, z2;
    uint32_t pad[6];
};
static_assert(sizeof(Exl3Header) == 64);
inline constexpr uint32_t kExl3Magic = 0x334C5845u;

struct Matrix {
    Codec codec = Codec::Planes;
    uint32_t bits = 16;                                       // Exl3: 3..8
    uint32_t rows = 0, cols = 0;                              // outputs, inputs. The head: 202,048 rows lossless, 202,112 in Exl3 (the last 64 are zero)
    planes::Planes planes;                                    // Planes: planes.low is null while the low parts are not on this card
    bool uncut = false;                                       // Planes: a part of a matrix whose rows are not cut into slices: neither are these, so they are summed alike (planes_window.cuh)
    const uint32_t* trellis = nullptr;                        // Exl3
    const uint16_t* su = nullptr;                             //   input scales with their signs, fp16 [cols]
    const uint16_t* sv = nullptr;                             //   output scales, fp16 [rows]
    bool bytes = false;                                       //   a window computes its product in INT8 (RowForm::Bytes)
};

// The matrix of a blob whose bytes lie at `at` on the card. Planes: `low` = where the bytes from the header's off_low on lie (null: in place, behind the high part).
inline Matrix matrix_of(uint32_t codec_id, const void* blob_head, uint32_t rows, uint32_t cols, const uint8_t* at, const uint8_t* low = nullptr) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    if (codec_id == kCodecPlanes16x64) {
        planes::PlanesHeader h;
        std::memcpy(&h, blob_head, sizeof(h));
        m.planes = planes::view(h, at, low ? low : at + h.off_low);
        return m;
    }
    Exl3Header h;
    std::memcpy(&h, blob_head, sizeof(h));
    m.codec = Codec::Exl3;
    m.bits = h.bits;
    m.trellis = reinterpret_cast<const uint32_t*>(at + h.off_trellis);
    m.su = reinterpret_cast<const uint16_t*>(at + h.off_su);
    m.sv = reinterpret_cast<const uint16_t*>(at + h.off_sv);
    return m;
}

// The rows from .. from + rows - 1 of a lossless matrix (multiples of planes::kRows), whose low parts lie at `low`.
inline Matrix rows_of(const Matrix& m, uint32_t from, uint32_t rows, const uint8_t* low) {
    Matrix r = m;
    const size_t unit = static_cast<size_t>(from / planes::kRows) * (m.cols / planes::kCols);
    r.rows = rows;
    r.planes.fixed += unit * planes::kFixedBytes;
    r.planes.index += unit;
    r.planes.low = low;
    r.uncut = true;
    return r;
}

// The input of a product as the Tensor Cores read it ("operand"), written by the kernel that computes the values (dense/operand.cuh):
//   [row / 8][column / 16][32 lanes][record]: lane l holds row l / 4 of its eight rows and columns 2 (l % 4) + {0, 1} and + {8, 9} of its sixteen.
// Planes: x itself, one operand for all lossless matrices with this input. A record has 16 bytes: the values rounded to BF16, then what the rounding left over. So the exact weights
//   meet an input of 16 to 17 bits.
// Exl3: H (x * su), so every matrix has its own. A record has 8 bytes: the values in FP16, an eighth of the rounding error of the creators' BF16 inputs and far below what the
//   compression of the weights costs. A second part would double the work of the Tensor Cores and what the operands take of the shared memory. The scale of the weights lies in
//   su, about 2^-7: times kRowsScale the values sit in the middle of FP16's range, and the product takes the factor back.
inline constexpr float kRowsScale = 128.0f;
inline constexpr float kPromptRowsScale = 32.0f, kPlainRowsScale = 1.0f / 64.0f;      // of a prompt's rows (RowForm::Fp16), EXL3 and lossless: dense/prompt_product.cu
inline constexpr size_t kPlanesRecord = 16, kExl3Record = 8;
inline constexpr size_t operand_bytes(uint32_t cols, int rows, size_t record = kPlanesRecord) { return static_cast<size_t>((rows + 7) / 8) * (cols / 16u) * 32u * record; }   // the default has room for either

// Where a kernel leaves the input of a following product, and how.
enum class RowForm : uint8_t {
    Records,                                                  // for a window's products: the records above
    Bytes,                                                    // for a window's in INT8, of an EXL3 matrix alone (Matrix::bytes): in the place of its records, laid out in dense/operand.cuh
    Fp16,                                                     // for a prompt's (dense/prompt_product.hpp): one FP16 part, plain rows [rows][cols]
    // For a prompt's in INT8, of an EXL3 matrix alone. Every 128 inputs have the 256 bytes that are theirs in FP16, and in them: 128 signed codes, every sixteen in the order 0 1 8 9 | 2 3 10 11 |
    // 4 5 12 13 | 6 7 14 15, which is that of the weights in a lane that opens a tile (exl3_tile.cuh); an FP32 scale; the sum of the codes, INT32 (int8_code_at, int8_pair_at in dense/operand.cuh).
    // H (x * su) = scale x code, the largest of the 128 at 127. Whoever has 128 values writes all that belongs to them, and nothing beside: no kernel has to see a whole row, and what waits in the
    // place of another 128 (prompt_swiglu) stays there.
    Int8,
};
struct Target {
    const uint16_t* su = nullptr;                             // null: x as it is (Planes)
    void* operand = nullptr;
    RowForm rows = RowForm::Records;
};
inline Target target_of(const Matrix& m, void* operand) {
    const bool exl3 = m.codec == Codec::Exl3;
    return {exl3 ? m.su : nullptr, operand, exl3 && m.bytes ? RowForm::Bytes : RowForm::Records};
}
inline constexpr int kMaxTargets = 4;

}  // namespace bfuzed::dense
