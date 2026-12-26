#pragma once
// The attention of Muse Glimmer: what lies between the q / k / v / gate products and the o product. The output goes straight to the operand of
// the o product (dense/operand.cuh).
//
//   * A row's bits depend on its own position and its own keys only: not on the rows beside it, nor on the launch's bound.
//   * Positions are read on the card, so a window can be queued before the window ahead of it has ended.
#include "dense/matrix.hpp"
#include "dense/product.hpp"
#include "kv/kv_form.hpp"
#include "models/muse/draft_tree.hpp"
#include "models/muse/geometry.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed::muse {
// The cache of one layer of one conversation: cells of keys and of values, each a unit of kv/kv_form.hpp (two heads of 128); position p lies in cell p % cells (a window layer: a ring
// of the window and the rows of the longest call; a global layer: one cell a position). `stride`: bytes from a cell to the next, a multiple of 16 (kv_unit_bytes when the cells lie end
// to end). The cells of a global layer have any forms, keys and values each their own; those of a window layer are 16-bit words: a ring is small. One call, one pair of forms.
// Words are what the Tensor Cores take here, FP16: a Bf16 cell holds its BF16 numbers as the FP16 numbers they are, so it takes the way of Fp16 cells and only its writer differs.
static_assert(kKvUnit == kKvDim);
struct LayerKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cells = 0;
    int64_t k_stride = 512, v_stride = 512;
    KvForms form;
    int32_t k_side = 0, v_side = 0;                           // bytes from a cell's keys, from its values, to their side, which lies on a multiple of its size (of 16 at most); 0: right behind them
    BFUZED_KV_FORM_HD constexpr int side(bool values) const { return values ? (v_side ? v_side : 2 * kv_half_bytes(form.v)) : k_side ? k_side : 2 * kv_half_bytes(form.k); }
};
// The rows of a window that holds several conversations, on the card. The window's first kernel writes it, so one captured window serves any conversations, however they share its rows.
inline constexpr int kRunRows = 4;                            // rows of one conversation that share the reading of their keys, in a window of several; alone it is twice as many
struct KvTable {
    int32_t convs;                                            // conversations in the window
    int32_t runs;                                             // stretches of at most kRunRows consecutive rows of one conversation, in row order
    struct Run { int32_t row, n; } run[dense::kMaxRows];
    int32_t last[dense::kMaxRows];                            // of each row: 1 if it is its conversation's last one
    uint8_t* base[2][dense::kMaxRows];                        // of each row: the cells of its conversation's window layers [0] and global layers [1]
};
struct KvRows {                                               // whose cache each row of a call uses
    LayerKv kv;                                               // without a table: the one conversation's; with one: k and v are the layer's offsets from a row's KvTable::base
    const KvTable* table = nullptr;
    int32_t max_runs = 0;                                     // with a table: at least its runs, sizes the grid only
    int32_t run_rows = kRunRows;                              // with a table: the longest run, 1 or kRunRows, picks the kernel only
    const RowWay* way = nullptr;                              // on the card, [rows]: the rows are trees of drafts, one a conversation (models/muse/draft_tree.hpp); more than one row
};

// Rows that run ahead of a cache which they may only read (models/muse/two_clock.hpp): the positions from *from on, read on the card, lie in cells of their own, position p in cell
// p % cells (512 bytes, end to end; a power of two), and a call writes its rows there. Earlier positions come from the cache. One conversation a call. These cells are words whatever
// the cache's form is: BF16 numbers where that is Bf16 or Bfuzed16, else FP16 ones. Beside a cache whose values are stored turned (kv_turned) the values here are turned too: a row sums both.
struct KvAhead {
    void* k = nullptr;                                        // null: the cache holds every position, the rows' own too
    void* v = nullptr;
    int32_t cells = 0;
    const int32_t* from = nullptr;
};

struct RopeTables { const float* lo = nullptr; const float* hi = nullptr; };          // (cos, sin) of (p & 255) f_i and of (p & ~255) f_i
size_t rope_bytes(int64_t positions);
void rope_tables(int64_t positions, float* lo, float* hi);    // host arrays, lo then hi, rope_bytes in all

// After the products of h: q and k normed per head and rotated (window layers), q scaled, k and v written to the rows' cells.
struct AttnPrep {
    const float *q = nullptr, *k = nullptr, *v = nullptr;     // [rows][stride]
    int64_t q_stride = kQDim, k_stride = kKvDim, v_stride = kKvDim;
    const int32_t* pos = nullptr;                             // device [rows]; may be read before the call ahead ends: it holds these positions or earlier ones, never garbage
    bool global = false;
    RopeTables rope;
    float* q_out = nullptr;                                   // [rows][4096]
    KvRows kv;
    KvAhead ahead;
    uint32_t* dropped = nullptr;                              // on the card: += the values of Bfuzed16 cells that found no room in their unit's list (kv/kv_form.hpp); null: nobody counts
};
void attn_prep(const AttnPrep& a, int rows, cudaStream_t s);

// softmax(q k^T) v over the keys of each row's conversation up to the row itself (a window layer: the last 2,048), times sigmoid(gate), as the input of `out`.
struct AttnWindow {
    const float* q = nullptr;                                 // attn_prep's q_out
    const float* gate = nullptr;                              // the gate product, [rows][gate_stride]
    int64_t gate_stride = kQDim;
    const int32_t* pos = nullptr;
    bool global = false;
    KvRows kv;
    KvAhead ahead;
    int64_t max_keys = kWindow;                               // global: at least the keys of the last row (sizes the grid only; the caller passes a power of two)
    void* scratch = nullptr;
    dense::Target out;
};
size_t attn_scratch_bytes(int rows);
void attn_window(const AttnWindow& a, int rows, cudaStream_t s);

// Behind the accept of a window that held a tree: the cells of the kept way move into place in all these layers of one conversation, from position pos[0] + row[d] to pos[0] + d.
// `layer` is a host array, at most kLayers of them; pos and kept lie on the card. One launch.
void kv_keep(const LayerKv* layer, int layers, const int32_t* pos, const KeptWay* kept, cudaStream_t s);

// The same for `rows` consecutive positions of a prompt chunk, pos0 ..: the chunk's keys are in the cache already (attn_prep of the chunk), so a window layer's ring holds
// kWindow - 1 + rows cells at least, and a multiple of kPromptKeyTile.
inline constexpr int kPromptKeyTile = 48;
struct AttnPrompt {
    const float* q = nullptr;
    const float* gate = nullptr;
    int64_t gate_stride = kQDim;
    int64_t pos0 = 0;
    bool global = false;
    LayerKv kv;
    float* out = nullptr;                                     // FP32 [rows][4096], gated
    // Cells that are neither words nor have 8 bits are opened into words here, once a chunk: 512 bytes a position and side. If there is less, the chunk takes the positions in rounds, and 18 KB a row
    // hold its sums between two of them; the bits are the same. On a multiple of 128
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
};
bool attn_prompt(const AttnPrompt& a, int rows, cudaStream_t s);                       // false: a ring of part tiles, the driver refuses the cache's tensor map, or too little scratch for a round
// The rows a chunk of at most `most` should have on the current card: a few less where a few more would keep a few of its SMs at work for as long as all the others were (2,048 rows are 3.01 waves of
// blocks on 170 SMs and take the time of four; 2,040 are three).
int attn_prompt_rows(int most);

}  // namespace bfuzed::muse
