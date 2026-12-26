#pragma once
// KV dtype tag of the QSA cache (template parameter of every QSA KV reader/writer) and its row geometry. Host-safe (no CUDA types), so
// kv/paged_kv.cpp, the config and the memory modules can use it. The device codecs are in kv/kv_dtype.cuh.
//   BF16/FP16: one 16-bit word per element, 512 B per (token, head, K or V) row. BF16 is the exact default (model dtype).
//   FP8      : E4M3 per element, scale 1.0, 256 B per row.
//   NVFP4    : vLLM Qwen4 QAT format, 128 B packed E2M1 (even element = low nibble) + 16 B E4M3 block scales
//              (one per 16 elements), no global scale, 144 B per row.
// Row (token, head) of a K or V array sits at byte offset ((token*2 + head) * kv_row_bytes).
//
// 0 .. 3 are the four caches whose keys and values share one of these forms; each has kernels of its own. Every other pair of the forms of kv/kv_form.hpp is one tag, 16 + 16 k + v, and
// all of them go through one more instantiation (template argument KV_PAIR), which takes the forms from the tag at run time. A pair has one tag: bf16/bf16 is 0, never 16.
#include <cstddef>

#include "kv/kv_form.hpp"

#ifdef __CUDACC__
#define BFUZED_KV_HD __host__ __device__
#else
#define BFUZED_KV_HD
#endif

namespace bfuzed {
enum KvDtype : int { KV_BF16 = 0, KV_FP16 = 1, KV_FP8 = 2, KV_NVFP4 = 3, KV_PAIR = 16 };

BFUZED_KV_HD constexpr bool kv_is_pair(int dt) { return dt >= KV_PAIR; }
BFUZED_KV_HD constexpr KvForms kv_pair_of(int dt) {           // the forms of any tag
    return kv_is_pair(dt) ? KvForms{static_cast<KvForm>((dt - KV_PAIR) >> 4), static_cast<KvForm>((dt - KV_PAIR) & 15)} : KvForms{static_cast<KvForm>(dt), static_cast<KvForm>(dt)};
}
BFUZED_KV_HD constexpr int kv_tag_of(KvForms f) {
    return f.k == f.v && f.k <= KvForm::Nvfp4 ? static_cast<int>(f.k) : KV_PAIR + 16 * static_cast<int>(f.k) + static_cast<int>(f.v);
}
// A block is 4 tokens x 2 heads: a part with the keys, then one with the values. A part is 8 rows in one form, row r = 2 x token + head a unit of kv/kv_form.hpp. A row's side stands right behind its halves.
// But halves lie on multiples of 16 bytes, so a side of 8, 4 or 2 bytes would save nothing there: in a form with such sides the eight of a part stand together behind its last row. Four numbers say all of it, and
// nobody else knows where a row or a side is:
struct KvPart {
    int row, side, next, bytes;                               // from a row's halves to those of the next one; from the part's begin to the side of row 0, and from a side to the next; the whole part, a multiple of 16
    BFUZED_KV_HD constexpr int row_at(int r) const { return r * row; }                        // bytes from the part's begin to the halves of row r
    BFUZED_KV_HD constexpr int side_at(int r) const { return side + r * next; }               // and to its side
};
BFUZED_KV_HD constexpr KvPart kv_part_of(KvForm f) {
    const int halves = 2 * kv_half_bytes(f), side = kv_side_bytes(f), bytes = 8 * (halves + side);
    return side % 16 ? KvPart{halves, 8 * halves, side, bytes} : KvPart{halves + side, halves, halves + side, bytes};
}
BFUZED_KV_HD constexpr int kv_block_bytes(int dt) { return kv_part_of(kv_pair_of(dt).k).bytes + kv_part_of(kv_pair_of(dt).v).bytes; }

// The row of keys or of values of the four caches of one form (not for a pair)
BFUZED_KV_HD constexpr int kv_row_bytes_of(int kv) { return kv == KV_NVFP4 ? 144 : (kv == KV_FP8 ? 256 : 512); }
// Compressed formats are expanded to BF16 words when staged in shared memory (exact: E2M1*E4M3 and E4M3 fit in BF16).
BFUZED_KV_HD constexpr bool kv_smem_is_bf16(int kv) { return kv != KV_FP16; }

}  // namespace bfuzed
