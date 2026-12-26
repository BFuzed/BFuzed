#pragma once
// How a key or a value of the KV cache is stored: the same forms for every model, keys and values each in one of their own. Host-safe; the code for the card is in kv/kv_form.cuh.
//
// A unit is 256 values: a row of one head of 256 dims, or of two heads of 128. It is two halves of 128 values, each in whole pieces of 64 bytes, and for some forms a side that belongs to both
// halves: 16 bytes, for int8 as many as its scales take. The halves lie on multiples of 16 bytes, a side on a multiple of its own size, of 16 at most. Where the sides stand (behind the halves of
// their unit, or several together, so that 8 and 4 bytes of them save what they promise) is the cache's own business: the kernels get the address of a unit's side beside that of its halves.
//   Bf16, Fp16   words
//   Fp8          E4M3 without a scale
//   Nvfp4        E2M1, the even value in the low half of a byte; side: 16 E4M3 scales, one for 16 values
//   Int8         signed bytes, -127 .. 127; side: 8 FP16 scales, one for 32 values: scale i is that of the values 32 i .. 32 i + 31. Int8x16, Int8x64, Int8x128: the same with a scale for 16, 64
//                or 128 values, so 16, 4 or 2 scales: a little more or less room, a little less or more error. As a form of the VALUES the bytes stand for turned ones: every half x of the unit goes through H x / 8 before it is
//                rounded, H the Hadamard matrix of 128 (entries +-1, x_i + x_j and x_i - x_j over the strides 1, 2, 4 .. 64 in this order, in FP32). H H = 128, so a reader turns its weighted sum
//                back with H y / 16, once for a row and head. It spreads the few large values that would make a coarse scale for the 31 beside them: the error of an attention's output falls
//                by a quarter, and by 40 % beside keys without loss. Keys have no such values and are stored as they are.
//   Int4         signed numbers of 4 bits, -7 .. 7, the even value in the low half of a byte; side: 8 E4M3 scales, one for 32 values (the largest of them / 7), scale i for the values 32 i .. 32 i + 31.
//                Int4x16, Int4x64, Int4x128: the same with 16, 4 or 2 scales, for 16, 64 or 128 values. The VALUES are stored turned like those of 8 bits, and that is what makes the form: the errors in
//                a weighted sum of turned values are as good as independent, and an attention's output is a quarter to a third closer than with NVFP4's values in as many bytes. What a code stands for
//                is exact in a BF16 and in an FP16 word.
//   Bfuzed16     BF16 without loss. A half: 128 bytes of sign (bit 7) and mantissa (bits 6 .. 0), then 64 bytes of codes, the even value in the low half of a byte. side: bytes 0 and 1 a top for
//                each half, then a list of 7 entries of two bytes, a value's place in the unit and its exponent, 0xFFFF where there is none. A code c below 15: the exponent is the half's top
//                less c. 15: it stands in the list. The top is the half's largest exponent, so a listed value is less than 2^-14 of the largest one: 0 to 2 in a unit of real keys and values.
//                One unit of a few million has more than 7 such values, because one or two very large ones draw the top away from all others. There the tops are lower: of the exponents that a
//                half has, from 15 on, its top is the one that leaves the fewest values without a code, and the largest of several; the very large values stand in the list then. If more than 7
//                are left even so (no unit of real ones yet), or if value 255 is infinite or NaN, whose entry would say that there is none, the tops are the largest exponents again, and a value that
//                finds no place in the list gets code 14 and a mantissa of zero: the writer counts it.
#include <cstdint>
#include <string>

#ifdef __CUDACC__
#define BFUZED_KV_FORM_HD __host__ __device__
#else
#define BFUZED_KV_FORM_HD
#endif

namespace bfuzed {
enum class KvForm : uint8_t { Bf16 = 0, Fp16 = 1, Fp8 = 2, Nvfp4 = 3, Int8 = 4, Bfuzed16 = 5, Int8x16 = 6, Int8x64 = 7, Int8x128 = 8, Int4 = 9, Int4x16 = 10, Int4x64 = 11,
                             Int4x128 = 12 };
inline constexpr int kKvForms = 13;
inline constexpr int kKvUnit = 256;                           // values
inline constexpr int kKvListed = 7;                           // entries in the list of a Bfuzed16 unit

// What a kernel asks about a form, four bits a form in one number: where the form is known at run time only, the answer is a shift. Written as comparisons, one for every form, the answers
// would become branches in the kernels. The columns are the forms in the order of the enumeration.
template <class... T>
constexpr uint64_t kv_packed(T... x) {
    static_assert(sizeof...(T) == kKvForms);
    uint64_t all = 0;
    int at = 0;
    ((all |= static_cast<uint64_t>(x) << at, at += 4), ...);
    return all;
}
//                                                bf16 fp16 fp8 nvfp4 int8 bfuzed16 int8-16 -64 -128 int4 int4-16 -64 -128
inline constexpr uint64_t kKvHalves  = kv_packed(    4,   4,  2,    1,   2,       3,      2,  2,   2,   1,      1,  1,   1);      // bytes of a half / 64
inline constexpr uint64_t kKvSides   = kv_packed(    0,   0,  0,    5,   5,       5,      6,  4,   3,   4,      5,  3,   2);      // n: the side has 2^(n - 1) bytes; 0: there is none
inline constexpr uint64_t kKvBytes   = kv_packed(    0,   0,  0,    0,   5,       0,      4,  6,   7,   0,      0,  0,   0);      // 8 bits a value: 2^n values share a scale (FP16)
inline constexpr uint64_t kKvNibbles = kv_packed(    0,   0,  0,    4,   0,       0,      0,  0,   0,   5,      4,  6,   7);      // 4 bits: the same (E4M3)
BFUZED_KV_FORM_HD inline constexpr int kv_answer(uint64_t numbers, KvForm f) { return static_cast<int>(numbers >> (4 * static_cast<int>(f)) & 15u); }

BFUZED_KV_FORM_HD inline constexpr int kv_half_bytes(KvForm f) { return 64 * kv_answer(kKvHalves, f); }
BFUZED_KV_FORM_HD inline constexpr int kv_side_bytes(KvForm f) { return 1 << kv_answer(kKvSides, f) >> 1; }
BFUZED_KV_FORM_HD inline constexpr int kv_unit_bytes(KvForm f) { return 2 * kv_half_bytes(f) + kv_side_bytes(f); }       // 512, 512, 256, 144, 272, 400, 288, 264, 260, 136, 144, 132, 130
// The forms of 8 bits: a scale serves 2^bits values; 0: another form. A kernel that is told the form at run time shifts by these bits: a division by kv_group costs it some 20 instructions.
BFUZED_KV_FORM_HD inline constexpr int kv_group_bits(KvForm f) { return kv_answer(kKvBytes, f); }
BFUZED_KV_FORM_HD inline constexpr int kv_group(KvForm f) { return 1 << kv_group_bits(f) & ~1; }
// The forms of 4 bits: the same
BFUZED_KV_FORM_HD inline constexpr int kv_nibble_bits(KvForm f) { return kv_answer(kKvNibbles, f); }
BFUZED_KV_FORM_HD inline constexpr bool kv_nibbles(KvForm f) { return kv_nibble_bits(f) != 0; }
BFUZED_KV_FORM_HD inline constexpr bool kv_turned(KvForm v) { return (kv_group_bits(v) | kv_nibble_bits(v)) != 0 && v != KvForm::Nvfp4; }     // values in this form are stored turned
inline constexpr float kKvTurn = 0.125f, kKvTurnBack = 0.0625f;                              // what H x is multiplied by on the way in and on the way out

struct KvForms {
    KvForm k = KvForm::Bf16, v = KvForm::Bf16;
    BFUZED_KV_FORM_HD constexpr bool operator==(const KvForms& o) const { return k == o.k && v == o.v; }
    BFUZED_KV_FORM_HD constexpr bool words() const { return k <= KvForm::Fp16 && v <= KvForm::Fp16; }                    // 16-bit words on both sides
};

// "int8": keys and values; "int8-64/int4": keys, then values. "bfuzed16/8" is bfuzed16/int8, "bfuzed8/4" int8/int4. The names are the ones of the enumeration in small letters, and int8-16, int8-64, int8-128, int4-16, int4-64, int4-128;
// int8-32 and int4-32 are int8 and int4.
bool parse_kv_forms(const std::string& text, KvForms& out);
std::string kv_forms_name(const KvForms& f);                  // the name that parses to it

}  // namespace bfuzed
