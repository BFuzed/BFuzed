// The accept / sample kernels at 64 rows: runtime/accept_sample.cu compiled once more (runtime_wide.hpp).
#include "models/muse/runtime_wide.hpp"

#define BFUZED_SIZES_MUSE_WIDE
#define bfuzed bfuzed::muse::rt64
#include "runtime/accept_sample.cu"

namespace bfuzed {
muse::StateParts state_parts(const SamplingParams& sp) {
    const AccParams p = acc_params(sp);
    const auto whole = [](size_t n) { return static_cast<uint32_t>((n + 15) / 16 * 16); };
    muse::StateParts r;
    r.part[0] = {0, whole(sizeof(AcceptStateHdr))};
    if (p.penalties) r.part[1] = {static_cast<uint32_t>(kSeenOff), whole(size_t(kVocabSize) * sizeof(uint32_t))};
    if (p.pen_n > 0) r.part[2] = {static_cast<uint32_t>(acc_ring_offset(sp, p)), whole(size_t(p.pen_n) * sizeof(uint32_t))};
    return r;
}
}  // namespace bfuzed
#undef bfuzed
#undef BFUZED_SIZES_MUSE_WIDE

namespace bfuzed::muse {
StateParts accept_state_parts(const SamplingParams& sp) { return rt64::state_parts(sp); }
}  // namespace bfuzed::muse
