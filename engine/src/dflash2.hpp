#pragma once
// Geometry of the DFlash2 drafter (draft/dflash2_gpu.*).

#include <cstdint>

namespace bfuzed {
inline constexpr int kDFlashLayers = 5;
inline constexpr int kDFlashBlockSize = 8;
inline constexpr int kDFlashMaskTokenId = 248077;
inline constexpr int kDFlashHeads = 16;
inline constexpr int kDFlashKvHeads = 2;
inline constexpr int kDFlashHeadDim = 128;
inline constexpr int kDFlashInter = 6144;
inline constexpr int kDFlashWindow = 2048;
inline constexpr int kDFlashConvTaps = 2;
inline constexpr int kDFlashConvGroups = 128;  // 2048 / 16
inline constexpr int kDFlashSelectorRank = 256;
inline constexpr int kDFlashTopK = 16;

}  // namespace bfuzed
