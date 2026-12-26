#pragma once
// The vision encoder on the CPU (AVX2 + FMA): 27 transformer blocks and the 2x2 merger, with one fixed arithmetic order per value
// so the rows do not depend on the thread count.
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "preprocess.hpp"
#include "weights.hpp"

namespace bfuzed::vision {
/// Receives named intermediate tensors: "embed", "layer_out.<l>", "post_ln", "out".
using TapFn = std::function<void(const std::string& name, const float* data, size_t n)>;

class CpuEncoder {
public:
    /// `w` must outlive the encoder. `threads` <= 0 means all hardware threads.
    bool init(const WeightImage& w, int threads, std::string& err);

    /// `patches`: [n][768] (an image) or [n][1536] (a video group) in merge order, n = (canvas.w / 16) * (canvas.h / 16).
    /// `out`: [n / 4][2048] float32 (the caller rounds them to bf16). False for an uninitialised encoder or inconsistent sizes.
    bool encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap = {});

private:
    const WeightImage* w_ = nullptr;
    int threads_ = 1;
};

}  // namespace bfuzed::vision
