#pragma once
// The vision tower's weights as one host image: the tensors of the model pack (`model.visual.*`, BF16, stored raw) widened or
// rearranged into the forms the encoders read, at fixed byte offsets (`WeightLayout`). The CPU encoder reads the image in
// place; the CUDA encoder uploads it unchanged, so both run on the same values.
//
//   matrices   BF16 as stored (qkv, attention out, FFN up and down, the merger's two products)
//   vectors    FP32 (biases, norm weights; exact widening of the pack's BF16)
//   patch embedding  two FP32 matrices: [1152][768] with the two temporal taps summed (a still picture is two equal frames), and
//                    [1152][1536] with the taps apart (channel, frame of the pair, row, column) for a video group
//   position table   FP32 [2304][1152]
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::vision {
inline constexpr int kLayers = 27;       ///< vision_config.depth
inline constexpr int kEmbd = 1152;       ///< hidden_size
inline constexpr int kHeads = 16;        ///< num_heads (head width 72)
inline constexpr int kFfn = 4304;        ///< intermediate_size
inline constexpr int kPosRows = 2304;    ///< num_position_embeddings (a 48 x 48 table)
inline constexpr int kPosEdge = 48;
inline constexpr float kEps = 1e-6f;     ///< the tower's LayerNorm epsilon

struct LayerOffsets {
    size_t ln1w, ln1b, ln2w, ln2b, bqkv, bo, bup, bdown, wqkv, wo, wup, wdown;
};

struct WeightLayout {
    size_t wpatch, wpatch2, bpatch, pos, postw, postb, bm0, bm2, wm0, wm2;
    LayerOffsets layer[kLayers];
    size_t bytes = 0;
};

const WeightLayout& weight_layout();

/// A weight image in host memory (page-locked when `pinned`).
class WeightImage {
public:
    WeightImage() = default;
    ~WeightImage();
    WeightImage(const WeightImage&) = delete;
    WeightImage& operator=(const WeightImage&) = delete;

    /// Reads the `model.visual.*` tensors of the pack at `pack_path` and builds the image. Refuses a pack whose tensors do not
    /// match the model's vision_config (a missing tensor, a shape, dtype or codec that differs), saying which.
    bool load(const std::string& pack_path, bool pinned, std::string& err);
    const uint8_t* data() const { return data_; }
    size_t bytes() const { return bytes_; }
    bool pinned() const { return pinned_; }

    template <class T>
    const T* at(size_t offset) const { return reinterpret_cast<const T*>(data_ + offset); }

private:
    uint8_t* data_ = nullptr;
    size_t bytes_ = 0;
    bool pinned_ = false;
};

}  // namespace bfuzed::vision
