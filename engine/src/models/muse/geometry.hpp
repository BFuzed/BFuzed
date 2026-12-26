#pragma once
// Muse Glimmer 1.5 30B in numbers. The engine is compiled for them: nothing here is read from a file, the loader checks that a file's tensors have these shapes.
//
//   x = rms(E[token])                                                                         eps 1e-5, no weight
//   each layer:  h = rms(x) * w_in                                                            eps 1e-5
//                q = rms(Wq h) * 3.87 / sqrt(128), k = rms(Wk h) per head of 128 (no weight), v = Wv h; a window layer rotates q and k, a global layer has no positions
//                a = softmax(q k^T) v * sigmoid(Wg h)
//                x += rms(Wo a) * w_post_attn                                                 eps 1e-8
//                h = rms(x) * w_pre_mlp                                                       eps 1e-5
//                x += rms(Wdown(silu(Wgate h) * Wup h)) * w_post_mlp                          eps 1e-8
//   logits = 20 tanh(0.196... H(rms(x) * w_norm) / 20)                                        eps 1e-5
//   rms(v) = v / sqrt(mean(v^2) + eps). The four layer norms are stored without their 1: the loader adds it, so w_* here are the real factors. w_norm is stored as it is.
#include <cstddef>
#include <cstdint>

namespace bfuzed::muse {
inline constexpr int kLayers = 52, kWidth = 6656, kFfn = 19968;
inline constexpr int kHeads = 32, kKvHeads = 2, kHeadDim = 128;
inline constexpr int kQDim = kHeads * kHeadDim, kKvDim = kKvHeads * kHeadDim;         // 4096 (also the gate and the input of o), 256
inline constexpr int kVocab = 202048, kHeadRows = 202112;                             // the head's outputs are padded to a multiple of 128
inline constexpr int kWindow = 2048;                                                  // a window layer's position sees itself and the 2,047 before it
inline constexpr int kMaxContext = 1048576;
inline constexpr float kEps = 1e-5f, kEpsPost = 1e-8f;
inline constexpr float kQScale = 3.87f;
inline constexpr float kLogitScale = 0.19611613513818404f, kSoftcap = 20.0f;
inline constexpr double kRopeBase = 500000.0;

inline constexpr bool global_layer(int l) { return l % 4 == 3; }                      // 3, 7, ..., 51: 13 of them
inline constexpr int kGlobalLayers = 13, kWindowLayers = 39;

inline constexpr int kTaps = 5;                                                       // the drafter reads the residual after these layers
inline constexpr int kTapLayer[kTaps] = {1, 13, 25, 37, 49};

inline constexpr int32_t kEndOfTurn = 200008, kEndOfText = 200001, kEndOfMessage = 200007, kMaskToken = 201818;

}  // namespace bfuzed::muse
