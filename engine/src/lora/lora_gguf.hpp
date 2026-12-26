#pragma once
// llama.cpp GGUF LoRA adapters (general.type "adapter", adapter.type "lora") for the architecture "qwen4exp", read into the same in-memory
// Adapter as the other formats. Semantics follow llama.cpp (src/llama-adapter.cpp, src/llama-graph.cpp):
//   - the tensors come in pairs `<tensor>.lora_a` / `<tensor>.lora_b`; ggml dimensions are listed ne0 first (ne0 is the contiguous one);
//   - an ordinary pair adapts W with ne = {in, out}: lora_a is {in, r}, lora_b is {r, out}, delta = B @ A  (our row-major A [r, in], B [out, r]);
//   - the routed experts' pair has an expert dimension last: lora_a {in, r, 256}, lora_b {r, out, 256};
//   - the token embedding pair is flipped: lora_a is {r, vocab}, lora_b is {r, hidden}; the delta of token t is B * A[:, t], so the delta
//     matrix is [vocab, hidden] = A^T B (our B [vocab, r] is lora_a as stored, our A [r, hidden] is lora_b transposed);
//   - scale = user_scale * alpha / r with r = lora_b.ne0; adapter.lora_alpha 0 or absent means scale = user_scale;
//   - tensors whose name ends in `_norm.weight` are ignored (llama.cpp does the same; a warning names how many).
// Supported tensor types F32, F16, BF16 (everything is FP32 in memory). Anything else is refused with the tensor's exact name.
#include "lora/lora_adapter.hpp"

#include <string>

namespace bfuzed::lora {
bool load_gguf_adapter(const LoraSpec& spec, Adapter& out, std::string& err);

// The llama.cpp tensor name (without the .lora_a / .lora_b suffix, e.g. "blk.3.attn_output.weight") -> our module name. False with a message that names
// the tensor and lists what is supported.
enum class GgufLayout : uint8_t { Plain, Embedding, FusedExperts };
bool map_gguf_tensor(const std::string& name, std::string& module, GgufLayout& layout, std::string& err);

}  // namespace bfuzed::lora
