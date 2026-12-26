// Page geometry of the paged KV cache (kv/paged_kv.hpp).
#include "kv/paged_kv.hpp"

namespace bfuzed {
namespace {
// K and V rows of both KV heads + the token's share of the pooled indexer keys (128 floats per 4 tokens)
uint64_t layer_bytes_per_token(int dtype) {
    return static_cast<uint64_t>(kv_block_bytes(dtype) / kKvBlockTokens) + 128;
}
}  // namespace

int kv_tokens_per_page(int dtype, uint64_t page_bytes, int n_layers) {
    return static_cast<int>(page_bytes / (static_cast<uint64_t>(n_layers) * layer_bytes_per_token(dtype))) & ~3;
}

}  // namespace bfuzed
