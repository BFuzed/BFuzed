#pragma once
// The prompt's attention over a tiered cache whose keys and values are each in a form of their own (every tag but fp16's; kv/kv_dtype.hpp). pf_attention.cu calls it when the block lists of the
// groups are merged in a.union_ws.
#include "pf_attention.hpp"

namespace bfuzed {
namespace pf {
// some_in_ram: pages of the cache may lie in RAM. Returns the rounds in which the chunk's rows were made ready (1: all at once).
int launch_attention_pair(const KvView& kv, bool some_in_ram, int layer, const AttnArgs& a, cudaStream_t stream);

}  // namespace pf
}  // namespace bfuzed
