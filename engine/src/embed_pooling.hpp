#pragma once
// How the final hidden states of an input are reduced to one embedding vector.
#include <string>

namespace bfuzed {
enum class EmbedPooling { Last, Mean };

}  // namespace bfuzed
