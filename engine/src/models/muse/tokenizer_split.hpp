#pragma once
// The split expression of the model's tokenizer (o200k's) as a function: what BpeTokenizer::load_json takes.
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed::muse {
extern const char kSplitPattern[];           // as tokenizer.json spells it
void split_text(const std::string& s, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out);

}  // namespace bfuzed::muse
