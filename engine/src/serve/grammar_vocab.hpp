// grammar_vocab.hpp - the grammar library's vocabulary built from the engine's tokenizer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "grammar/guard.hpp"
#include "tokenizer.hpp"

namespace bfuzed::grammar {
/// Builds the byte trie of ids 0..n_vocab-1 from tok.decode_token. An id without a piece, and every control token,
/// has empty bytes, so a grammar never allows it; the exceptions are the tool-call tags, which are text the tool-call
/// grammar spells out. `end_ids` finish generation and are allowed exactly when the grammar can end. think_open /
/// think_close are the ids of "<think>" / "</think>" (-1 when the tokenizer has none). A plain function: it takes a
/// few hundred milliseconds, so the caller builds it once (std::call_once) when the first grammar request arrives.
bool vocab_from_tokenizer(const bfuzed::BpeTokenizer& tok, size_t n_vocab, const std::vector<int32_t>& end_ids,
                          PackVocab& out, std::string& err);

}  // namespace bfuzed::grammar
