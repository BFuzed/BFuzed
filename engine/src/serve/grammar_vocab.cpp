// grammar_vocab.cpp - see grammar_vocab.hpp.
#include "serve/grammar_vocab.hpp"

#include <memory>
#include <utility>

namespace bfuzed::grammar {
namespace {
// The added tokens whose text is part of the output the grammar describes.
bool is_text_tag(const std::string& piece) { return piece == "<tool_call>" || piece == "</tool_call>"; }

}  // namespace

bool vocab_from_tokenizer(const bfuzed::BpeTokenizer& tok, size_t n_vocab, const std::vector<int32_t>& end_ids,
                          PackVocab& out, std::string& err) {
    if (n_vocab == 0) {
        err = "vocabulary: size is zero";
        return false;
    }
    for (int32_t e : end_ids) {
        if (e < 0 || (size_t) e >= n_vocab) {
            err = "vocabulary: end token " + std::to_string(e) + " is outside the vocabulary";
            return false;
        }
    }
    std::vector<std::string> bytes(n_vocab);
    for (size_t id = 0; id < n_vocab; ++id) {
        std::string piece = tok.decode_token((int32_t) id);
        if (piece.empty()) continue;
        if (tok.special_id(piece) == (int32_t) id && !is_text_tag(piece)) continue;   // a control token is not text
        bytes[id] = std::move(piece);
    }
    out.think_open = tok.special_id("<think>");
    out.think_close = tok.special_id("</think>");
    out.vocab = std::make_shared<const Vocab>(std::move(bytes), end_ids);
    return true;
}

}  // namespace bfuzed::grammar
