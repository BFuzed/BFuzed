#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bfuzed {
// Standalone byte-level BPE tokenizer. Two kinds of files: a tiktoken.model (base64 token -> rank: the merges are the vocabulary itself, the lowest token id first), and a Hugging Face
// tokenizer.json (its own list of merges, in order). The expression that cuts a text into pieces before the merges is a hand-written function per expression.
class BpeTokenizer {
public:
    // Cuts bytes [b, e) of `s` into pieces, in order and without gaps.
    using SplitFn = void (*)(const std::string& s, size_t b, size_t e, std::vector<std::pair<size_t, size_t>>& out);

    bool load(const std::string& tiktoken_path, std::string& err);
    // Every added token of the file is a special token. `split` is the function of the split expression `pattern`; a file with another expression is refused.
    bool load_json(const std::string& path, const std::string& pattern, SplitFn split, const std::vector<int32_t>& end_ids, std::string& err);

    // Byte-level BPE encode of UTF-8 text.
    // allow_special=true: special-token strings in `text` become control tokens (CLI/raw prompts);
    // false: they are encoded as ordinary text (message data, anti-injection).
    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    int32_t special_id(const std::string& s) const { auto it = special_to_id_.find(s); return it == special_to_id_.end() ? -1 : it->second; }
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

private:
    struct BytesHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using ByteMap = std::unordered_map<std::string, int32_t, BytesHash, std::equal_to<>>;
    // The merges of a tokenizer.json: open addressing on the pair (left id, right id).
    struct Merge {
        uint64_t pair = kNoPair;
        uint32_t rank = 0;           // the merge's place in the list
        int32_t id = -1;             // the token it makes
    };
    static constexpr uint64_t kNoPair = ~0ull;
    static uint64_t pair_of(int32_t l, int32_t r) { return (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32) | static_cast<uint32_t>(r); }
    size_t slot_of(uint64_t pair) const { return static_cast<size_t>((pair * 0x9E3779B97F4A7C15ull) >> merge_shift_); }
    const Merge* merge_of(int32_t l, int32_t r) const {
        const uint64_t p = pair_of(l, r);
        for (size_t i = slot_of(p);; i = (i + 1) & (merges_.size() - 1)) {
            if (merges_[i].pair == p) return &merges_[i];
            if (merges_[i].pair == kNoPair) return nullptr;
        }
    }

    void index_specials();
    size_t next_special(const std::string& text, size_t from, int32_t& id, size_t& len) const;   // the first special token at or behind `from`; npos: none
    void bpe_piece(const std::string& s, size_t b, size_t e, std::vector<int32_t>& out) const;    // merges by the vocabulary (tiktoken)
    void merge_piece(const char* s, size_t n, std::vector<int32_t>& out) const;                   // merges by the list (tokenizer.json)

    std::vector<std::string> id_to_bytes_;
    ByteMap bytes_to_id_;
    ByteMap special_to_id_;
    std::unordered_map<int32_t, std::string> id_to_special_;
    std::vector<int32_t> end_ids_;
    SplitFn split_ = nullptr;
    std::vector<Merge> merges_;
    int merge_shift_ = 64;
    int32_t byte_id_[256] = {};              // the token of a single byte
    // search for special tokens in a text: which first two bytes they have, and their lengths (the longest first)
    std::vector<uint8_t> special_start_;
    std::vector<size_t> special_len_;
    char special_first_ = 0;                 // the first byte when all share it, else 0
};

}  // namespace bfuzed
