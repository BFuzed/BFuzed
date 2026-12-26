#pragma once
// The pictures of one prompt as the engine sees them: where each one sits (a run of pad tokens), its grid, and its embedding rows.
//
// A picture (an image, or one two-frame group of a video) takes `rows` = nx * ny cells of the prompt; the prefill puts its BF16 rows in
// place of the token embeddings of those cells. Everything else of those cells (the n-gram table, the token history) uses the pad token,
// as for any token. The rotary positions follow the model's multimodal rule (kv/rope_map.hpp, media_positions below).
//
// The content hash of a picture identifies what the encoder read. Two prompts match a cache entry (the engine's prefix cache, the
// stored prefixes) only where their keys match: the key of a prompt is its token list with every picture cell replaced by an id derived
// from the picture's hash and the cell's row, so the same pad tokens of two different pictures never compare equal.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
inline constexpr int kMediaHidden = 2048;   // width of a row
inline constexpr int32_t kImagePadId = 248056;   // <|image_pad|>
inline constexpr int32_t kVideoPadId = 248057;   // <|video_pad|>

struct MediaPart {
    int start = 0;                 // first cell of the pad run
    int rows = 0;                  // merged tokens, nx * ny
    int nx = 0, ny = 0;            // grid: columns, rows
    uint64_t hash = 0;             // of everything the encoder reads (pixels and canvas)
    std::shared_ptr<const std::vector<uint16_t>> bf16;   // [rows][kMediaHidden] BF16 bits; null until resolved
};

class MediaPrompt {
public:
    // Parts in prompt order, non-overlapping.
    std::vector<MediaPart> parts;
    // Encodes the rows of parts[i] on the engine thread (the encoder runs on the engine's GPU); null when the rows are already set.
    std::function<bool(int part, std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err)> resolve;
    // A model whose encoder writes FP32 rows of its own width (`resolve` is then null): the rows of these parts to these addresses, in the host's memory or the card's, complete when the call
    // returns. Engine thread; several pictures asked for together share the encoder's pass.
    std::function<bool(const std::vector<int>& parts, const std::vector<float*>& out, std::string& err)> encode;
    // Runs once after the last resolve of a prefill (also after a failed one): the encoder gives its device memory back.
    std::function<void()> finish;

    // The parts agree with `tokens`: each part's run is made of `pad_ids`, the runs do not overlap, no run ends the prompt.
    bool check(const std::vector<int32_t>& tokens, const std::vector<int32_t>& pad_ids, std::string& err) const;
    // The cache key of `tokens` (see above). Every id of a picture cell is negative, so it never equals a token id.
    std::vector<int32_t> key(const std::vector<int32_t>& tokens) const;
    // Resolves the rows of every part that reaches past `from` (the cells below it are in the cache already).
    bool resolve_from(int from, std::string& err);
    // The BF16 row of the picture cell `cell`, or null when `cell` is outside every part (or its rows are unresolved).
    const uint16_t* row(int cell) const;
    // Whether `cell` lies in a part (its rows may be unresolved).
    bool in_part(int cell) const;
    // Rotary positions (t, h, w) of the first `n` cells of the prompt: pos = [n][3]. `off` is the shift of the cells after them
    // (cell c >= n rotates by c + off).
    void positions(int n, std::vector<int32_t>& pos, int& off) const;
};

}  // namespace bfuzed
