#pragma once
// The prompt path of Muse Glimmer: a prompt is read in chunks of up to some thousand consecutive positions, a chunk through all layers at once, so that the Tensor Cores bound its
// products and no longer the memory (dense/prompt_product.hpp). After it the caches hold what windows of the same tokens leave there, up to rounding, and the state of the last row
// is ready for the head.
//
//   * A row's bits depend on the tokens up to it alone: not on how the prompt was cut, nor on what was read before it from a stored cache.
//   * Calls queue their work on the stream. The host waits until the chunk before has begun, so one chunk at most is queued behind the one that runs.
//   * What lies in RAM of the model comes through its ring once a chunk (dense/ring.hpp), so the path runs on the stream of the windows, never beside them.
//   * Over several cards (Model::next) every card has a part of the path, on its stream of the windows. The rows of a chunk cross through pinned RAM behind events, so the first card
//     reads the next chunk while the later ones still compute this one. The end of a chunk is a call of its own, once other work is queued (end_chunk).
//   * A text whose vector is asked for (EnginePort::embed) is read here too, by itself and always in the same way, so that it has one vector (embed).
#include "embed_pooling.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/kv_cache.hpp"
#include "models/muse/model.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
class Window;
inline constexpr int kTapRows = kWindow + 64;                 // the end of a prompt that a drafter reads: its window, and what a first block looks back on
int prompt_piece(int64_t left, int most);                     // the next chunk of `left` rows in chunks of about the same size, at most `most` rows each

struct PromptConfig {
    int rows = 2048;                                          // the longest chunk; the ring of a window layer holds kWindow - 1 + rows cells
    int tap_rows = 0;                                         // the longest chunk that keeps the taps of its rows; it takes the room of twice as many rows. 0: no drafter
    const Window* window = nullptr;                           // over several cards: whose streams the later cards' parts use; it outlives the path
    uint8_t* lent = nullptr;                                  // on the card, bytes() of somebody who does not need them while a chunk runs (Window::lend); it outlives the path. null: memory of its own
    bool fast = false;                                        // the products of its EXL3 matrices in INT8 (dense/prompt_product.hpp): 1e-2 of their size off, not 4e-4. Lossless matrices know no such way
};

struct PromptRows {                                           // rows of a picture: they enter the residual as they are, in place of the embeddings of their tokens
    int at = 0, rows = 0;                                     // tokens at .. at + rows - 1 of the call
    const float* x = nullptr;                                 // FP32 [rows][kWidth], on the card or in RAM; pinned RAM is read when the chunk runs
};
struct PromptText {                                           // one of several texts in a chunk: rows at .. at + rows - 1 of it are the positions 0 .. rows - 1 of a conversation of its own
    int at = 0, rows = 0;
    const KvCache* kv = nullptr;                              // whose cells for them have memory
    int sum_from = 0;                                         // PromptChunk::sum_from of this text
};
struct PromptChunk {
    const int32_t* tokens = nullptr;                          // [rows], host memory, read before the call returns
    int rows = 0;
    int64_t pos0 = 0;                                         // of the first row; the cells of all rows have memory (KvCache::back)
    const PromptRows* picture = nullptr;
    int pictures = 0;
    bool taps = false;                                        // keep taps(), at most tap_rows rows
    bool last = false;                                        // compute last_row(): the last layer runs for that row only, the others need just its keys and values
    bool exact = false;                                       // the products of a path that is not `fast`
    double* sum = nullptr;                                    // on the card of the last layer, [kWidth]: gets the rows from sum_from on added, as the head would multiply them; the last layer runs for all rows
    int sum_from = 0;
    const PromptText* text = nullptr;                         // so many texts instead of rows of one conversation; then pos0 is 0, and `sum` has a place [kWidth] for each
    int texts = 0;
};

// An observer: called behind every call of a chunk, after(-1, Embed, ..) first. x: the residual of the chunk's rows; the last layer updates its last row only.
struct PromptProbe {
    enum Call { Embed, AttnProducts, Prep, Attention, Pack, OutProduct, OutResidual, Mlp, DownProduct, DownResidual, kCalls };
    virtual ~PromptProbe() = default;
    virtual void after(int layer, Call call, const float* x, int rows, cudaStream_t s) = 0;
};

class PromptPath {
public:
    ~PromptPath();
    PromptPath(const PromptPath&) = delete;
    PromptPath& operator=(const PromptPath&) = delete;

    static std::unique_ptr<PromptPath> make(std::shared_ptr<Model> m, const PromptConfig& c, std::string& err);
    static uint64_t bytes(const PromptConfig& c);             // on each card
    int chunk_rows() const { return std::max(c_.rows, c_.tap_rows); }             // the longest chunk read() cuts
    // On one card: the memory it has there, if it is its own. Between two prompts, once nothing runs, it can go; the next chunk takes it again.
    uint64_t held() const { return block_ && !c_.lent && !next_ ? bytes(c_) : 0; }
    void let_go();

    bool chunk(const PromptChunk& c, const KvCache& kv, cudaStream_t s, std::string& err);
    const float* last_row() const { return last_; }           // [kWidth] on the card: what the head multiplies for the last row of the last chunk that asked for it
    // Ends the oldest chunk under way. What the stream gets from here on runs when all cards are done with that chunk, so its caches may then go. Returns how many of its rows have their
    // taps() [rows][kTapWidth] and positions() [rows] on the (main) card now, until the next call; 0: it kept none. Every chunk is ended, in their order: on one card right behind it,
    // over several when the next chunk or window is queued; at most as many are under way as there are cards.
    int end_chunk(cudaStream_t s);
    const float* taps() const { return taps_; }
    const int32_t* positions() const { return pos_; }

    // A prompt, or the part of it from position pos0 on, cut into chunks, the taps of its end handed to the drafter (null: none). Leave out its last token (or its last few): the first
    // window takes it and gives the logits. `more`, when set, is called before every chunk with the rows queued so far; if it says no, the call returns false with an empty `err`.
    // `pictures` is read behind that call: `more` may still set the x of those the next chunk needs (prompt_pictures.hpp).
    bool read(const int32_t* tokens, int64_t n, int64_t pos0, const KvCache& kv, Drafter* drafter, cudaStream_t s, const std::function<bool(int64_t)>& more, std::string& err,
              const std::vector<PromptRows>& pictures = {});

    // The vector of a text, kWidth numbers of length 1: what the head would multiply for its last token, or the mean of that over its tokens. The text is read into `kv` from position 0 on; the cells for
    // text_rows() positions have memory and hold nothing that anybody needs. In chunks of its own and by the exact products even if the path is `fast`: a text has one vector, whatever is read before it.
    // Returns when the cards are done with it. `go_on` is asked before every chunk, with the tokens queued so far; if it says no, false with an empty `err`. `state`: the same before it gets the length 1.
    bool embed(const std::vector<int32_t>& tokens, EmbedPooling pooling, const KvCache& kv, cudaStream_t s, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err,
               std::vector<double>* state = nullptr);
    // The same for several texts that one chunk takes (their text_rows() are chunk_rows() at most in all): text i in the cells kv[i]. Each has the vector it has alone.
    bool embed(const std::vector<const std::vector<int32_t>*>& texts, EmbedPooling pooling, const std::vector<const KvCache*>& kv, cudaStream_t s, std::vector<std::vector<float>>& out, std::string& err);
    static int64_t text_rows(const std::vector<int32_t>& tokens);                 // with the begin token: every text the model has seen starts with it, so a text without one gets it
    static bool text_fits(const std::vector<int32_t>& tokens, int64_t context, std::string& err);         // of the client's tokens; for the begin token there is always a cell

private:
    PromptPath() = default;
    struct Inputs { dense::Target target[dense::kMaxTargets]; const uint16_t* at[dense::kMaxTargets] = {}; int n = 0; };
    static std::unique_ptr<PromptPath> make_part(std::shared_ptr<Model> m, const PromptConfig& c, std::string& err);
    bool hold(std::string& err);                              // block_ and what lies at its start
    bool join(PromptPath& before, std::string& err);
    void lay_out(int rows, bool taps);
    bool run(const PromptChunk& c, const KvCache& kv, cudaStream_t s, std::string& err);
    bool follow(const PromptPath& before, cudaStream_t before_s, const PromptChunk& c, const KvCache& kv, std::string& err);
    void body(const PromptChunk& c, const KvCache& kv, cudaStream_t s);
    double* sums(int texts, cudaStream_t s, std::string& err);                    // PromptChunk::sum for so many texts, zeros, on the card of the last layer
    bool take_sums(int texts, cudaStream_t s, std::vector<double>& v, std::string& err);         // once the cards are done with the chunks before it

    PromptConfig c_;
    std::shared_ptr<Model> m_;
    PromptProbe* probe_ = nullptr;
    uint8_t* block_ = nullptr;                                // c_.lent or its own
    int32_t *host_ = nullptr, *tokens_ = nullptr, *pos_ = nullptr;             // host_: tokens and positions on their way to the card, which has taken them at taken_
    cudaEvent_t taken_ = nullptr;
    float* last_ = nullptr;
    // the buffers of a chunk, laid out anew for each: [rows][...]
    float *x_ = nullptr, *y_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *gate_ = nullptr, *att_ = nullptr, *taps_ = nullptr;
    uint16_t *in_ = nullptr, *in_o_ = nullptr, *in_down_ = nullptr, *low_ = nullptr;
    uint8_t* spare_ = nullptr;                                // while the attention runs, spare_bytes_ of them
    size_t spare_bytes_ = 0;

    // Several cards. Pinned memory with the events that say on which card's stream it was filled and read again; an event belongs to the card that records it.
    struct Post { uint8_t* host = nullptr; cudaEvent_t full = nullptr, empty = nullptr; };
    static bool open(Post& p, size_t bytes, int filled_on, int read_on);
    static void close(Post& p);
    std::unique_ptr<PromptPath> next_;
    cudaStream_t s_ = nullptr;                                // of a later part
    Post rows_[2];                                            // a later part: the chunk's rows and positions from the card before it, two chunks in turn
    int turn_ = 0;
    Post final_;                                              // the first part: last_row() from the last card
    struct Under { int taps = 0; Post post; };                // a chunk under way: rows with taps; post, filled when the last card is done: the taps of all cards [tap_rows][kTapWidth], the positions
    std::vector<Under> under_;                                // the first part: one for each card, in turn. On one card the taps stay where they are
    uint32_t begun_ = 0, ended_ = 0;                          // chunks so far
    float* tap_out_ = nullptr;                                // where this card puts the taps of the chunk, or null
    double* sum_ = nullptr;                                   // the last part, once somebody asked for it: PromptChunk::sum,
    int sums_ = 0;                                            // for so many texts
};

}  // namespace bfuzed::muse
