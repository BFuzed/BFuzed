// The prompt path of Muse Glimmer (models/muse/prompt.hpp).
#include "models/muse/prompt.hpp"

#include "dense/on_card.hpp"
#include "dense/product.hpp"
#include "dense/prompt_product.hpp"
#include "models/muse/chat_prompt.hpp"
#include "models/muse/step_kernels.hpp"
#include "models/muse/window.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace bfuzed::muse {
namespace {
// Buffers of a chunk, bytes a row. The residual lives through all layers; everything else shares one place, each buffer from the kernel that writes it to the last one that reads it:
//   inputs of q, k, v, gate [4]  0 .. 53248 | q 53248, gate, k, v .. 88064             the attention's products and what they give
//   0 .. 53248 lent to the attention | att 88064 .. 104448                             the attention's rows,
//   input of o 53248 .. 61440 | y 79872 .. 106496                                      then o
//   inputs of gate and up [2] 0 .. 26624 | input of down .. 66560 | low .. 106496      the MLP, then y again
constexpr size_t kInput = kWidth * 2, kX = kWidth * 4, kQ = kQDim * 4, kKv = kKvDim * 4, kWide = kFfn * 2;
constexpr size_t kAtQ = 4 * kInput, kAtAtt = kAtQ + 2 * kQ + 2 * kKv, kAtDown = 2 * kInput, kAtLow = kAtDown + kWide, kShared = kAtLow + kWide, kAtY = kShared - kX;
constexpr size_t kRowBytes = kX + kShared, kTapBytes = kTapWidth * 4;
static_assert(kAtAtt + kQ <= kShared && kAtY >= kAtDown + kWide && kAtY >= kAtQ + kQDim * 2);

size_t rows_bytes(const PromptConfig& c) { return std::max(static_cast<size_t>(c.rows) * kRowBytes, static_cast<size_t>(c.tap_rows) * (kRowBytes + kTapBytes)); }
size_t longest(const PromptConfig& c) { return static_cast<size_t>(std::max(c.rows, c.tap_rows)); }
size_t small_bytes(const PromptConfig& c) { return kX + (longest(c) * 8 + 255) / 256 * 256; }
constexpr int kShort = 512;                                   // a prompt with fewer rows before its tapped end keeps the taps of all

}  // namespace

int prompt_piece(int64_t left, int most) {
    most = attn_prompt_rows(most);
    const int64_t pieces = (left + most - 1) / most;
    return static_cast<int>(std::min<int64_t>((left / pieces + 128) / 128 * 128, std::min<int64_t>(left, most)));
}

uint64_t PromptPath::bytes(const PromptConfig& c) { return small_bytes(c) + rows_bytes(c); }

std::unique_ptr<PromptPath> PromptPath::make(std::shared_ptr<Model> m, const PromptConfig& c, std::string& err) {
    if (m->next() && !c.window) { err = "a prompt path over several cards needs the window beside it"; return nullptr; }
    std::unique_ptr<PromptPath> main, *at = &main;
    PromptPath* before = nullptr;
    for (; m; m = m->next(), at = &before->next_) {
        if (!(*at = make_part(m, c, err)) || (before && !(*at)->join(*before, err))) return nullptr;
        before = at->get();
    }
    const int here = main->m_->device(), end = before->m_->device();
    main->under_.resize(main->m_->stages().size());
    bool ok = !main->next_ || open(main->final_, kX, end, here);
    for (Under& u : main->under_) ok = ok && (!main->next_ || open(u.post, std::max<size_t>(1, static_cast<size_t>(c.tap_rows) * (kTapBytes + 4)), end, here));
    if (!ok) { err = "no pinned RAM for a prompt over several cards"; return nullptr; }
    return main;
}

bool PromptPath::open(Post& p, size_t bytes, int filled_on, int read_on) {
    bool ok = cudaHostAlloc(&p.host, bytes, cudaHostAllocPortable) == cudaSuccess;
    if (ok) std::memset(p.host, 0, bytes);
    for (auto [e, card] : {std::pair{&p.full, filled_on}, std::pair{&p.empty, read_on}}) {
        const dense::OnCard on(card);
        ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) cudaGetLastError();
    return ok;
}
void PromptPath::close(Post& p) {
    if (p.full) cudaEventDestroy(p.full);
    if (p.empty) cudaEventDestroy(p.empty);
    if (p.host) cudaFreeHost(p.host);
}

// A later part takes the rows of the part before it.
bool PromptPath::join(PromptPath& before, std::string& err) {
    s_ = c_.window->stream_on(m_->device());
    for (Post& p : rows_)
        if (!open(p, longest(c_) * (kX + 4), before.m_->device(), m_->device())) { err = "no pinned RAM for a prompt over several cards"; return false; }
    return true;
}

std::unique_ptr<PromptPath> PromptPath::make_part(std::shared_ptr<Model> m, const PromptConfig& c, std::string& err) {
    const dense::OnCard on(m->device());
    std::unique_ptr<PromptPath> p(new PromptPath);
    p->c_ = c;
    p->m_ = std::move(m);
    p->block_ = c.lent;
    if (!p->hold(err)) return nullptr;
    if (cudaMallocHost(&p->host_, longest(c) * 8) != cudaSuccess || cudaEventCreateWithFlags(&p->taken_, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
        cudaGetLastError();
        err = "no memory for the tokens of a prompt";
        return nullptr;
    }
    return p;
}

bool PromptPath::hold(std::string& err) {
    if (!block_ && cudaMalloc(&block_, bytes(c_)) != cudaSuccess) {
        cudaGetLastError();
        block_ = nullptr;
        err = "no VRAM for the buffers of a prompt";
        return false;
    }
    last_ = reinterpret_cast<float*>(block_);
    tokens_ = reinterpret_cast<int32_t*>(block_ + kX);
    pos_ = tokens_ + longest(c_);
    return true;
}

void PromptPath::let_go() {
    if (!held()) return;
    const dense::OnCard on(m_->device());
    cudaFree(std::exchange(block_, nullptr));
}

PromptPath::~PromptPath() {
    if (next_) {                                              // the parts share pinned memory: every card is done before any of it goes
        for (const PromptPath* p = this; p; p = p->next_.get()) {
            const dense::OnCard on(p->m_->device());
            cudaDeviceSynchronize();
        }
        next_.reset();
    }
    const dense::OnCard on(m_ ? m_->device() : 0);
    if (taken_) cudaEventSynchronize(taken_), cudaEventDestroy(taken_);
    if (host_) cudaFreeHost(host_);
    if (sum_) cudaFree(sum_);
    if (block_ && !c_.lent) cudaFree(block_);                 // waits for the card
    for (Post* p : {&rows_[0], &rows_[1], &final_}) close(*p);
    for (Under& u : under_) close(u.post);
}

void PromptPath::lay_out(int rows, bool taps) {
    uint8_t* const x = block_ + small_bytes(c_);
    const size_t n = static_cast<size_t>(rows);
    const auto at = [&](auto*& p, size_t offset) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(x + n * (kX + offset)); };
    x_ = reinterpret_cast<float*>(x);
    at(in_, 0);
    at(q_, kAtQ);
    at(gate_, kAtQ + kQ);
    at(k_, kAtQ + 2 * kQ);
    at(v_, kAtQ + 2 * kQ + kKv);
    at(att_, kAtAtt);
    at(in_o_, kAtQ);
    at(in_down_, kAtDown);
    at(low_, kAtLow);
    at(y_, kAtY);
    at(taps_, kShared);
    // what the attention may open cells in: the place of its products' inputs, or, for a short chunk, what this memory has behind its rows
    const size_t used = n * (kX + kShared + (taps ? kTapBytes : 0)), left = rows_bytes(c_) - used;
    spare_ = left > n * kAtQ ? x + used : x + n * kX;
    spare_bytes_ = std::max(left, n * kAtQ);
    if (!taps) taps_ = nullptr;
}

bool PromptPath::chunk(const PromptChunk& c, const KvCache& kv, cudaStream_t s, std::string& err) {
    const int most = c.taps ? c_.tap_rows : c_.rows;
    if (c.rows < 1 || c.rows > most || kv.layer(0).cells < kWindow - 1 + c.rows) {
        err = "a prompt chunk of " + std::to_string(c.rows) + " rows: this path takes " + std::to_string(most) + ", the caches " + std::to_string(kv.layer(0).cells - kWindow + 1);
        return false;
    }
    if (begun_ - ended_ == under_.size()) { err = "a prompt chunk, while the ones before it were not ended"; return false; }
    if (!block_ && !hold(err)) return false;
    Under& u = under_[begun_++ % under_.size()];
    u.taps = c.taps ? c.rows : 0;
    const bool meet = next_ && c.taps;                        // the taps of all cards meet in u.post
    for (PromptPath* p = this; p; p = p->next_.get()) {
        p->tap_out_ = meet ? reinterpret_cast<float*>(u.post.host) : nullptr;
        const dense::OnCard on(p->m_->device());
        if (meet) cudaStreamWaitEvent(p == this ? s : p->s_, u.post.empty, 0);
    }
    lay_out(c.rows, c.taps);
    cudaEventSynchronize(taken_);                             // the staging memory is free
    int32_t* const host_pos = host_ + (pos_ - tokens_);
    const size_t ints = static_cast<size_t>(c.rows) * 4;
    std::copy_n(c.tokens, c.rows, host_);
    for (int i = 0; i < c.rows; ++i) host_pos[i] = static_cast<int32_t>(c.pos0 + i);
    for (int t = 0; t < c.texts; ++t)
        for (int r = 0; r < c.text[t].rows; ++r) host_pos[c.text[t].at + r] = r;
    cudaMemcpyAsync(tokens_, host_, ints, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(pos_, host_pos, ints, cudaMemcpyHostToDevice, s);
    cudaEventRecord(taken_, s);
    if (meet) cudaMemcpyAsync(u.post.host + static_cast<size_t>(c_.tap_rows) * kTapBytes, pos_, ints, cudaMemcpyDeviceToHost, s);
    bool ok = run(c, kv, s, err);
    PromptPath* end = this;
    for (; ok && end->next_; end = end->next_.get()) ok = end->next_->follow(*end, end == this ? s : end->s_, c, kv, err);
    if (!ok) --begun_;                                        // there is nothing to end
    if (!ok || end == this) return ok;
    {
        const dense::OnCard on(end->m_->device());
        cudaEventRecord(u.post.full, end->s_);                // its rows came behind all that the cards before it do for this chunk
        if (c.last) {
            cudaStreamWaitEvent(end->s_, final_.empty, 0);
            cudaMemcpyAsync(final_.host, end->last_, kX, cudaMemcpyDeviceToHost, end->s_);
            cudaEventRecord(final_.full, end->s_);
        }
        cudaStreamQuery(end->s_);                             // Windows: hands the queued work to the card now
    }
    if (c.last) {
        cudaStreamWaitEvent(s, final_.full, 0);
        cudaMemcpyAsync(last_, final_.host, kX, cudaMemcpyHostToDevice, s);
        cudaEventRecord(final_.empty, s);
    }
    return true;
}

int PromptPath::end_chunk(cudaStream_t s) {
    if (begun_ == ended_) return 0;
    const Under& u = under_[ended_++ % under_.size()];
    if (next_) cudaStreamWaitEvent(s, u.post.full, 0);        // an event, no waiting kernel: a chunk may take longer than those are allowed to
    if (next_ && u.taps) {
        const size_t rows = static_cast<size_t>(u.taps);
        lay_out(u.taps, true);
        cudaMemcpyAsync(taps_, u.post.host, rows * kTapBytes, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(pos_, u.post.host + static_cast<size_t>(c_.tap_rows) * kTapBytes, rows * 4, cudaMemcpyHostToDevice, s);
        cudaEventRecord(u.post.empty, s);
    }
    return u.taps;
}

bool PromptPath::run(const PromptChunk& c, const KvCache& kv, cudaStream_t s, std::string& err) {
    try {
        body(c, kv, s);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    for (int j = 0; j < kTaps && tap_out_ && taps_; ++j)
        if (kTapLayer[j] >= m_->first() && kTapLayer[j] < m_->last())
            cudaMemcpy2DAsync(tap_out_ + static_cast<int64_t>(j) * kWidth, kTapBytes, taps_ + static_cast<int64_t>(j) * kWidth, kTapBytes, kX, static_cast<size_t>(c.rows), cudaMemcpyDeviceToHost, s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess && e != cudaErrorNotReady) {
        err = std::string("the card, in a prompt: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The chunk on a later card: its rows and their positions from the card before it, then the layers here.
bool PromptPath::follow(const PromptPath& before, cudaStream_t before_s, const PromptChunk& c, const KvCache& kv, std::string& err) {
    Post& p = rows_[turn_ ^= 1];
    const size_t rows = static_cast<size_t>(c.rows) * kX, at = longest(c_) * kX, pos = static_cast<size_t>(c.rows) * 4;
    {
        const dense::OnCard on(before.m_->device());
        cudaStreamWaitEvent(before_s, p.empty, 0);
        cudaMemcpyAsync(p.host, before.x_, rows, cudaMemcpyDeviceToHost, before_s);
        cudaMemcpyAsync(p.host + at, before.pos_, pos, cudaMemcpyDeviceToHost, before_s);
        cudaEventRecord(p.full, before_s);
        cudaStreamQuery(before_s);                            // Windows: hands the queued work to the card now, the other one waits for it
    }
    const dense::OnCard on(m_->device());
    lay_out(c.rows, c.taps);
    cudaStreamWaitEvent(s_, p.full, 0);
    cudaMemcpyAsync(x_, p.host, rows, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(pos_, p.host + at, pos, cudaMemcpyHostToDevice, s_);
    cudaEventRecord(p.empty, s_);
    return run(c, kv, s_, err);
}

// Every buffer is indexed by the row of the chunk, also where a call takes one row only.
void PromptPath::body(const PromptChunk& c, const KvCache& kv, cudaStream_t s) {
    const Model& m = *m_;
    dense::Ring& ring = m_->ring();
    const int n = c.rows;
    const bool fast = c_.fast && !c.exact;
    const PromptText whole{0, n, &kv, c.sum_from};
    const std::span<const PromptText> texts(c.texts ? c.text : &whole, static_cast<size_t>(std::max(1, c.texts)));                // the products do not care whose rows they are, the attention does
    const auto inputs = [&](std::initializer_list<const dense::Matrix*> w) {   // one input for all lossless matrices, one for each compressed one
        Inputs r;
        const uint16_t* plain = nullptr;
        int i = 0;
        for (const dense::Matrix* a : w) {
            const bool planes = a->codec == dense::Codec::Planes;
            if (!planes || !plain) {
                uint16_t* const at = in_ + static_cast<size_t>(r.n) * n * kWidth;
                r.target[r.n++] = dense::prompt_target(*a, at, fast);
                r.at[i++] = at;
                if (planes) plain = at;
            } else r.at[i++] = plain;
        }
        return r;
    };
    const auto attn_inputs = [&](const Layer& w) { return inputs({&w.q, &w.k, &w.v, &w.gate}); };
    // rows r0 .. r0 + rows - 1 of a product's input and its result
    const auto term = [&](const dense::Matrix& w, const uint16_t* x, float* y, int r0) {
        return dense::PromptTerm{&w, x + static_cast<size_t>(r0) * w.cols, y ? y + static_cast<size_t>(r0) * w.rows : nullptr, static_cast<int64_t>(w.rows), dense::prompt_form(w, fast)};
    };
    float* const xn = c.sum ? reinterpret_cast<float*>(in_) : last_;              // behind the last layer nobody needs the products' inputs
    // the residual after a product (y null: none), and the inputs of the next ones (w_next null: none); `after`: the layer that is complete with it, or -1
    const auto next = [&](const Inputs& in, const float* y, const float* w_post, const float* w_next, int r0, int rows, int after) {
        dense::Residual r;
        r.x = x_ + static_cast<size_t>(r0) * kWidth;
        r.y = y ? y + static_cast<size_t>(r0) * kWidth : nullptr;
        r.w_post = w_post;
        r.eps_post = kEpsPost;
        r.w_next = w_next;
        r.eps_next = kEps;
        for (; r.n < in.n; ++r.n) {
            r.target[r.n] = in.target[r.n];
            r.target[r.n].operand = static_cast<uint16_t*>(in.target[r.n].operand) + static_cast<size_t>(r0) * kWidth;
        }
        for (int j = 0; j < kTaps && taps_; ++j)
            if (kTapLayer[j] == after) r.copy = taps_ + static_cast<int64_t>(j) * kWidth, r.copy_stride = kTapWidth;
        if (w_next && w_next == m.norm()) r.xn = xn;
        dense::residual(r, rows, kWidth, s);
    };
    const auto probe = [&](int layer, PromptProbe::Call call) { if (probe_) probe_->after(layer, call, x_, n, s); };

    ring.prime(s);
    if (m.first() == 0) {                                     // a later card has the rows already
        dense::embed_rows(m.embedding(), tokens_, n, kWidth, kEps, true, x_, s);
        for (int i = 0; i < c.pictures; ++i)
            cudaMemcpyAsync(x_ + static_cast<size_t>(c.picture[i].at) * kWidth, c.picture[i].x, static_cast<size_t>(c.picture[i].rows) * kX, cudaMemcpyDefault, s);
    }
    Inputs in = attn_inputs(m.layer(m.first()));
    next(in, nullptr, nullptr, m.layer(m.first()).w_in, 0, n, -1);
    if (m.first() == 0) probe(-1, PromptProbe::Embed);

    for (int l = m.first(); l < m.last(); ++l) {
        const Layer& w = m.layer(l);
        const bool end = l + 1 == m.layers(), here = l + 1 < m.last(), global = global_layer(l);   // end: of the model; here: the next layer is on this card
        const bool all = !end || c.sum;                       // else what the last layer makes of the other rows is read by nobody: they leave their keys and values
        const int r0 = all ? 0 : n - 1, rows = all ? n : c.last ? 1 : 0;

        int step = step_of(l, kStepAttn);
        ring.acquire(step, s);
        const dense::PromptTerm attn[4] = {term(w.k, in.at[1], k_, 0), term(w.v, in.at[2], v_, 0), term(w.q, in.at[0], q_, r0), term(w.gate, in.at[3], gate_, r0)};
        if (rows == n) dense::prompt_products(attn, 4, n, s);
        else {
            dense::prompt_products(attn, 2, n, s);
            dense::prompt_products(attn + 2, 2, rows, s);
        }
        ring.release(step, s);
        probe(l, PromptProbe::AttnProducts);
        for (const PromptText& t : texts) {
            const size_t at = static_cast<size_t>(t.at);
            AttnPrep p;
            p.q = q_ + at * kQDim, p.k = k_ + at * kKvDim, p.v = v_ + at * kKvDim;
            p.pos = pos_ + at;
            p.global = global;
            p.rope = m.rope();
            p.q_out = q_ + at * kQDim;
            p.kv.kv = t.kv->layer(l);
            p.dropped = m.dropped();
            attn_prep(p, t.rows, s);
        }
        probe(l, PromptProbe::Prep);
        if (rows) {
            for (const PromptText& t : texts) {
                const int from = std::max(t.at, r0);
                AttnPrompt a;
                a.q = q_ + static_cast<size_t>(from) * kQDim;
                a.gate = gate_ + static_cast<size_t>(from) * kQDim;
                a.pos0 = c.pos0 + from - t.at;
                a.global = global;
                a.kv = t.kv->layer(l);
                a.out = att_ + static_cast<size_t>(from) * kQDim;
                a.scratch = spare_, a.scratch_bytes = spare_bytes_;
                if (!attn_prompt(a, t.at + t.rows - from, s)) throw std::runtime_error("the attention of a prompt: the caches have no tensor map, or there is no room to open their cells");
            }
            probe(l, PromptProbe::Attention);
            const dense::Target to = dense::prompt_target(w.o, in_o_ + static_cast<size_t>(r0) * kQDim, fast);
            dense::pack(att_ + static_cast<size_t>(r0) * kQDim, kQDim, rows, kQDim, &to, 1, s);
        }
        probe(l, PromptProbe::Pack);

        step = step_of(l, kStepOut);
        ring.acquire(step, s);
        const dense::PromptTerm o = term(w.o, in_o_, y_, r0);
        dense::prompt_products(&o, 1, rows, s);
        ring.release(step, s);
        probe(l, PromptProbe::OutProduct);
        in = inputs({&w.mlp_gate, &w.mlp_up});
        if (rows) next(in, y_, w.w_post_attn, w.w_pre_mlp, r0, rows, -1);
        probe(l, PromptProbe::OutResidual);

        step = step_of(l, kStepMlp);
        ring.acquire(step, s);
        const dense::Target to = dense::prompt_target(w.mlp_down, in_down_ + static_cast<size_t>(r0) * kFfn, fast);
        dense::prompt_swiglu(term(w.mlp_gate, in.at[0], nullptr, r0), term(w.mlp_up, in.at[1], nullptr, r0), to, low_ + static_cast<size_t>(r0) * kFfn, rows, s);
        ring.release(step, s);
        probe(l, PromptProbe::Mlp);

        step = step_of(l, kStepDown);
        ring.acquire(step, s);
        const dense::PromptTerm down = term(w.mlp_down, in_down_, y_, r0);
        dense::prompt_products(&down, 1, rows, s);
        ring.release(step, s);
        probe(l, PromptProbe::DownProduct);
        in = here ? attn_inputs(m.layer(l + 1)) : Inputs{};
        if (rows) next(in, y_, w.w_post_mlp, here ? m.layer(l + 1).w_in : m.norm(), r0, rows, l);   // a card in the middle has no norm: the residual alone goes on
        for (size_t i = 0; end && c.sum && i < texts.size(); ++i)
            launch_sum_rows(xn + static_cast<int64_t>(texts[i].at + texts[i].sum_from) * kWidth, texts[i].rows - texts[i].sum_from, kWidth, c.sum + i * kWidth, s);
        probe(l, PromptProbe::DownResidual);
    }
    for (int step = kHeadStep; step < kSteps; ++step) ring.acquire(step, s), ring.release(step, s);       // the head is not read here, but every copy the ring starts is waited for
}

bool PromptPath::read(const int32_t* tokens, int64_t n, int64_t pos0, const KvCache& kv, Drafter* drafter, cudaStream_t s, const std::function<bool(int64_t)>& more, std::string& err,
                      const std::vector<PromptRows>& pictures) {
    int64_t tapped = drafter ? std::max<int64_t>(0, n - kTapRows) : n;         // the first row a drafter reads
    if (tapped < kShort && drafter) tapped = 0;                                // no short chunk before it
    const auto end = [&](uint32_t left) {                                      // all chunks but the last `left`; their taps go to the drafter
        while (begun_ - ended_ > left) {
            const int rows = end_chunk(s);
            for (int r = 0; r < rows; r += dense::kMaxRows) drafter->append(taps_ + static_cast<int64_t>(r) * kTapWidth, pos_ + r, std::min(dense::kMaxRows, rows - r), s);
        }
    };
    for (int64_t done = 0; done < n;) {
        if (more && !more(done)) { end(0); err.clear(); return false; }
        PromptChunk c;
        c.taps = done >= tapped;
        c.rows = c.taps ? prompt_piece(n - done, c_.tap_rows) : prompt_piece(tapped - done, c_.rows);
        c.tokens = tokens + done;
        c.pos0 = pos0 + done;
        std::vector<PromptRows> here;                                          // of the pictures, what lies in this chunk
        for (const PromptRows& p : pictures) {
            const int64_t from = std::max<int64_t>(p.at, done), to = std::min<int64_t>(int64_t{p.at} + p.rows, done + c.rows);
            if (from < to) here.push_back({static_cast<int>(from - done), static_cast<int>(to - from), p.x + (from - p.at) * kWidth});
        }
        c.picture = here.data();
        c.pictures = static_cast<int>(here.size());
        if (!chunk(c, kv, s, err)) {
            while (begun_ != ended_) end_chunk(s);                             // those still under way: the next prompt begins with none
            return false;
        }
        end(static_cast<uint32_t>(under_.size()) - 1);                         // over several cards this card has the next chunk first, then waits for the others
        done += c.rows;
    }
    end(0);
    return true;
}

bool PromptPath::text_fits(const std::vector<int32_t>& tokens, int64_t context, std::string& err) {
    const int64_t n = static_cast<int64_t>(tokens.size());
    if (n < 1 || n > context) { err = "the text has " + console::grouped(n) + " tokens, the context " + console::grouped(context) + ". Start with a larger --ctx-size."; return false; }
    for (const int32_t t : tokens)
        if (t < 0 || t >= kVocab) { err = "token " + std::to_string(t) + " is not in the vocabulary"; return false; }
    return true;
}

int64_t PromptPath::text_rows(const std::vector<int32_t>& tokens) { return static_cast<int64_t>(tokens.size()) + (tokens.empty() || tokens[0] != kBeginOfText); }

namespace {
void read_text(const std::vector<int32_t>& tokens, std::vector<int32_t>& to) {   // as the model reads it
    if (PromptPath::text_rows(tokens) > static_cast<int64_t>(tokens.size())) to.push_back(kBeginOfText);
    to.insert(to.end(), tokens.begin(), tokens.end());
}

bool unit_length(const double* v, std::vector<float>& out, std::string& err) {
    double size = 0;
    for (int i = 0; i < kWidth; ++i) size += v[i] * v[i];
    if (!(size > 0) || !std::isfinite(size)) { err = "this text has no vector: its numbers are not finite"; return false; }
    out.resize(kWidth);
    for (int i = 0; i < kWidth; ++i) out[static_cast<size_t>(i)] = static_cast<float>(v[i] / std::sqrt(size));
    return true;
}

}  // namespace

double* PromptPath::sums(int texts, cudaStream_t s, std::string& err) {
    PromptPath* last = this;
    while (last->next_) last = last->next_.get();
    const dense::OnCard on(last->m_->device());
    const size_t bytes = static_cast<size_t>(texts) * kWidth * sizeof(double);
    if (texts > last->sums_) {
        if (last->sum_) cudaFree(std::exchange(last->sum_, nullptr));
        last->sums_ = 0;
        if (cudaMalloc(&last->sum_, bytes) != cudaSuccess) {
            cudaGetLastError();
            last->sum_ = nullptr;
            err = "no VRAM for the vector of a text";
            return nullptr;
        }
        last->sums_ = texts;
    }
    cudaMemsetAsync(last->sum_, 0, bytes, last == this ? s : last->s_);
    return last->sum_;
}

bool PromptPath::take_sums(int texts, cudaStream_t s, std::vector<double>& v, std::string& err) {
    PromptPath* last = this;
    while (last->next_) last = last->next_.get();
    v.resize(static_cast<size_t>(texts) * kWidth);
    const cudaStream_t last_s = last == this ? s : last->s_;
    cudaError_t e = cudaSuccess;
    {
        const dense::OnCard on(last->m_->device());
        e = cudaMemcpyAsync(v.data(), last->sum_, v.size() * sizeof(double), cudaMemcpyDeviceToHost, last_s);
        if (const cudaError_t x = cudaStreamSynchronize(last_s); e == cudaSuccess) e = x;
    }
    const dense::OnCard on(m_->device());
    if (const cudaError_t x = cudaStreamSynchronize(s); e == cudaSuccess) e = x;
    if (e != cudaSuccess) err = std::string("the card, in a text: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

bool PromptPath::embed(const std::vector<int32_t>& tokens, EmbedPooling pooling, const KvCache& kv, cudaStream_t s, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err,
                       std::vector<double>* state) {
    std::vector<int32_t> text;
    read_text(tokens, text);
    const int64_t n = static_cast<int64_t>(text.size()), from = pooling == EmbedPooling::Last ? n - 1 : n > 1;      // the begin token stands in every text: its row says nothing about this one
    double* const sum = sums(1, s, err);
    if (!sum) return false;
    bool ok = true;
    for (int64_t done = 0; ok && done < n;) {
        if (!go_on(static_cast<int>(std::min<int64_t>(done, n - 1)))) { ok = false, err.clear(); break; }
        PromptChunk c;
        c.tokens = text.data() + done;
        c.rows = prompt_piece(n - done, c_.rows);
        c.pos0 = done;
        c.exact = true;
        if (from < done + c.rows) c.sum = sum, c.sum_from = static_cast<int>(std::max<int64_t>(0, from - done));
        ok = chunk(c, kv, s, err);
        done += c.rows;
        while (begun_ - ended_ > (ok && done < n ? under_.size() - 1 : 0)) end_chunk(s);
    }
    while (begun_ != ended_) end_chunk(s);
    std::vector<double> v;
    if (std::string why; !take_sums(1, s, v, ok ? err : why) || !ok) return false;
    for (double& x : v) x /= static_cast<double>(n - from);
    if (state) *state = v;
    return unit_length(v.data(), out, err);
}

bool PromptPath::embed(const std::vector<const std::vector<int32_t>*>& texts, EmbedPooling pooling, const std::vector<const KvCache*>& kv, cudaStream_t s, std::vector<std::vector<float>>& out, std::string& err) {
    const int n = static_cast<int>(texts.size());
    std::vector<int32_t> tokens;
    std::vector<PromptText> text;
    for (size_t i = 0; i < texts.size(); ++i) {
        const int at = static_cast<int>(tokens.size());
        read_text(*texts[i], tokens);
        const int rows = static_cast<int>(tokens.size()) - at;
        text.push_back({at, rows, kv[i], pooling == EmbedPooling::Last ? rows - 1 : rows > 1});
    }
    PromptChunk c;
    c.tokens = tokens.data();
    c.rows = static_cast<int>(tokens.size());
    c.exact = true;
    c.text = text.data(), c.texts = n;
    if (!(c.sum = sums(n, s, err))) return false;
    const bool ok = chunk(c, *kv[0], s, err);
    while (begun_ != ended_) end_chunk(s);
    std::vector<double> v;
    if (std::string why; !take_sums(n, s, v, ok ? err : why) || !ok) return false;
    out.resize(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        double* const own = &v[i * kWidth];
        for (int k = 0; k < kWidth; ++k) own[k] /= static_cast<double>(text[i].rows - text[i].sum_from);
        if (!unit_length(own, out[i], err)) return false;
    }
    return true;
}

}  // namespace bfuzed::muse
