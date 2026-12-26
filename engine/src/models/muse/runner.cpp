#include "models/muse/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>

namespace bfuzed::muse {
Runner::~Runner() {
    cudaStreamSynchronize(s_.w().stream());
    lp_.release();
    if (state_) cudaFree(state_);
    if (out_) cudaFree(out_);
    if (draw_) cudaFree(draw_);
    if (kept_) cudaFree(kept_);
    if (ring_) cudaFreeHost(ring_);
}

bool Runner::init(std::string& err) {
    if (cudaMalloc(&out_, sizeof(rt::AcceptOut)) != cudaSuccess || cudaHostAlloc(&ring_, kRecords * sizeof(rt::AcceptOut), cudaHostAllocMapped) != cudaSuccess) {
        err = "no memory for the accept records";
        return false;
    }
    if (d_) {
        if (cudaMalloc(&draw_, sizeof(DraftDraw)) != cudaSuccess) { draw_ = nullptr; err = "no memory for the accept records"; return false; }
        d_->set_draw(draw_);
    }
    if (tree_rows_ && cudaMalloc(&kept_, sizeof(KeptWay)) != cudaSuccess) { kept_ = nullptr; err = "no memory for the accept records"; return false; }
    return true;
}

// The next block, drawn with the random bits of the rows that will check it.
void Runner::draft() {
    if (sampling_.temp > 0) rt::launch_accept_peek(state_, draw_->bits, kDrafts, s_.w().stream());
    d_->draft(&s_.state()->anchor, &s_.state()->pos, s_.w().stream());
}

bool Runner::healthy(std::string& err) const { return s_.w().healthy(err); }

bool Runner::prefill(const int32_t* tokens, int64_t from, int64_t n, const std::function<bool()>& stop, std::string& err, MediaPrompt* media, bool back) {
    err.clear();
    if (n < 1 || from < 0 || from >= n || n > s_.kv().context()) { err = "a prompt of " + std::to_string(n) + " tokens in a context of " + std::to_string(s_.kv().context()); return false; }
    if (from == 0 || back) reach_ = from;
    if ((from == 0 || back) && d_) d_->reset(s_.w().stream());
    if (!s_.kv().back(n + kSpareCells, err)) return false;
    PromptPictures pictures(media, from);
    if (pictures.any() && !prompt_) { err = "images are read in chunks, and this engine reads its prompts by windows"; return false; }
    if (const int64_t chunks = prompt_ ? shape_of(n, media).chunks : 0; from < chunks) {
        std::string why;                                      // a picture that could not be encoded
        const auto more = [&](int64_t done) { return !(stop && stop()) && pictures.ready(done, done + prompt_->chunk_rows(), why); };
        if (!prompt_->read(tokens + from, chunks - from, from, s_.kv(), d_, s_.w().stream(), more, err, pictures.rows())) { if (err.empty()) err = why; return false; }
        from = chunks;
    }
    const int most = std::min(s_.w().rows(), kForcedRows);
    int windows = 0;
    for (int64_t p = from; p < n; p += most) {
        if (stop && stop()) return false;
        WindowState w;
        w.pos = static_cast<int32_t>(p);
        w.forced = 1;
        const int64_t m = std::min<int64_t>(most, n - p);
        const int rows = m == 1 ? 1 : m <= dense::kRows ? dense::kRows : most;   // rows past the prompt's end compute token 0: their cells are written again before anything reads them
        std::copy_n(tokens + p, m, w.token);
        s_.set_state(w);
        reach_ = std::max(reach_, p + rows);
        if (!s_.window(rows, p + rows - 1, p + m == n, err)) return false;
        if (d_) d_->append(s_.w().taps(), s_.w().positions(), rows, s_.w().stream());
        last_row_ = static_cast<int>(m) - 1;
        if (++windows % 4 == 0 && cudaStreamSynchronize(s_.w().stream()) != cudaSuccess) return s_.w().check(err);   // so a stop is heard, and the queue stays short
    }
    pos_ = bound_ = n;
    return s_.w().check(err);
}

rt::AcceptArgs Runner::accept_args(const float* logits, int rows) {
    rt::AcceptArgs a;
    a.logits = logits;
    a.T = rows;
    a.sp = &sampling_;
    a.state = state_;
    a.d_out = out_;
    a.mapped_out = ring_;
    a.s = s_.w().stream();
    a.seq = ++queued_;
    a.lp = lp_.top >= 0 ? &lp_ : nullptr;
    return a;
}

bool Runner::accept(const float* logits, const int32_t* draft, int rows, std::string& err) {
    rt::AcceptArgs a = accept_args(logits, rows);
    a.draft = draft;
    // a guard that cannot act within the tokens it has not seen yet needs no wait (serve/token_guard.hpp)
    if (!guard_ || (guard_->lazy() && guard_->idle(static_cast<int>(bound_ - pos_) + rows))) { rt::accept_plain(a); return true; }
    return guarded_.run(*guard_, a, [this](std::string& e) { return healthy(e); }, err);
}

bool Runner::start(const Request& r, int32_t& first, std::string& err) {
    cudaStream_t s = s_.w().stream();
    if (r.n_stop > rt::kAccMaxStop) { err = "more than " + std::to_string(rt::kAccMaxStop) + " stop tokens"; return false; }
    sampling_ = r.sampling;
    stop_.assign(r.stop, r.stop + r.n_stop);
    guard_ = r.guard;
    tree_ = tree_rows_ && !guard_ && r.logprob_top < 0 && tree_takes(sampling_);
    if ((guard_ && !guarded_.init(err)) || !lp_.ensure(r.logprob_top, kRecords, err)) return false;
    const size_t need = rt::accept_state_bytes(sampling_);
    if (need > state_bytes_) {
        if (state_) cudaStreamSynchronize(s), cudaFree(state_);
        state_bytes_ = 0;
        if (cudaMalloc(&state_, need) != cudaSuccess) { state_ = nullptr; err = "no VRAM for the sampling state"; return false; }
        state_bytes_ = need;
    }
    rt::accept_state_init(state_, sampling_, s);
    if (sampling_.has_penalties()) rt::accept_state_set_history(state_, r.prompt, static_cast<size_t>(r.n_prompt), static_cast<size_t>(r.n_prompt), s, &sampling_);
    rt::accept_state_set_limits(state_, stop_.data(), r.n_stop, r.max_new, kRecords, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return s_.w().check(err);
    std::fill_n(ring_, kRecords, rt::AcceptOut{});
    queued_ = read_ = 0;
    if (!accept(s_.w().logits() + static_cast<int64_t>(last_row_) * kVocab, nullptr, 1, err)) return false;
    if (cudaStreamSynchronize(s) != cudaSuccess) return s_.w().check(err);
    read_ = 1;
    first = ring_[0].tokens[0];
    WindowState w;
    w.pos = static_cast<int32_t>(pos_);
    w.anchor = first;
    s_.set_state(w);
    if (d_) {
        DraftDraw how;
        how.temperature = sampling_.temp, how.top_p = sampling_.top_p > 0 ? sampling_.top_p : 1.0f;
        if (const DraftOut* h = d_->host_out()) drafts_before_ = h->seq;
        cudaMemcpyAsync(draw_, &how, sizeof how, cudaMemcpyHostToDevice, s);   // pageable: read before the call returns
        draft();
    }
    return s_.w().check(err);
}

// The port of the generation loop (runtime/gen_loop.hpp)
struct CyclePort {
    Runner& r;

    bool enqueue(int T, uint32_t& ticket, std::string& err) {
        Session& s = r.s_;
        const bool tree = r.tree_ && T == dense::kRows;       // fewer than 16 are asked for only where the budget or the context ends
        const int rows = tree ? r.tree_rows_ : T > 1 ? dense::kRows : 1;
        ticket = 0;
        const int64_t need = r.bound_ + rows, most = std::min(need + 1024, s.kv().context() + kSpareCells);   // memory for the cells comes well ahead, while the cycles before this one run
        if (most > s.kv().backed() && !s.kv().back(most, err) && s.kv().backed() < need) return false;
        r.reach_ = std::max(r.reach_, need);
        if (tree) {
            if (!s.tree_window(rows, r.bound_ + rows - 1, err)) return false;
            accept_tree(r.accept_args(s.w().logits(), rows), r.d_->tree(), r.kept_);
            s.keep(r.kept_);
        } else if (!s.window(rows, r.bound_ + rows - 1, true, err) || !r.accept(s.w().logits(), r.d_ ? r.d_->out()->token : nullptr, T, err)) return false;
        launch_advance(&r.out_->n_keep, &r.out_->next_anchor, s.state(), s.w().stream());
        if (r.d_) {
            r.d_->append(s.w().taps(), s.w().positions(), tree ? kTreeWay : rows, s.w().stream());
            r.draft();
        }
        r.bound_ += T;
        queued[r.queued_ % Runner::kRecords] = T;
        cudaStreamQuery(s.w().stream());                          // Windows: hands the queued work to the card now
        return s.w().check(err);
    }
    bool poll(rt::AcceptOut& out) {
        if (r.read_ == r.queued_) return false;
        const uint32_t seq = r.read_ + 1;
        const rt::AcceptOut& rec = r.ring_[(seq - 1) % Runner::kRecords];
        if (*static_cast<const volatile uint32_t*>(&rec.seq) != seq) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        out = rec;
        r.read_ = seq;
        r.bound_ -= queued[seq % Runner::kRecords] - out.n_keep;
        r.pos_ += out.n_keep;
        return true;
    }
    const float* logprob_row(int j) const { return r.lp_.host_record(r.read_) + static_cast<size_t>(j) * kLogprobStride; }
    bool healthy(std::string& err) const { return r.healthy(err); }

    // what the loop asks of a drafter whose windows are sized from its confidences: the windows here have one size
    int conf(uint32_t, float*) const { return 0; }
    bool conf_ready(uint32_t) const { return true; }
    bool draft_ahead(int, uint32_t&, int&, std::string&) const { return false; }
    const float* logits_row(int, std::string& err) const { err = "the logits stay on the card"; return nullptr; }

    int queued[Runner::kRecords] = {};                        // [sequence number]: the rows of the cycle
};

// Asked by the loop, as a lazy guard is, before it queues a cycle behind another one: may that one be the reply's last? Its drafts are known 20 ms before its result.
struct EndAhead : TokenGuard {
    const Runner& r;
    explicit EndAhead(const Runner& runner) : r(runner) {}
    bool lazy() const override { return true; }
    bool idle(int) override {
        const DraftOut* const h = r.d_->host_out();
        if (!h) return true;
        const uint32_t want = r.drafts_before_ + r.queued_ - 1;   // cycle c (record c + 1) checks draft c
        const auto there = [&] { return static_cast<int32_t>(*static_cast<const volatile uint32_t*>(&h->seq) - want) >= 0; };
        for (const auto t0 = std::chrono::steady_clock::now(); !there();)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(10)) return true;
        std::atomic_thread_fence(std::memory_order_acquire);
        return std::none_of(h->token, h->token + kDrafts, [&](int32_t t) { return std::find(r.stop_.begin(), r.stop_.end(), t) != r.stop_.end(); });
    }
    // it never refuses a token
    int scan(const int32_t*, int) override { return -1; }
    bool fill_allowed(uint8_t*, size_t) override { return false; }
    bool take(int32_t) override { return true; }
    int32_t best_allowed(const float*, size_t) override { return -1; }
};

bool Runner::run(int left, const OnToken& on_token, const std::function<bool()>& pause, rt::GenStats& st, std::string& err) {
    CyclePort port{*this};
    EndAhead end(*this);
    rt::GenRequest q;
    q.pos = static_cast<int>(pos_);
    q.max_seq = static_cast<int>(s_.kv().context());
    q.budget = left;
    q.queue_depth = kQueue;
    q.guard = guard_ ? guard_ : d_ ? &end : nullptr;
    q.stop_ids = stop_.data();
    q.n_stop = static_cast<int>(stop_.size());
    q.want_logprobs = lp_.top >= 0;
    q.pause = pause;
    rt::ControllerConfig fixed;
    fixed.t_max = fixed.fixed_t = dense::kRows;
    rt::SpecController ctl(fixed);
    const bool ok = rt::run_generation(port, d_ ? &ctl : nullptr, q, on_token, st, err);
    pos_ = bound_ = st.end_pos;
    return ok;
}

bool Runner::run(int left, const OnToken& on_token, const std::function<bool()>& pause, ReplyStats& st, std::string& err) {
    rt::GenStats g;
    const bool ok = run(left, on_token, pause, g, err);
    const uint64_t branches = tree_ ? g.cyc_k[dense::kRows] * static_cast<uint64_t>(tree_rows_ - dense::kRows) : 0;            // the loop counts the longest way of a tree alone
    st = {g.cycles, g.committed, g.total_ms, g.hit_stop, g.paused, g.drafted + branches, g.kept};
    return ok;
}

}  // namespace bfuzed::muse
