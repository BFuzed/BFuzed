// The window of Muse Glimmer (models/muse/window.hpp).
#include "models/muse/window.hpp"

#include "dense/on_card.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <type_traits>

namespace bfuzed::muse {
static_assert(sizeof(RowWay) == dense::Link::kBeside && sizeof(KeptWay) == dense::Link::kBeside);                     // they cross beside a row

uint64_t Window::lay_out(uint8_t* base) {
    const uint64_t R = static_cast<uint64_t>(c_.rows);
    uint64_t at = 0;
    const auto take = [&](auto*& p, uint64_t bytes) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
        at += (bytes + 4095) / 4096 * 4096;
    };
    const auto rows = [&](float*& p, int width) { take(p, R * width * 4); };
    const bool main = !m_ || m_->first() == 0;
    pos_.resize(main ? static_cast<size_t>(c_.banks) : 1);
    taps_.resize(c_.taps ? pos_.size() : 0);
    take(tokens_, R * 4);
    for (int32_t*& p : pos_) take(p, R * 4);
    take(table_, sizeof(KvTable));
    take(way_, R * sizeof(RowWay));
    take(kept_, sizeof(KeptWay));
    take(kept_at_, 4);
    for (float** p : {&x_, &y_, &xn_}) rows(*p, kWidth);
    for (float** p : {&q_, &gate_, &qn_}) rows(*p, kQDim);
    for (float** p : {&k_, &v_}) rows(*p, kKvDim);
    if (main) {                                               // it has the head
        rows(raw_, kHeadRows);
        rows(logits_, kVocab);
    }
    for (float*& p : taps_) rows(p, kTapWidth);
    const auto bytes = [&](void*& p, uint64_t n) { uint8_t* q; take(q, n); p = q; };
    for (void*& p : op_) bytes(p, dense::operand_bytes(kWidth, c_.rows));
    bytes(op_o_, dense::operand_bytes(kQDim, c_.rows));
    bytes(op_down_, dense::operand_bytes(kFfn, c_.rows));
    bytes(attn_scratch_, attn_scratch_bytes(c_.rows));
    bytes(scratch_.data, scratch_.bytes = dense::scratch_bytes(c_.rows));
    return at;
}

uint64_t Window::bytes(const WindowConfig& c) {
    Window w;
    w.c_ = c;
    return w.lay_out(nullptr);
}

size_t Window::lend_bytes(const WindowConfig& c) {
    Window w;
    w.c_ = c;
    w.lay_out(nullptr);
    return w.lend_bytes();
}

std::unique_ptr<Window> Window::make(std::shared_ptr<Model> m, const WindowConfig& config, std::string& err) {
    std::unique_ptr<Window> main, *at = &main;
    WindowConfig c = config;
    if (!m->next()) c.banks = 1;
    for (size_t card = 0; m; m = m->next(), at = &(*at)->next_) {
        if (!(*at = make_part(m, c, main.get(), err))) return nullptr;
        (*at)->card_ = card++;
    }
    return !main->next_ || main->make_links(err) ? std::move(main) : nullptr;
}

std::unique_ptr<Window> Window::make_part(std::shared_ptr<Model> m, const WindowConfig& c, const Window* main, std::string& err) {
    const dense::OnCard on(m->device());
    std::unique_ptr<Window> p(new Window);
    Window& w = *p;
    w.c_ = c;
    w.m_ = std::move(m);
    for (const Window* o = main; o && w.own_stream_; o = o->next_.get())
        if (o->m_->device() == w.m_->device()) w.s_ = o->s_, w.own_stream_ = false;
    if (cudaMalloc(&w.block_, w.lay_out(nullptr)) != cudaSuccess || (w.own_stream_ && cudaStreamCreateWithFlags(&w.s_, cudaStreamNonBlocking) != cudaSuccess)) {
        err = "no VRAM for the buffers of a window";
        return nullptr;
    }
    w.lay_out(w.block_);
    cudaMemsetAsync(w.block_, 0, reinterpret_cast<uint8_t*>(w.x_) - w.block_, w.s_);   // tokens, positions and the table: a kernel may look at them before the first window has written them
    for (float* t : w.taps_) cudaMemsetAsync(t, 0, static_cast<size_t>(c.rows) * kTapWidth * 4, w.s_);                      // of layers a cut model does not have
    dense::scratch_init(w.scratch_, w.s_);
    return w.check(err) ? std::move(p) : nullptr;
}

bool Window::make_links(std::string& err) {
    const auto link = [&](const Window& from, const Window& to) { return dense::Link::make(from.m_->device(), to.m_->device(), c_.rows, kWidth, std::max(2, c_.banks), err); };
    for (Window* w = this; w; w = w->next_.get()) {
        const dense::OnCard on(w->m_->device());
        w->done_.resize(static_cast<size_t>(c_.banks));
        for (cudaEvent_t& e : w->done_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    }
    Window* end = this;
    for (; end->next_; end = end->next_.get()) {
        Window& to = *end->next_;
        if (!(to.rows_in_ = link(*end, to))) return false;
        end->rows_out_ = to.rows_in_.get();
        // a record a tree; the main card may be the trees of all windows under way ahead of a later one
        if (!(to.kept_in_ = dense::Link::make(m_->device(), to.m_->device(), 1, 0, c_.rows, err))) return false;
        const dense::OnCard on(to.m_->device());
        LayerKv none;
        none.cells = 1;
        kv_keep(&none, 1, to.kept_at_, to.kept_, to.s_);      // nothing is kept yet: it loads the kernel, which later could not be loaded while another one waits
    }
    if (!(final_in_ = link(*end, *this))) return false;
    end->final_out_ = final_in_.get();
    for (Window* w = next_.get(); w && c_.taps; w = w->next_.get())
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayer[j] >= w->m_->first() && kTapLayer[j] < w->m_->last()) {
                if (!(tap_in_[j] = link(*w, *this))) return false;
                w->tap_out_[j] = tap_in_[j].get();
            }
    return true;
}

Window::~Window() {
    if (!m_) return;                                          // bytes() lays one out without a model
    const dense::OnCard on(m_->device());
    if (s_) cudaStreamSynchronize(s_);
    next_.reset();                                            // waits for the cards behind this one, which may still read from its links
    for (auto& g : graph_) if (g.second) cudaGraphExecDestroy(g.second);
    for (cudaEvent_t e : done_) if (e) cudaEventDestroy(e);
    if (block_) cudaFree(block_);
    if (s_ && own_stream_) cudaStreamDestroy(s_);
}

void Window::forget(uint64_t bind) {
    if (next_) next_->forget(bind);
    const dense::OnCard on(m_->device());
    cudaStreamSynchronize(s_);
    for (auto it = graph_.begin(); it != graph_.end();) {
        if (it->first.bind != bind) { ++it; continue; }
        if (it->second) cudaGraphExecDestroy(it->second);
        it = graph_.erase(it);
    }
}

void Window::forget() {
    if (next_) next_->forget();
    const dense::OnCard on(m_->device());
    cudaStreamSynchronize(s_);
    for (auto& g : graph_) if (g.second) cudaGraphExecDestroy(g.second);
    graph_.clear();
}

bool Window::check(std::string& err) const {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess || e == cudaErrorNotReady) return true;   // a stream that was only asked whether it is done
    err = std::string("the card: ") + cudaGetErrorString(e);
    return false;
}

int64_t Window::keys_of(int64_t last) {
    int64_t keys = 1024;
    while (keys < last + 1) keys *= 2;
    return keys;
}

bool Window::healthy(std::string& err) const {
    for (const Window* w = this; w; w = w->next_.get()) {
        const dense::OnCard on(w->m_->device());
        const cudaError_t e = cudaStreamQuery(w->s_);
        if (e != cudaSuccess && e != cudaErrorNotReady) { err = std::string("the card: ") + cudaGetErrorString(e); return false; }
        bool whole = (!w->rows_in_ || w->rows_in_->ok()) && (!w->final_in_ || w->final_in_->ok()) && (!w->kept_in_ || w->kept_in_->ok());
        for (const auto& t : w->tap_in_) whole = whole && (!t || t->ok());
        if (!whole) { err = "a card waited in vain for the rows of another one"; return false; }
    }
    return true;
}

bool Window::returns(const WindowCall& c) const {
    return next_ && (c.head || std::any_of(std::begin(tap_in_), std::end(tap_in_), [](const auto& t) { return t != nullptr; }));
}

bool Window::streams() const {
    for (const Window* w = this; w; w = w->next_.get())
        if (w->m_->info().ram_bytes) return true;
    return false;
}

bool Window::begin(const WindowCall& c, std::string& err) {
    err.clear();
    if (c.rows < 1 || c.rows > c_.rows || c.bank < 0 || c.bank >= c_.banks) { err = "a window of " + std::to_string(c.rows) + " rows in bank " + std::to_string(c.bank); return false; }

    const int64_t keys = keys_of(c.last);
    if (!next_) {
        if (!probe_ && graph_.try_emplace(shape(kWhole, c, keys), nullptr).second && !c.run_rows) return direct(kWhole, c, keys, err);
        return capture(kWhole, c, keys, err) && start(kWhole, c, keys, err);
    }
    // every graph is there before the first one starts: a kernel that is loaded while another one waits on the same card may have to wait for it
    if (returns(c) && !capture(kBack, c, keys, err)) return false;
    for (Window* w = this; w; w = w->next_.get()) {
        const dense::OnCard on(w->m_->device());
        if (!w->capture(w == this ? kFront : kMiddle, c, keys, err)) return false;
    }
    // A card that fetches parts of the model from RAM may be longer at a window than a kernel of another one is allowed to wait for its rows (dense/link.hpp): there an event waits first.
    const bool slow = streams();
    const size_t bank = static_cast<size_t>(c.bank);
    for (Window *w = this, *before = nullptr; w; before = w, w = w->next_.get()) {
        const dense::OnCard on(w->m_->device());
        if (slow && before) cudaStreamWaitEvent(w->s_, before->done_[bank], 0);
        if (!w->start(w == this ? kFront : kMiddle, c, keys, err)) return false;
        if (slow) cudaEventRecord(w->done_[bank], w->s_), cudaStreamQuery(w->s_);      // Windows: as in start()
    }
    return true;
}

bool Window::end(const WindowCall& c, std::string& err) {
    if (!returns(c)) return true;
    if (streams()) {
        const Window* last = this;
        while (last->next_) last = last->next_.get();
        cudaStreamWaitEvent(s_, last->done_[static_cast<size_t>(c.bank)], 0);
    }
    return start(kBack, c, keys_of(c.last), err);
}

void Window::keep_cells(const KeptWay* kept, const KvCache& kv, int bank, int row) {
    const int32_t* const at = pos_[static_cast<size_t>(bank)] + row;
    const auto move = [&](const Window& w, const int32_t* pos, const KeptWay* k) {
        LayerKv layer[kLayers];
        const int first = w.m_->first(), n = w.m_->last() - first;
        for (int l = 0; l < n; ++l) layer[l] = kv.layer(first + l);
        kv_keep(layer, n, pos, k, w.s_);
    };
    for (const Window* w = next_.get(); w; w = w->next_.get()) w->kept_in_->send(nullptr, 0, at, 1, s_, kept);
    move(*this, at, kept);
    for (const Window* w = next_.get(); w; w = w->next_.get()) {
        const dense::OnCard on(w->m_->device());
        w->kept_in_->receive(nullptr, 0, w->kept_at_, 1, w->s_, w->kept_);
        move(*w, w->kept_at_, w->kept_);
        cudaStreamQuery(w->s_);                               // Windows: hands the queued work to the card now
    }
}

bool Window::direct(Part part, const WindowCall& c, int64_t keys, std::string& err) {
    try {
        body(part, c, keys);
    } catch (const std::exception& e) {                       // a call that cannot be made (dense/product.hpp)
        err = e.what();
        return false;
    }
    return check(err);
}

bool Window::capture(Part part, const WindowCall& c, int64_t keys, std::string& err) {
    if (probe_) return true;
    cudaGraphExec_t& exec = graph_[shape(part, c, keys)];
    if (exec) return true;
    cudaGraph_t g = nullptr;
    bool ok = cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal) == cudaSuccess && direct(part, c, keys, err);
    ok = cudaStreamEndCapture(s_, &g) == cudaSuccess && ok && cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess;
    if (g) cudaGraphDestroy(g);
    if (ok) return true;
    exec = nullptr;
    if (err.empty()) check(err);
    err = "capturing a window of " + std::to_string(c.rows) + " rows: " + err;
    return false;
}

bool Window::start(Part part, const WindowCall& c, int64_t keys, std::string& err) {
    if (probe_) return direct(part, c, keys, err);
    const cudaError_t e = cudaGraphLaunch(graph_[shape(part, c, keys)], s_);
    if (e != cudaSuccess) err = "a window of " + std::to_string(c.rows) + " rows: " + cudaGetErrorString(e);
    if (part != kWhole) cudaStreamQuery(s_);                  // Windows: hands the queued work to the card now, another one waits for it
    return e == cudaSuccess;
}

// Operands of matrices that read the same rows: one for all lossless ones, one for each compressed one.
Window::Inputs Window::inputs(std::initializer_list<const dense::Matrix*> w) const {
    Inputs r;
    void* plain = nullptr;
    int i = 0;
    for (const dense::Matrix* m : w) {
        const bool planes = m->codec == dense::Codec::Planes;
        void* const at = planes && plain ? plain : op_[r.n];
        if (!planes || !plain) r.target[r.n++] = dense::target_of(*m, at);
        if (planes) plain = at;
        r.at[i++] = at;
    }
    return r;
}

void Window::body(Part part, const WindowCall& c, int64_t keys) {
    if (part != kBack) {
        layers(c, keys, part == kWhole);
        return;
    }
    if (c.head) {
        const Inputs in = inputs({&m_->head()});
        final_in_->receive(xn_, kWidth, nullptr, c.rows, s_);
        dense::pack(xn_, kWidth, c.rows, kWidth, in.target, in.n, s_);
        head(c, in.at[0], nullptr);
        if (probe_) probe_->after(kHeadStep, x_, c.rows, s_);
    }
    for (int j = 0; j < kTaps; ++j)                           // after the head: nothing waits for them but the next draft
        if (tap_in_[j]) tap_in_[j]->receive(taps_[bank(c)] + static_cast<int64_t>(j) * kWidth, kTapWidth, nullptr, c.rows, s_);
}

// Without the head (operand null), too: every copy a window starts is waited for.
void Window::head(const WindowCall& c, const void* operand, dense::Ring* ring) {
    const dense::Matrix* const piece = c_.high_only ? &m_->head() : m_->head_pieces().data();
    const int pieces = c_.high_only ? 1 : static_cast<int>(m_->head_pieces().size());
    for (int i = 0, row = 0; i < pieces; row += static_cast<int>(piece[i++].rows)) {
        const dense::Term t{piece + i, operand, raw_ + row, kHeadRows, c_.high_only, c_.rough};
        if (ring) ring->acquire(kHeadStep + i, s_);
        if (operand) dense::products(&t, 1, c.rows, scratch_, s_);
        if (ring) ring->release(kHeadStep + i, s_);
    }
    if (operand) dense::softcap_rows(raw_, kHeadRows, c.rows, kVocab, kLogitScale, kSoftcap, logits_, s_);
}

// The layers of this card, with what comes before the first one and, on the last card, the last norm; `whole`: this card has all of them, and the head follows.
void Window::layers(const WindowCall& c, int64_t keys, bool whole) {
    const Model& m = *m_;
    const int rows = c.rows;
    int32_t* const pos = pos_[bank(c)];
    float* const taps = c_.taps ? taps_[bank(c)] : nullptr;
    dense::Ring* const ring = c_.high_only ? nullptr : &m_->ring();
    const auto acquire = [&](int step) { if (ring) ring->acquire(step, s_); };
    const auto release = [&](int step) { if (ring) ring->release(step, s_); };
    const auto term = [&](const dense::Matrix& w, const void* x, float* y, int width) { return dense::Term{&w, x, y, width, c_.high_only, c_.rough}; };
    const auto probe = [&](int step) { if (probe_) probe_->after(step, x_, rows, s_); };
    // the residual after a product (y null: none), and the input of the next ones; `after`: the layer that is complete with this call, or -1
    const auto next = [&](const Inputs& in, const float* y, const float* w_post, const float* w_next, int after) {
        dense::Residual r;
        r.x = x_;
        r.y = y;
        r.w_post = w_post;
        r.eps_post = kEpsPost;
        r.w_next = w_next;
        r.eps_next = kEps;
        for (r.n = 0; r.n < in.n; ++r.n) r.target[r.n] = in.target[r.n];
        for (int j = 0; j < kTaps && taps; ++j)
            if (kTapLayer[j] == after) r.copy = taps + static_cast<int64_t>(j) * kWidth, r.copy_stride = kTapWidth;
        if (w_next && w_next == m.norm()) r.xn = xn_;
        dense::residual(r, rows, kWidth, s_);
    };
    const auto attn_inputs = [&](const Layer& w) { return inputs({&w.q, &w.k, &w.v, &w.gate}); };
    KvRows kv;
    if (c.ways) kv.way = way_;
    if (c.run_rows) {
        kv.table = table_;
        kv.run_rows = c.run_rows;
        kv.max_runs = c.run_rows == 1 ? rows : (rows + 1) / 2;   // a conversation has one row, or two at least
    }

    if (ring) ring->prime(s_);                                // first: the copies run while the rows are waited for
    if (m.first() == 0) c.stage(tokens_, pos, s_);
    else {
        if (c.run_rows) c.table(card_, table_, s_);
        rows_in_->receive(x_, kWidth, pos, rows, s_, c.ways ? way_ : nullptr);
    }
    if (m.first() == 0) dense::embed_rows(m.embedding(), tokens_, rows, kWidth, kEps, true, x_, s_);
    Inputs in = attn_inputs(m.layer(m.first()));
    next(in, nullptr, nullptr, m.layer(m.first()).w_in, -1);
    if (m.first() == 0) probe(-1);

    for (int l = m.first(); l < m.last(); ++l) {
        const Layer& w = m.layer(l);
        const bool global = global_layer(l);
        kv.kv = c.run_rows ? c.kv->layer_in_any(l) : c.kv->layer(l);

        int step = step_of(l, kStepAttn);
        acquire(step);
        const dense::Term attn[4] = {term(w.q, in.at[0], q_, kQDim), term(w.k, in.at[1], k_, kKvDim), term(w.v, in.at[2], v_, kKvDim), term(w.gate, in.at[3], gate_, kQDim)};
        dense::products(attn, 4, rows, scratch_, s_);
        release(step);
        AttnPrep p;
        p.q = q_, p.k = k_, p.v = v_;
        p.pos = pos;
        p.global = global;
        p.rope = m.rope();
        p.q_out = qn_;
        p.kv = kv;
        p.dropped = m.dropped();
        if (c.ahead) p.ahead = c.ahead[l];
        attn_prep(p, rows, s_);
        AttnWindow a;
        a.q = qn_;
        a.gate = gate_;
        a.pos = pos;
        a.global = global;
        a.kv = kv;
        a.ahead = p.ahead;
        if (global) a.max_keys = keys;
        a.scratch = attn_scratch_;
        a.out = dense::target_of(w.o, op_o_);
        attn_window(a, rows, s_);
        probe(step);

        step = step_of(l, kStepOut);
        acquire(step);
        const dense::Term o = term(w.o, op_o_, y_, kWidth);
        dense::products(&o, 1, rows, scratch_, s_);
        release(step);
        in = inputs({&w.mlp_gate, &w.mlp_up});
        next(in, y_, w.w_post_attn, w.w_pre_mlp, -1);
        probe(step);

        step = step_of(l, kStepMlp);
        acquire(step);
        dense::swiglu(term(w.mlp_gate, in.at[0], nullptr, 0), term(w.mlp_up, in.at[1], nullptr, 0), dense::target_of(w.mlp_down, op_down_), nullptr, 0, rows, scratch_, s_);
        release(step);
        probe(step);

        step = step_of(l, kStepDown);
        acquire(step);
        const dense::Term down = term(w.mlp_down, op_down_, y_, kWidth);
        dense::products(&down, 1, rows, scratch_, s_);
        release(step);
        const bool last = l + 1 == m.last();                  // of this card: then the last norm, or nothing when the next card goes on
        in = !last ? attn_inputs(m.layer(l + 1)) : whole && c.head ? inputs({&m.head()}) : Inputs{};
        next(in, y_, w.w_post_mlp, last ? m.norm() : m.layer(l + 1).w_in, l);
        probe(step);
    }
    if (rows_out_) rows_out_->send(x_, kWidth, pos, rows, s_, c.ways ? way_ : nullptr);
    if (final_out_ && c.head) final_out_->send(xn_, kWidth, nullptr, rows, s_);
    for (int j = 0; j < kTaps; ++j)
        if (tap_out_[j]) tap_out_[j]->send(taps + static_cast<int64_t>(j) * kWidth, kTapWidth, nullptr, rows, s_);
    if (!whole) return;
    head(c, c.head ? in.at[0] : nullptr, ring);
    probe(kHeadStep);
}

}  // namespace bfuzed::muse
