#include "models/muse/port.hpp"

#include "dense/on_card.hpp"
#include "serve/token_guard.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>

namespace bfuzed::muse {
namespace {
// A call that the card has refused may come as an exception (the drafter's do): then the request fails, not the engine.
template <class F>
bool caught(std::string& err, F&& call) {
    try {
        return call();
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace

namespace {
WindowConfig window_of(const PortConfig& c, bool drafts) {
    WindowConfig w;
    w.taps = drafts;
    static_assert(kPromptTail <= kForcedRows);
    static_assert(kPromptTail >= kTreeRows);
    w.rows = static_cast<int>(kPromptTail);                   // the end of a prompt is one window; no tree is wider
    return w;
}
// Beside a long conversation the two clocks may find no room while the prompt has its usual chunks. Then these get shorter (by `step`, 1 and 2: a half, a quarter), and in the last step they live in the memory of
// the exact window: replies gain more by the two clocks than the prompt loses.
constexpr int kLent = 3;
PromptConfig prompt_of(const PortConfig& c, bool drafts, int step = 0) {
    PromptConfig p;
    p.rows = c.prompt_rows >> std::min(step, 2);
    p.tap_rows = drafts ? p.rows / 2 : 0;
    p.fast = c.fast_prompt;
    return p;
}

}  // namespace

int64_t tokens_in(const CardFree& free, const dense::Stage& layers, const KvForms& kv, uint64_t keep, uint64_t untouched) {
    const uint64_t room = room_on_card(free, {0, untouched});
    return room <= keep ? 0 : std::clamp<int64_t>(KvCache::positions(room - keep, layers.first, layers.last, kv) - kSpareCells, 0, kMaxContext);
}

int64_t tokens_that_fit(const Model& m, const KvForms& kv, uint64_t spare, uint64_t untouched) {
    int64_t fits = kMaxContext;
    for (const dense::Stage& s : m.stages()) {
        const dense::OnCard on(s.device);
        CardFree free;
        card_free(free);
        fits = std::min(fits, tokens_in(free, s, kv, s.device == m.device() ? spare : 0, untouched));
    }
    return fits;
}

ModelConfig MusePort::room(const PortConfig& c, const DrafterWeights* d) {
    CardFree free;
    return room(c, d ? drafter_bytes(*d) : 0, card_free(free) && free.pages);
}

ModelConfig MusePort::room(const PortConfig& c, uint64_t d, bool pages) {
    ModelConfig m = c.model;
    const int64_t least = c.context ? c.context : kLeastContext;
    const PromptConfig p = prompt_of(c, d);
    const uint64_t prompts = p.rows ? PromptPath::bytes(p) : 0, buffers = Window::bytes(window_of(c, d)) + prompts;
    m.beside = buffers + Session::bytes(least, 0, kLayers, c.kv) + c.spare;       // the drafter is on the card already
    m.later = kLater;
    if (m.split.card.size() > 1) {
        m.beside = c.spare;
        m.split.window = buffers;
        m.split.context = least;
        m.split.wished = c.context ? 0 : kLongContext;
        m.split.kv = c.kv;
        m.split.reads = d;
    } else if (c.two_clocks && d) {
        // Counted here, so that the card keeps what it should while a reply runs: with less, Windows moves its memory to RAM and back and a window takes up to ten times as long (memory/card_free.hpp). Shorter chunks of
        // a prompt cost less than that; only the last tries before the two clocks are given up, which makes replies three to four times slower, do with less.
        const uint64_t uncounted = pages ? kLater.card : c.context > kLeastContext ? 256ull << 20 : 0;
        const uint64_t both = Window::bytes(TwoClock::exact_window()) + Window::bytes(TwoClock::fast_window()) + TwoClock::bytes() + Session::bytes(least, 0, kLayers, c.kv) + c.spare;
        m.beside_ram.push_back(both + prompts + uncounted);
        for (int step = 1; p.rows >= 2048 && step < kLent; ++step) m.beside_ram.push_back(both + PromptPath::bytes(prompt_of(c, d, step)) + uncounted);
        if (p.rows >= 2048 && PromptPath::bytes(prompt_of(c, d, kLent)) <= Window::lend_bytes(TwoClock::exact_window()))
            for (const uint64_t more : {uncounted, uncounted / 2, uncounted * 11 / 32, uint64_t{0}}) m.beside_ram.push_back(both + more);
    }
    return m;
}

std::unique_ptr<MusePort> MusePort::make(const PortConfig& c, std::string& err) {
    if (c.context < 0 || c.context > kMaxContext) { err = "a context of " + std::to_string(c.context) + " tokens: the model takes 1 to " + std::to_string(kMaxContext); return nullptr; }
    std::shared_ptr<DrafterWeights> d;
    if (!c.drafter.empty() && !(d = load_drafter(c.drafter, err, c.drafter_sums))) return nullptr;
    std::shared_ptr<Model> m = Model::load(room(c, d.get()), err);
    return m ? make(std::move(m), std::move(d), c, err) : nullptr;
}

std::unique_ptr<MusePort> MusePort::make(std::shared_ptr<Model> m, std::shared_ptr<DrafterWeights> dw, const PortConfig& c, std::string& err) {
    std::unique_ptr<MusePort> p(new MusePort);
    p->model_ = std::move(m);
    const int64_t least = c.context ? c.context : kLeastContext;
    const WindowConfig wc = window_of(c, dw != nullptr);
    const bool two = c.two_clocks && dw && p->model_->info().two_clocks;
    const int step = two ? std::min(p->model_->info().two_clocks - 1, kLent) : 0;
    PromptConfig pc = prompt_of(c, dw != nullptr, step);
    const std::shared_ptr<Window> w = Window::make(p->model_, two ? TwoClock::exact_window() : wc, err);
    pc.window = w.get();
    if (w && step == kLent) pc.lent = w->lend();
    if (!w || (two && !(p->fast_ = Window::make(p->model_, TwoClock::fast_window(), err))) || (pc.rows && !(p->prompt_ = PromptPath::make(p->model_, pc, err)))) return nullptr;
    const int64_t context = c.context || c.model.card_limit ? least : std::max(least, tokens_that_fit(*p->model_, c.kv, c.spare, two ? kUntouchedTwo : kUntouched));   // the rest of every card is the conversation's
    if (!(p->session_ = Session::make(w, context, err, c.kv))) return nullptr;
    const int tree = dw && !two ? tree_rows_of(c.tree_rows, p->model_->info().level) : 0;
    if (dw) {
        DrafterBind b;
        b.embedding = p->model_->embedding();
        b.head = &p->model_->head();
        b.scratch = (two ? *p->fast_ : *w).scratch();
        b.high_only = two;
        if (!(p->drafter_ = Drafter::make(std::move(dw), b, err))) return nullptr;
        p->drafter_->set_tree(tree);
        p->session_->set_drafts(p->drafter_->out()->token, p->drafter_->tree());
    }
    const auto take = [&](auto decode) {
        const bool ok = decode->init(err);
        p->runner_ = std::move(decode);
        return ok;
    };
    const bool ok = two ? take(std::make_unique<TwoClock>(*p->session_, *p->fast_, *p->drafter_, p->prompt_.get())) : take(std::make_unique<Runner>(*p->session_, p->drafter_.get(), p->prompt_.get(), tree));
    std::vector<cudaStream_t> streams;
    for (const dense::Stage& s : p->model_->stages()) streams.push_back(w->stream_on(s.device));
    if (!ok || !(p->parked_ = Parked::make(p->model_->stages(), streams, {KvCache::kRing - kWindow, 1, c.ram_floor}, err))) return nullptr;
    if (const ModelInfo& i = p->model_->info(); i.level == kLevelLossless && i.ram_bytes && !p->model_->next())
        p->card_ = std::make_unique<CardRoom>(0, [&i] {
            char line[96];
            std::snprintf(line, sizeof line, "%.2f GB of the model come from RAM now, %.2f GB lie in VRAM", static_cast<double>(i.ram_bytes) / 1e9, static_cast<double>(i.card_bytes) / 1e9);
            return std::string(line);
        }, c.card);
    p->ram_floor_ = c.ram_floor;
    p->check_weights(c.scrub);
    p->after_.begin(p->model_->stages(), [&w = p->waker_] { w(); });
    return p;
}

void MusePort::check_weights(ScrubOptions o) {
    scrub_.reset();
    o.activity = &activity_;
    o.wake = [this] { waker_(); };
    scrub_ = WeightScrub::begin(model_, drafter_ ? drafter_->weights() : nullptr, o);
}

double MusePort::idle() {
    mind_card();
    if (activity_.working()) rest(), activity_.rest();
    after_.go_on(scrub_.get());
    return card_ ? card_->again() : -1;
}

bool MusePort::card_wants(bool reading) {
    if (!card_) return false;
    if (!wanted_) {
        const dense::OnCard on(model_->device());
        wanted_ = card_->wants(model_->given());
    }
    if (wanted_ > 0 && !model_->can_give() && (reading || !prompt_ || !prompt_->held())) card_->cannot("nothing more of this model can go to RAM"), wanted_ = 0;
    if (wanted_ < 0 && !model_->given()) wanted_ = 0;
    return wanted_ != 0;
}

void MusePort::mind_card(bool reading) {
    if (!card_wants(reading)) return;
    rest();
    const auto t0 = Clock::now();
    const uint64_t before = model_->given();
    int64_t moved = 0;
    if (wanted_ > 0 && prompt_ && !reading) moved = static_cast<int64_t>(prompt_->held()), prompt_->let_go();      // the first to go: until the next prompt nobody needs it
    std::string err;
    if (wanted_ > moved ? !model_->give_back(static_cast<uint64_t>(wanted_ - moved), ram_floor_, err) : wanted_ < 0 && !model_->take_again(static_cast<uint64_t>(-wanted_), err)) card_->cannot(err), card_->later();
    session_->w().forget();
    wanted_ = 0;
    moved += static_cast<int64_t>(model_->given()) - static_cast<int64_t>(before);
    if (moved) card_->did(moved, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

void MusePort::rest() const {
    for (const dense::Stage& s : model_->stages()) {
        const dense::OnCard on(s.device);
        cudaDeviceSynchronize();
    }
}

void MusePort::keep_all() {
    if (!after_.lost().empty()) return;                       // what the card holds is worth nothing any more
    rest();
    parked_->store(held_, session_->kv());
    held_ = Held{};
}

bool MusePort::give(int32_t token, const float* logprobs) {
    ++emitted_;
    held_.tokens.push_back(token);
    if (job_.guard) job_.guard->observe(token);
    LogprobRow row;
    if (logprobs) logprob_row_from_record(logprobs, job_.logprob_top, row);
    if (job_.sink && !job_.sink->on_tokens(&token, 1, logprobs ? &row : nullptr)) closed_ = true;
    if (publish_ && Clock::now() - published_ > std::chrono::milliseconds(500)) published_ = Clock::now(), publish_();
    return !closed_ && !stopping();
}

bool MusePort::admit(GenJob job, std::string& err) {
    if (busy_) { err = "the engine is busy"; return false; }
    const int64_t n = static_cast<int64_t>(job.prompt.size());
    if (n < 1 || n > context()) { err = "the prompt has " + console::grouped(n) + " tokens, the context " + console::grouped(context()) + ". Start with a larger --ctx-size."; return false; }
    for (int32_t t : job.prompt)
        if (t < 0 || t >= kVocab) { err = "token " + std::to_string(t) + " is not in the vocabulary"; return false; }
    if (!activity_.working() && !after_.go_on(scrub_.get())) { err = after_.lost(); return false; }
    activity_.work();
    job_ = std::move(job);
    cancelled_ = closed_ = done_ = false;
    emitted_ = 0;
    stats_ = ReplyStats{};
    std::vector<int32_t> key = job_.media ? job_.media->key(job_.prompt) : job_.prompt;   // what the caches are compared by: a picture's cells stand for its content
    const PromptShape shape = shape_of(n, job_.media.get());
    KvCache& kv = session_->kv();
    const auto t0 = Clock::now();
    Held::Start at = held_.start(key, shape, KvCache::kRing - kWindow);
    const int64_t stored = parked_->find(key, shape);
    if (stored > at.from || held_.parted(at)) parked_->store(held_, kv);
    if (stored > at.from || at.point >= 0) rest();            // windows behind the end of the last reply write to the rings, too
    if (stored > at.from) {
        at = {};
        if (kv.back(n + kSpareCells, err) && parked_->load(key, stored, held_, kv)) at = {stored, 0, stored};
        else held_ = Held{};
        held_.go_on(at, shape);
    } else {
        held_.go_on(at, shape);
        if (at.point >= 0) parked_->restore(held_, kv);
    }
    parked_->wait(held_);
    const int64_t from = at.from;
    cached_ = static_cast<int>(from);
    hits_ += from > 0;
    const bool read = caught(err, [&] { return runner_->prefill(job_.prompt.data(), from, n, [this] { mind_card(true); return stopping(); }, err, job_.media.get(), at.point >= 0); });
    if (!read) {
        held_ = Held{};                                       // how far it came is not known
        if (!err.empty()) return false;
        busy_ = done_ = true;                                 // cancelled: step() closes it
        return true;
    }
    held_.tokens = std::move(key);
    parked_->mark(held_, kv);
    Request q;
    q.sampling = job_.sampling;
    q.prompt = job_.prompt.data();
    q.n_prompt = n;
    q.stop = job_.stop_ids;
    q.n_stop = job_.n_stop;
    q.max_new = std::max(job_.max_new, 1);
    q.guard = job_.guard;
    q.logprob_top = job_.logprob_top;
    int32_t first = 0;
    if (!caught(err, [&] { return runner_->start(q, first, err); })) return false;
    prefill_tps_ = static_cast<double>(n - from) / std::chrono::duration<double>(Clock::now() - t0).count();
    busy_ = true;
    stats_.hit_stop = std::find(q.stop, q.stop + q.n_stop, first) != q.stop + q.n_stop;
    done_ = stats_.hit_stop || job_.max_new < 1 || !give(first, job_.logprob_top >= 0 ? runner_->first_logprobs() : nullptr) || job_.max_new == 1;
    return true;
}

bool MusePort::step(std::vector<JobEnd>& finished) {
    if (!busy_) return false;
    std::string err;
    bool ok = true, more = false;
    if (!done_) {
        ReplyStats st;
        parked_->wait(held_);                                 // the copy of the rings, long done: the reply may take their cells now
        const auto t0 = Clock::now();
        const int before = emitted_;
        ok = caught(err, [&] {
            return runner_->run(job_.max_new - emitted_, [this](int32_t t, const float* lp) { return give(t, lp); }, [&] { return stopping() || Clock::now() - t0 > std::chrono::seconds(2) || card_wants(); }, st, err);
        });
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        if (emitted_ > before) decode_tps_ = (emitted_ - before) / sec;
        more = ok && st.paused && !stopping();
        stats_.cycles += st.cycles;
        stats_.tokens += st.tokens;
        stats_.ms += st.ms;
        stats_.drafted += st.drafted, stats_.kept += st.kept;
        stats_.hit_stop = st.hit_stop;
    }
    if (more) { mind_card(); return true; }
    held_.tokens.resize(std::min(held_.tokens.size(), static_cast<size_t>(ok ? runner_->position() : 0)));   // the last token has no row yet
    held_.reached = runner_->reach();
    check_cells(*model_, session_->kv().forms(), dropped_);
    if (held_.tokens.empty()) held_ = Held{};
    JobEnd e;
    e.id = job_.id;
    e.hit_stop = stats_.hit_stop;
    e.cancelled = stopping();
    e.failed = !ok;
    e.err = err;
    e.prompt_tokens = static_cast<int>(job_.prompt.size());
    e.cached_tokens = cached_;
    e.completion_tokens = emitted_;
    e.drafted = stats_.drafted, e.kept = stats_.kept;
    finished.push_back(std::move(e));
    job_ = GenJob{};
    busy_ = false;
    return true;
}

bool MusePort::embed_all(const std::vector<std::vector<int32_t>>& texts, EmbedPooling pooling, const std::function<void(std::vector<float>&&)>& take, const std::function<bool(int)>& go_on, std::string& err) {
    KvCache& kv = session_->kv();
    for (const std::vector<int32_t>& text : texts) {
        if (!go_on(0)) return true;
        if (busy_) { err = "the engine is busy"; return false; }
        if (!prompt_) { err = "a text is read in chunks for its vector, and this engine reads its prompts by windows"; return false; }
        if (!PromptPath::text_fits(text, context(), err)) return false;
        if (!activity_.working() && !after_.go_on(scrub_.get())) { err = after_.lost(); return false; }
        activity_.work();
        rest();                                               // windows behind the end of the last reply write cells, too
        parked_->store(held_, kv);
        parked_->wait(held_);
        held_ = Held{};
        mind_card();
        std::vector<float> v;
        if (!kv.back(std::min(PromptPath::text_rows(text), context()) + kSpareCells, err)) return false;
        if (!prompt_->embed(text, pooling, kv, session_->w().stream(), go_on, v, err)) return err.empty();       // true: nobody wants the rest any more
        take(std::move(v));
    }
    return true;
}

MemoryRow memory_of(const Model& model) {
    MemoryRow m;
    for (const Model* p = &model; p; p = p->next().get()) {
        MemoryRow::Card c;
        c.bus = card_address(p->device());
        c.weights = p->info().card_bytes;
        c.process = card_held(p->device());
        m.cards.push_back(std::move(c));
        m.weights_ram += p->info().ram_bytes;
    }
    return m;
}

HealthRow health_of(const WeightScrub& scrub, PassClock& clock) {
    const ScrubStats s = scrub.stats();
    HealthRow h;
    h.on = true;
    h.passes = s.ram_bytes ? std::min(s.dense_passes, s.ram_passes) : s.dense_passes;
    h.last_pass = clock.since(h.passes);
    h.repaired = s.repairs;
    h.damaged = s.unrepaired;
    return h;
}

MemoryRow MusePort::memory() const {
    MemoryRow m = memory_of(*model_);
    for (size_t i = 0; i < m.cards.size(); ++i) m.cards[i].conversations = static_cast<uint64_t>(session_->kv().pieces_on(i)) * KvCache::kPiece;
    return m;
}

HealthRow MusePort::health() const { return scrub_ ? health_of(*scrub_, passes_) : HealthRow{}; }

PortInfo MusePort::info() const {
    PortInfo i;
    i.active = busy_;
    SlotRow r;
    r.busy = busy_;
    r.job = busy_ ? job_.id : 0;
    r.prompt_tokens = static_cast<int>(job_.prompt.size());
    r.known_tokens = busy_ ? cached_ : 0;
    r.generated_tokens = busy_ ? emitted_ : 0;
    i.slot_rows.push_back(r);
    i.last_prefill_tps = prefill_tps_;
    i.last_decode_tps = decode_tps_;
    i.prefix_hits_memory = hits_;
    parked_->report(i);
    i.grammar_refusals = runner_->refusals();
    i.grammar_mask_seconds = runner_->mask_seconds();
    return i;
}

}  // namespace bfuzed::muse
