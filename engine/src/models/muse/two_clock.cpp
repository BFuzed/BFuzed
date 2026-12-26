#include "models/muse/two_clock.hpp"

#include "models/muse/prompt_pictures.hpp"
#include "models/muse/runtime_wide.hpp"
#include "models/muse/two_clock_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <vector>

namespace bfuzed::muse {
namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int kAheadCells = 256;                              // of the fast clock's own rings: how far its rows may lie past the exact front
constexpr int kLead = 160;                                    // tokens it may be ahead: two and a half exact passes; what it chose beyond is lost too often
constexpr int kQueue = 2;                                     // its cycles in flight
// When an exact pass begins, and its rows. It takes 30 ms of the card with up to 32 rows and half as much again with 48, and what the fast clock chooses is lost if it follows a refused token that no
// pass has looked at yet. Nearly all refusals happen where another token was as good to within a hair, one token in twenty. So a pass starts as soon as there is such a token, and checks what lies up
// to it; else it waits for so many tokens or so long.
constexpr float kHair = 0.25f;                                // of the logits
constexpr int kPassTokens = 64;
constexpr double kPassWaitMs = 600;
constexpr uint32_t kReports = 8;                              // of the rings in mapped memory, a power of two above both queues
constexpr uint64_t kAheadBytes = 2ull * kLayers * kAheadCells * KvCache::kCell;

struct HostWords {                                            // mapped
    uint64_t staged;                                          // epoch << 32 | position: the log holds drafts behind that position
    Front fast[kReports], exact[kReports];
    uint32_t close[kReports];                                 // beside the reports of the fast clock (launch_chosen)
};

uint32_t load(const uint32_t& w) { return *static_cast<const volatile uint32_t*>(&w); }

}  // namespace

struct TwoClock::Impl {
    Session& x;                                               // the exact clock's conversation; its window's stream is the exact stream
    Window& f;                                                // the fast clock's window, on the fast stream
    Drafter& d;
    PromptPath* const prompt;

    // the request
    SamplingParams sampling;
    std::vector<int32_t> stop;
    TokenGuard* guard = nullptr;
    rt64::GuardedAccept guarded;
    rt64::LpRing lp;
    StateParts parts{};
    int64_t end = 0;                                          // the fast clock has nothing to choose at this position and later
    bool tree = false;                                        // its windows check trees of drafts

    // on the card
    ClockWords* w = nullptr;
    uint8_t* rings = nullptr;
    KvAhead ahead[kLayers];
    uint64_t *exact_state = nullptr, *fast_state = nullptr, *kept = nullptr;   // sampling states; `kept`: the exact clock's when the last epoch began
    DraftDraw* draw = nullptr;                                // how the drafter draws
    CloseCall* close_call = nullptr;
    KeptWay* kept_way = nullptr;                              // of the last tree
    LayerKv own[kLayers];                                     // the fast clock's rings, as caches
    size_t state_bytes = 0;
    rt64::AcceptOut *exact_out = nullptr, *fast_out = nullptr;
    // mapped
    rt64::AcceptOut* records = nullptr;                       // of the exact accepts, record n in cell (n - 1) % kReports
    HostWords* host = nullptr;

    // what the host knows
    int epoch = 0;
    int64_t pos = 0;                                          // the exact front
    int64_t front = 0;                                        // the fast front of this epoch
    bool ended = false;                                       // the fast clock has reached a stop token or `end` in this epoch
    std::deque<int64_t> undecided;                            // positions between the two fronts whose token the fast clock chose by a hair
    uint32_t cycles = 0, cycles_read = 0;                     // of the fast clock, queued and reported; counted on over all requests
    uint32_t passes = 0, passes_read = 0;                     // of the exact clock, by the accept's own count: 1 = the reply's first token
    int64_t reach = 0;
    int last_row = 0;                                         // of the prompt's last window
    int rows_now = 0;                                         // of the pass in flight
    double t_pass = 0, t_free = 0;                            // when it began; when the last one ended
    std::string fault;                                        // of a call made while a result was waited for
    ClockStats st;

    cudaStream_t xs() const { return x.w().stream(); }
    cudaStream_t fs() const { return f.stream(); }

    bool cuda(cudaError_t e, const char* what, std::string& err) const {
        if (e != cudaSuccess) err = std::string(what) + ": " + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    bool is_stop(int32_t t) const { return std::find(stop.begin(), stop.end(), t) != stop.end(); }

    bool init(std::string& err) {
        constexpr const char* kCard = "VRAM for the two clocks";
        if (!cuda(cudaMalloc(&w, sizeof(ClockWords)), kCard, err) || !cuda(cudaMalloc(&rings, kAheadBytes), kCard, err) || !cuda(cudaMalloc(&exact_out, sizeof(rt64::AcceptOut)), kCard, err) || !cuda(cudaMalloc(&draw, sizeof(DraftDraw)), kCard, err) || !cuda(cudaMalloc(&close_call, sizeof(CloseCall)), kCard, err) || !cuda(cudaMalloc(&kept_way, sizeof(KeptWay)), kCard, err) ||
            !cuda(cudaMalloc(&fast_out, sizeof(rt64::AcceptOut)), kCard, err) || !cuda(cudaHostAlloc(&records, kReports * sizeof(rt64::AcceptOut), cudaHostAllocMapped), "mapped memory", err) ||
            !cuda(cudaHostAlloc(&host, sizeof(HostWords), cudaHostAllocMapped), "mapped memory", err) || !cuda(cudaMemset(w, 0, sizeof(ClockWords)), kCard, err) || !cuda(cudaStreamSynchronize(nullptr), kCard, err))   // neither clock's stream waits for the default one
            return false;
        *host = HostWords{};
        d.set_draw(draw);
        for (int l = 0; l < kLayers; ++l) {
            constexpr uint64_t kRing = kAheadCells * KvCache::kCell;
            ahead[l] = {rings + 2ull * l * kRing, rings + (2ull * l + 1) * kRing, kAheadCells, &w->from};
            own[l].k = ahead[l].k, own[l].v = ahead[l].v, own[l].cells = kAheadCells;
        }
        return true;
    }
    ~Impl() {
        x.w().forget(reinterpret_cast<uint64_t>(this));       // waits for the stream
        f.forget(reinterpret_cast<uint64_t>(this));
        lp.release();
        for (void* p : {static_cast<void*>(w), static_cast<void*>(rings), static_cast<void*>(exact_state), static_cast<void*>(exact_out), static_cast<void*>(fast_out), static_cast<void*>(draw), static_cast<void*>(close_call), static_cast<void*>(kept_way)}) if (p) cudaFree(p);
        for (void* p : {static_cast<void*>(records), static_cast<void*>(host)}) if (p) cudaFreeHost(p);
    }

    bool healthy(std::string& err) {
        if (!fault.empty()) { err = fault; return false; }
        return x.w().healthy(err) && f.healthy(err);
    }

    // ---- the exact clock
    static int bucket(int64_t rows) { return static_cast<int>(std::clamp<int64_t>((rows + dense::kRows - 1) / dense::kRows * dense::kRows, dense::kRows, kPassRows)); }
    bool exact_rows(int64_t at, int rows, bool head, std::string& err) {   // the rows from the exact front on, which is at position `at` when they run
        WindowCall c;
        c.rows = rows;
        c.last = at + rows - 1;
        c.head = head;
        c.kv = &x.kv();
        c.stage = [&](int32_t* tokens, int32_t* p, cudaStream_t s) { launch_exact_rows(w, rows, tokens, p, s); };
        c.bind = reinterpret_cast<uint64_t>(this);
        reach = std::max(reach, at + rows);
        return x.w().run(c, err);
    }
    bool accept(const float* logits, const int32_t* draft, int rows, std::string& err) {
        rt64::AcceptArgs a;
        a.logits = logits;
        a.draft = draft;
        a.T = rows;
        a.sp = &sampling;
        a.state = exact_state;
        a.d_out = exact_out;
        a.mapped_out = records;
        a.s = xs();
        a.seq = ++passes;
        a.lp = lp.top >= 0 ? &lp : nullptr;
        if (!guard || (guard->lazy() && guard->idle(rows))) { rt64::accept_plain(a); return true; }   // serve/token_guard.hpp
        return guarded.run(*guard, a, [this](std::string& e) { return pump(e) && healthy(e); }, err);    // waits for the pass: the fast clock goes on meanwhile
    }
    bool ready() const {
        if (ended || front - pos >= kPassTokens || !undecided.empty()) return true;
        return now_ms() - t_free >= kPassWaitMs && (front > pos || static_cast<int>(*static_cast<const volatile uint64_t*>(&host->staged) >> 32) == epoch);   // tokens, or drafts at least
    }
    int64_t to_check() const {                                // rows of the next pass; its last ones check drafts behind the fast clock's front if there is room
        const int64_t known = std::max<int64_t>(front - pos, 1);
        if (!undecided.empty()) return undecided.back() - pos;
        return ended || known < 32 || known >= 48 ? known : 32;   // nothing hangs on the rest: it is cheaper in the next pass
    }
    bool pass(int most, std::string& err) {                   // tokens it may give at most
        const int rows = bucket(to_check());
        const int64_t need = pos + rows, ahead_of_need = std::min(need + 1024, x.kv().context() + kSpareCells);   // memory for the cells comes well ahead
        if (ahead_of_need > x.kv().backed() && !x.kv().back(ahead_of_need, err) && x.kv().backed() < need) return false;
        t_pass = now_ms();
        st.wait_ms += t_pass - t_free;
        rows_now = rows;
        if (!exact_rows(pos, rows, true, err) || !accept(x.w().logits(), x.w().tokens() + 1, std::min(most, rows), err)) return false;
        launch_verdict(exact_out, exact_state, kept, parts, w, passes, &host->exact[(passes - 1) % kReports], xs());
        cudaStreamQuery(xs());                                // Windows: hands the queued work to the card now
        return x.w().check(err);
    }
    bool poll(rt64::AcceptOut& out) {
        if (passes_read == passes) return false;
        const uint32_t n = passes_read + 1;
        const rt64::AcceptOut& rec = records[(n - 1) % kReports];
        const Front& r = host->exact[(n - 1) % kReports];
        if (load(rec.seq) != n || load(r.seq) != n) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        out = rec;
        passes_read = n;
        pos += out.n_keep;
        if (r.epoch != epoch) {
            st.foreseen += std::find(undecided.begin(), undecided.end(), pos) != undecided.end();
            epoch = r.epoch, front = pos, ended = false, undecided.clear(), ++st.restarts;
        }
        while (!undecided.empty() && undecided.front() <= pos) undecided.pop_front();
        t_free = now_ms();
        st.pass_ms += t_free - t_pass;
        ++st.passes, st.rows += static_cast<uint64_t>(rows_now), st.kept += static_cast<uint64_t>(out.n_keep);
        return true;
    }

    // ---- the fast clock
    int64_t bound() const { return std::max(front, pos) + dense::kRows * static_cast<int64_t>(cycles - cycles_read); }   // its front when all queued cycles have run, at most
    bool cycle(std::string& err) {
        launch_follow(kept, fast_state, parts, w, fs());
        if (sampling.temp > 0) rt64::launch_accept_peek(fast_state, draw->bits, kDrafts, fs());   // the drafts are drawn with the random bits of the rows that will check them
        d.draft(&w->fast.token, &w->fast.pos, fs());
        WindowCall c;
        c.rows = dense::kRows;
        c.last = bound() + dense::kRows - 1;
        c.kv = &x.kv();
        c.ahead = ahead;
        c.ways = tree;
        c.stage = [&](int32_t* tokens, int32_t* p, cudaStream_t s) {
            if (tree) launch_fast_tree(w, d.tree(), d.out()->token, dense::kRows, tokens, p, f.way(), &host->staged, s);
            else launch_fast_rows(w, d.out()->token, dense::kRows, tokens, p, &host->staged, s);
        };
        c.bind = reinterpret_cast<uint64_t>(this);
        if (!f.run(c, err)) return false;
        if (tree) {                                           // the rows that the reply goes through move into place, and the rest is as if they had been a path
            const DraftTree* const t = d.tree();
            const int32_t* const pick = rt64::launch_accept_select(f.logits(), nullptr, nullptr, dense::kRows, &sampling, fast_state, fs(), 0u, 0u, t->depth);
            rt64::launch_accept_commit_tree(pick, t->token, t->parent, dense::kRows, &sampling, fast_state, fast_out, nullptr, &kept_way->rows, fs());
            kv_keep(own, kLayers, f.positions(), kept_way, fs());
        } else rt64::launch_accept_sample(f.logits(), nullptr, d.out()->token, dense::kRows, &sampling, fast_state, fast_out, nullptr, fs());
        ++cycles;
        launch_chosen(fast_out, f.logits(), tree ? kept_way : nullptr, draw, kHair, close_call, w, cycles, &host->fast[(cycles - 1) % kReports], &host->close[(cycles - 1) % kReports], fs());
        if (tree) f.keep(kept_way);
        d.append(f.taps(), f.positions(), dense::kRows, fs());
        cudaStreamQuery(fs());
        return f.check(err);
    }
    // Reads what the fast clock has reported and keeps its queue full.
    bool pump(std::string& err) {
        while (cycles_read != cycles) {
            const Front& r = host->fast[cycles_read % kReports];
            if (load(r.seq) != cycles_read + 1) break;
            std::atomic_thread_fence(std::memory_order_acquire);
            const Front v = r;
            const uint32_t close = host->close[cycles_read % kReports];
            if (v.epoch > epoch) break;                       // the exact clock's report that began this epoch comes first
            ++cycles_read, ++st.cycles;
            if (v.epoch < epoch) { ++st.lost; continue; }
            if (ended) continue;
            st.ahead += static_cast<uint64_t>(v.pos - front);
            for (int64_t p = std::max(front, pos) + 1; p <= v.pos; ++p)
                if (p - front <= kDrafts && close >> (p - front - 1) & 1u) undecided.push_back(p), ++st.close;
            front = v.pos, ended = is_stop(v.token) || v.pos >= end;
        }
        while (cycles - cycles_read < kQueue && !ended && bound() - pos <= std::min(kLead, kAheadCells - dense::kRows))
            if (!cycle(err)) return false;
        return true;
    }

    bool states(std::string& err) {                           // memory for three sampling states of this request
        const size_t need = (rt64::accept_state_bytes(sampling) + 255) / 256 * 256;
        if (need > state_bytes) {
            if (exact_state) cudaFree(exact_state);           // both streams are at rest
            exact_state = nullptr, state_bytes = 0;
            if (!cuda(cudaMalloc(&exact_state, 3 * need), "VRAM for the sampling state", err)) return false;
            state_bytes = need;
        }
        fast_state = exact_state + state_bytes / 8;
        kept = fast_state + state_bytes / 8;
        return true;
    }
};

uint64_t TwoClock::bytes() { return kAheadBytes + (24u << 20); }   // and the sampling states

TwoClock::TwoClock(Session& exact, Window& fast, Drafter& drafter, PromptPath* prompt) : p_(new Impl{exact, fast, drafter, prompt}) {}
TwoClock::~TwoClock() = default;
bool TwoClock::init(std::string& err) { return p_->init(err); }

const float* TwoClock::first_logprobs() const { return p_->lp.top >= 0 ? p_->lp.host_record(1) : nullptr; }
int64_t TwoClock::position() const { return p_->pos; }
int64_t TwoClock::reach() const { return p_->reach; }
uint64_t TwoClock::refusals() const { return p_->guarded.refusals(); }
double TwoClock::mask_seconds() const { return p_->guarded.mask_seconds(); }
const ClockStats& TwoClock::clocks() const { return p_->st; }
int32_t* TwoClock::log() const { return p_->w->log; }

bool TwoClock::prefill(const int32_t* tokens, int64_t from, int64_t n, const std::function<bool()>& stop, std::string& err, MediaPrompt* media, bool back) {
    Impl& c = *p_;
    Session& x = c.x;
    err.clear();
    if (n < 1 || from < 0 || from >= n || n > x.kv().context()) { err = "a prompt of " + std::to_string(n) + " tokens in a context of " + std::to_string(x.kv().context()); return false; }
    if (cudaStreamSynchronize(c.fs()) != cudaSuccess) return c.f.check(err);   // it may still compute behind the end of the last reply
    c.cycles_read = c.cycles;
    c.fault.clear();
    if (from == 0 || back) c.d.reset(c.xs()), c.reach = from;
    if (!x.kv().back(n + kSpareCells, err)) return false;
    PromptPictures pictures(media, from);
    if (pictures.any() && !c.prompt) { err = "images are read in chunks, and this engine reads its prompts by windows"; return false; }
    if (const int64_t chunks = c.prompt ? shape_of(n, media).chunks : 0; from < chunks) {
        std::string why;                                      // a picture that could not be encoded
        const auto more = [&](int64_t done) { return !(stop && stop()) && pictures.ready(done, done + c.prompt->chunk_rows(), why); };
        if (!c.prompt->read(tokens + from, chunks - from, from, x.kv(), &c.d, c.xs(), more, err, pictures.rows())) { if (err.empty()) err = why; return false; }
        from = chunks;
    }
    int windows = 0;
    for (int64_t p = from; p < n; p += kPassRows) {           // the log takes the prompt's tokens to the card; the rows past its end are not kept
        if (stop && stop()) return false;
        const int m = static_cast<int>(std::min<int64_t>(kPassRows, n - p)), rows = Impl::bucket(m), cell = static_cast<int>(p % kLogCells), one = std::min(m, kLogCells - cell);
        cudaMemcpyAsync(c.w->log + cell, tokens + p, static_cast<size_t>(one) * 4, cudaMemcpyHostToDevice, c.xs());   // pageable: read before the call returns
        if (one < m) cudaMemcpyAsync(c.w->log, tokens + p + one, static_cast<size_t>(m - one) * 4, cudaMemcpyHostToDevice, c.xs());
        launch_place({c.epoch, static_cast<int32_t>(p), tokens[p]}, c.w, c.xs());
        if (!c.exact_rows(p, rows, p + m == n, err)) return false;
        c.d.append(x.w().taps(), x.w().positions(), rows, c.xs());
        c.last_row = m - 1;
        if (++windows % 4 == 0 && cudaStreamSynchronize(c.xs()) != cudaSuccess) return x.w().check(err);   // so a stop is heard, and the queue stays short
    }
    c.pos = c.front = n;
    return x.w().check(err);
}

bool TwoClock::start(const Request& r, int32_t& first, std::string& err) {
    Impl& c = *p_;
    const cudaStream_t s = c.xs();
    if (r.n_stop > rt64::kAccMaxStop) { err = "more than " + std::to_string(rt64::kAccMaxStop) + " stop tokens"; return false; }
    c.sampling = r.sampling;
    c.stop.assign(r.stop, r.stop + r.n_stop);
    c.guard = r.guard;
    c.tree = c.d.tree() && tree_takes(c.sampling);            // a grammar and log probabilities are the exact clock's
    if (cudaStreamSynchronize(s) != cudaSuccess) return c.x.w().check(err);
    if ((c.guard && !c.guarded.init(err)) || !c.lp.ensure(r.logprob_top, kReports, err) || !c.states(err)) return false;
    c.parts = accept_state_parts(c.sampling);
    rt64::accept_state_init(c.exact_state, c.sampling, s);
    if (c.sampling.has_penalties()) rt64::accept_state_set_history(c.exact_state, r.prompt, static_cast<size_t>(r.n_prompt), static_cast<size_t>(r.n_prompt), s, &c.sampling);
    rt64::accept_state_set_limits(c.exact_state, c.stop.data(), r.n_stop, r.max_new, kReports, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return c.x.w().check(err);
    std::fill_n(c.records, kReports, rt64::AcceptOut{});
    std::fill_n(c.host->exact, kReports, Front{});
    c.passes = c.passes_read = 0;
    c.st = ClockStats{};
    if (!c.accept(c.x.w().logits() + static_cast<int64_t>(c.last_row) * kVocab, nullptr, 1, err)) return false;
    cudaMemcpyAsync(c.fast_state, c.exact_state, c.state_bytes, cudaMemcpyDeviceToDevice, s);   // with what never changes: a bias, the stop tokens
    cudaMemcpyAsync(c.kept, c.exact_state, c.state_bytes, cudaMemcpyDeviceToDevice, s);
    DraftDraw how;
    how.temperature = c.sampling.temp, how.top_p = c.sampling.top_p > 0 ? c.sampling.top_p : 1.0f;
    cudaMemcpyAsync(c.draw, &how, sizeof how, cudaMemcpyHostToDevice, s);   // pageable: read before the call returns
    c.d.set_tree(c.tree ? dense::kRows : 0);
    if (cudaStreamSynchronize(s) != cudaSuccess) return c.x.w().check(err);
    c.passes_read = 1;
    first = c.records[0].tokens[0];
    launch_place({++c.epoch, static_cast<int32_t>(c.pos), first}, c.w, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return c.x.w().check(err);   // the other stream reads all of it
    c.front = c.pos;
    c.undecided.clear();
    c.end = std::min(c.x.kv().context(), c.pos + r.max_new);
    c.ended = c.is_stop(first);
    c.t_free = now_ms();
    return c.pump(err);
}

// The port of the generation loop (runtime/gen_loop.hpp); a cycle there is a pass of the exact clock.
struct PassPort {
    TwoClock::Impl& c;

    bool enqueue(int T, uint32_t& ticket, std::string& err) {
        ticket = 0;
        const double t0 = now_ms();
        for (uint32_t spin = 1; !c.ready(); ++spin) {
            if (!c.pump(err)) return false;
            F16_CPU_RELAX();
            if ((spin & 0x3FFu) == 0) {
                if (!c.healthy(err)) return false;
                if (now_ms() - t0 > 20000) { err = "generation: no draft from the device within the stall timeout"; return false; }
            }
        }
        return c.pump(err) && c.pass(T, err) && c.pump(err);
    }
    bool poll(rt64::AcceptOut& out) {
        if (c.fault.empty()) c.pump(c.fault);
        return c.poll(out);
    }
    const float* logprob_row(int j) const { return c.lp.host_record(c.passes_read) + static_cast<size_t>(j) * kLogprobStride; }
    bool healthy(std::string& err) const { return c.healthy(err); }

    // what the loop asks of a drafter whose windows are sized from its confidences
    int conf(uint32_t, float*) const { return 0; }
    bool conf_ready(uint32_t) const { return true; }
    bool draft_ahead(int, uint32_t&, int&, std::string&) const { return false; }
    const float* logits_row(int, std::string& err) const { err = "the logits stay on the card"; return nullptr; }
};

bool TwoClock::run(int left, const OnToken& on_token, const std::function<bool()>& pause, ReplyStats& st, std::string& err) {
    Impl& c = *p_;
    PassPort port{c};
    rt64::GenRequest q;
    q.pos = static_cast<int>(c.pos);
    q.max_seq = static_cast<int>(c.x.kv().context());
    q.budget = left;
    q.queue_depth = 1;                                        // what a pass checks follows from the one before it
    q.guard = c.guard;
    q.stop_ids = c.stop.data();
    q.n_stop = static_cast<int>(c.stop.size());
    q.want_logprobs = c.lp.top >= 0;
    q.pause = pause;
    rt64::ControllerConfig widest;
    widest.t_max = widest.fixed_t = kPassRows;
    rt64::SpecController ctl(widest);
    rt64::GenStats g;
    const ClockStats was = c.st;
    c.t_free = now_ms();
    const bool ok = rt64::run_generation(port, &ctl, q, on_token, g, err);
    st.cycles = g.cycles;
    st.tokens = g.committed;
    st.ms = g.total_ms;
    st.hit_stop = g.hit_stop;
    st.paused = g.paused;
    st.drafted = (c.st.rows - was.rows) - (c.st.passes - was.passes);              // what the fast clock had put in front of the exact one
    st.kept = std::min(g.kept, st.drafted);
    return ok;
}

}  // namespace bfuzed::muse
