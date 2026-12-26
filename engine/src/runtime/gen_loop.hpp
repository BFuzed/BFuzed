#pragma once
// THE generation loop. Plain and speculative decoding are the same loop (plain = every cycle T = 1).
//
// The host enqueues cycles up to `queue_depth` ahead and otherwise only polls mapped memory: no stream sync, no token
// travels host -> device. The loop is a template over a Port so that its bookkeeping (stop token, budget, max_seq,
// emission order) can be tested on the CPU against a model of the accept kernel.
//
// Port:
//   bool enqueue(int T, uint32_t& ticket, std::string& err);   one cycle of T rows (T >= 2: drafted; ticket names its draft)
//   bool poll(AcceptOut& out);                                 next finished cycle, in order; never blocks
//   int  conf(uint32_t ticket, float* out);                    drafter confidences of a finished drafted cycle (at most kGenMaxRows - 1); returns count
//   const float* logits_row(int j, std::string& err);          want_logits only: host row j of the cycle poll() returned last
//   bool healthy(std::string& err);                            called while waiting (device error detection)
//   bool draft_ahead(int T, uint32_t& ticket, int& max_T, std::string& err);
//        trim only: launch the draft of the NEXT window now (T = the size planned for it); max_T = the largest window it covers
//   bool conf_ready(uint32_t ticket);                          trim only: that draft's confidences have arrived
// Prompt lookup (GenRequest::lookup, trim only; runtime/prompt_lookup.hpp):
//   bool peek(int i, AcceptOut& out);                          the record of the i-th cycle in flight (0 = the oldest), if published; never blocks
//   int32_t draft_first(uint32_t ticket);                      the first draft token of that draft (-1: none)
//   bool enqueue_lookup(int T, const int32_t* drafts, const float* conf, uint32_t& ticket, std::string& err);
//        a window of T rows whose drafts are drafts[0..T-1) (host tokens) instead of the drafter's (whose draft is already queued)
//
// Confidence trim (GenRequest::trim, contract §7 amendment): the statistics decide WHETHER to draft; a drafted window is then
// sized from the confidences of its own draft. Its draft is queued right behind the window before it (with that window's
// commit), the host busy-polls the mapped confidences, picks T and launches the window: one draft -> window round trip per
// drafted cycle. Results are processed after the next window is launched, so token output never delays the device.
// Prompt lookup: at that same point the windows in flight have published their records (the draft was queued behind them), so the history up to
// the next window's anchor is known: the lookup proposes the tokens that followed an earlier repeat of it, and the policy may run the window on
// those instead of the drafter's drafts. No new wait.
//
// Exactness at the end of a generation:
//   * max_new: a cycle is enqueued only if the cycles already in flight cannot use up the budget, so no cycle ever starts with
//     an exhausted budget and the committed state ends exactly where plain decode would.
//   * stop token: nothing after it is emitted. Cycles already queued behind it are drained and discarded.
#include "controller.hpp"
#include "prompt_lookup.hpp"
#include "serve/token_guard.hpp"
#include "spec_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#define F16_CPU_RELAX() _mm_pause()
#else
#include <immintrin.h>
#define F16_CPU_RELAX() _mm_pause()
#endif

namespace bfuzed {
inline constexpr int kGenMaxQueue = 4;
inline constexpr int kGenMaxRows = kMaxWindowRows;   // rows of one window
// One enqueued cycle of a recorded schedule (GenStats::sched): its window size T, and above kSchedBits the largest window of the draft that sized it (0 = none).
using SchedCode = std::conditional_t<(kGenMaxRows < 16), uint8_t, uint16_t>;
inline constexpr int kSchedBits = kGenMaxRows < 16 ? 4 : 8;

struct GenRequest {
    int pos = 0;                          // position of the anchor token = tokens in the target state at the start
    int max_seq = 0;                      // no row is placed at a position >= max_seq
    int budget = 0;                       // tokens that may still be emitted (the first token of the turn is already out)
    int queue_depth = 2;                  // cycles in flight
    TokenGuard* guard = nullptr;          // the request's constraint: a lazy guard that may act in the next window waits for the cycles in flight (token_guard.hpp)
    const int32_t* stop_ids = nullptr;    // a stop token ends the generation and is not emitted
    int n_stop = 0;
    bool want_logits = false;             // dump mode: on_token receives the logits row that selected the token
    bool want_logprobs = false;           // on_token receives the log-probability record of the token (Port::logprob_row, when the port has one)
    bool trim = false;                    // size drafted windows from their own draft's confidences (block drafters)
    PromptLookup* lookup = nullptr;       // trim only: prompt lookup (its history holds every token before the anchor and the anchor)
    // Polled once per cycle: true = enqueue no more, let the cycles in flight finish and return with GenStats::paused set. The generation continues
    // with SpecRunner::resume. null = never pauses.
    std::function<bool()> pause;
    double stall_timeout_s = 20.0;        // no result for this long = device failure
    // optional trace of every accounted cycle : window size, rows kept, ms, drafter confidences
    std::function<void(int T, int n_keep, double ms, const float* conf, int n_conf, int dropped, int64_t misses)> on_cycle;   // dropped = rows the planner cut; misses = expert misses planned by the cycle (-1: unknown)
};

struct GenStats {
    uint64_t cycles = 0;                  // finished cycles that produced tokens
    uint64_t committed = 0;               // tokens emitted by the loop
    uint64_t cyc_k[kGenMaxRows + 1] = {}; // cycles per window size
    uint64_t tok_k[kGenMaxRows + 1] = {};
    double ms_k[kGenMaxRows + 1] = {};    // wall time per window size
    uint64_t pos_att[kGenMaxRows + 1] = {};   // draft position j = 1..kGenMaxRows - 1: tested / accepted
    uint64_t pos_acc[kGenMaxRows + 1] = {};
    uint64_t drafted_cycles = 0, drafted_committed = 0;
    uint64_t drafted = 0, kept = 0;       // tokens that drafts had put into the windows, and those of them that were emitted
    uint64_t discarded_cycles = 0;        // queued behind a stop token
    uint64_t wasted_drafts = 0;           // drafts paid for a window that was then trimmed to T = 1
    uint64_t lookup_cycles = 0, lookup_drafts = 0, lookup_accepted = 0;   // prompt-lookup windows, their drafts, the drafts committed
    double enqueue_ms = 0, emit_ms = 0, total_ms = 0;
    double draft_ms = 0, commit_ms = 0;   // sampled GPU time per drafted cycle (filled by the runner)
    int end_pos = 0;                      // anchor position after the last accounted cycle
    std::vector<SchedCode> sched;         // per enqueued cycle
    bool hit_stop = false;
    bool paused = false;                  // returned because GenRequest::pause asked for it (budget and positions are left)
};

// The log-probability record of row j of the cycle poll() returned last, for ports that keep them; null otherwise.
template <class Port>
const float* logprob_row_of(Port& port, int j) {
    if constexpr (requires { port.logprob_row(j); }) return port.logprob_row(j);
    else return nullptr;
}

template <class Port>
uint64_t recaptures_of(const Port& port) {
    if constexpr (requires { port.recaptures(); }) return port.recaptures();
    else return 0;
}

using OnToken = std::function<bool(int32_t, const float*)>;   // return false to stop (client gone)

template <class Port>
bool run_generation(Port& port, SpecController* ctl, const GenRequest& rq, const OnToken& on_token, GenStats& st, std::string& err) {
    using Clk = std::chrono::steady_clock;
    auto ms = [](Clk::time_point a, Clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    struct Slot {
        int T = 0;
        uint32_t ticket = 0;
        bool drafted_plain = false;
        int unused_drafts = 0;
        bool back_to_back = false;        // enqueued while the cycle before it was still in flight
        bool recaptured = false;          // window graphs were recaptured during enqueue (exclude one-time ~120 ms from timing)
        bool lookup = false;              // a prompt-lookup window: its drafts are the lookup's
        int match = 0;                    //       the match behind them
        double expect = 0.0;              //       its expected committed tokens
        Clk::time_point t_enq{};
    };
    Slot q[kGenMaxQueue];
    int head = 0, n_q = 0, rows_q = 0;
    const bool trim = rq.trim && ctl != nullptr;
    constexpr bool kLookupPort = requires(Port& p, AcceptOut& o, uint32_t& tk, std::string& e) {
        p.peek(0, o);
        p.draft_first(0u);
        p.enqueue_lookup(2, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), tk, e);
    };
    PromptLookup* const lookup = (kLookupPort && trim && rq.lookup && rq.lookup->on()) ? rq.lookup : nullptr;
    const int depth = std::clamp(rq.queue_depth, 1, kGenMaxQueue);
    uint32_t ahead = 0;                   // trim: ticket of the draft queued for the next window (0 = none)
    int ahead_max = 0;                    //       the largest window it covers
    int planned = 0;                      //       the statistics' choice for that window (0 = not made yet)
    bool planned_probe = false;           //       ... and whether it is a measurement (run as planned, not trimmed)
    uint64_t prev_misses = 0;             // AcceptOut::cum_misses of the previous record (0 / unset: the port has no counter)
    bool have_misses = false;
    int pos = rq.pos, emitted = 0;
    bool done = rq.budget <= 0;
    const auto t_begin = Clk::now();
    auto t_prev = t_begin;
    auto is_stop = [&](int32_t t) {
        for (int i = 0; i < rq.n_stop; ++i)
            if (rq.stop_ids[i] == t) return true;
        return false;
    };
    // spin until `ready()`, watching for device failures
    auto wait_for = [&](auto&& ready) -> bool {
        if (ready()) return true;
        const auto t_wait = Clk::now();
        uint32_t spins = 0;
        while (!ready()) {
            F16_CPU_RELAX();
            if ((++spins & 0x3FFu) == 0) {
                if (!port.healthy(err)) return false;
                if (ms(t_wait, Clk::now()) > rq.stall_timeout_s * 1000.0) {
                    err = "generation: no result from the device within the stall timeout";
                    return false;
                }
            }
        }
        return true;
    };

    for (;;) {
        const bool pausing = rq.pause && rq.pause();
        // ---- keep the queue full ----
        while (!done && !pausing && n_q < depth) {
            if (emitted + rows_q >= rq.budget) break;      // the cycles in flight might already use up the budget
            if (n_q > 0 && rq.guard && rq.guard->lazy() && !rq.guard->idle(rows_q + kGenMaxRows)) break;   // it must have seen every earlier token before it acts
            const int room = rq.max_seq - (pos + rows_q);
            if (room < 1) break;
            const int T_stat = planned ? planned : (ctl ? ctl->choose() : 1);
            const bool probe = planned ? planned_probe : (ctl && ctl->probing());
            planned = 0;
            const int limit = std::max(1, std::min({room, rq.budget - emitted - n_q, kGenMaxRows}));
            Slot s;
            int T = std::max(1, std::min(T_stat, limit));
            const bool trimmed = trim && T_stat > 1 && limit > 1 && !probe;
            // a probe runs its planned size; if its draft was queued ahead, enqueue() uses that draft
            const bool use_ahead = trim && T_stat > 1 && limit > 1 && probe && ahead != 0;
            if (use_ahead) T = std::max(1, std::min(T, ahead_max));
            int32_t lk_draft[kGenMaxRows] = {};
            float lk_conf[kGenMaxRows] = {};
            if (trimmed) {
                if (ahead == 0 && !port.draft_ahead(T_stat, ahead, ahead_max, err)) return false;
                // the draft is behind every window already queued: when it is there, so are their results
                if (!wait_for([&] { return port.conf_ready(ahead); })) return false;
                float c[kGenMaxRows - 1] = {};
                const int nc = port.conf(ahead, c);
                T = std::max(1, std::min(ctl->trim(c, nc, ahead_max), limit));
                if constexpr (kLookupPort) {
                    if (lookup && limit > 1) {
                        // the tokens of the windows in flight (their records are in: the draft ran behind them) follow the emitted history
                        int32_t pend[kGenMaxQueue * kGenMaxRows];
                        int np = 0;
                        for (int i = 0; i < n_q; ++i) {
                            AcceptOut po{};
                            if (!wait_for([&] { return port.peek(i, po); })) return false;
                            const int nk = std::clamp(static_cast<int>(po.n_keep), 0, kGenMaxRows);
                            for (int j = 0; j < nk; ++j) pend[np++] = po.tokens[j];
                        }
                        const PromptLookup::Pick pk = lookup->choose(pend, np, port.draft_first(ahead), c, nc, T, limit, *ctl, lk_draft, lk_conf);
                        if (pk.t >= 2) {
                            T = pk.t;
                            s.lookup = true;
                            s.match = pk.match;
                            s.expect = pk.expect;
                        }
                    }
                }
            }
            s.T = T;
            s.back_to_back = n_q > 0;
            s.t_enq = Clk::now();
            const uint64_t rec_before = recaptures_of(port);
            if constexpr (kLookupPort) {
                if (s.lookup) {
                    if (!port.enqueue_lookup(T, lk_draft, lk_conf, s.ticket, err)) return false;
                } else if (!port.enqueue(T, s.ticket, err)) {
                    return false;
                }
            } else if (!port.enqueue(T, s.ticket, err)) {
                return false;
            }
            s.recaptured = recaptures_of(port) != rec_before;
            st.sched.push_back(static_cast<SchedCode>(T | (((trimmed || use_ahead) ? ahead_max : 0) << kSchedBits)));
            if (trimmed || use_ahead) {
                s.drafted_plain = T == 1;
                s.ticket = ahead;                          // the draft that sized it (also when T == 1)
                // a lookup window may be wider than a chain drafter's draft: then this is negative, and the controller's cost sample of the size gets
                // the draft steps that window did not pay (CycleObs::unused_drafts), as if the drafter had drafted it
                s.unused_drafts = T > 1 ? ahead_max - T : 0;
            }
            ahead = 0;                                     // used, or dropped by a window that does not draft
            if (trim && T_stat > 1) {
                // plan the next window now and queue its draft right behind this one (a draft changes no target state)
                if (emitted + n_q + 1 < rq.budget && pos + n_q + 1 < rq.max_seq) {
                    planned = ctl->choose();
                    planned_probe = ctl->probing();
                    if (planned > 1 && !port.draft_ahead(planned, ahead, ahead_max, err)) return false;
                }
            }
            st.enqueue_ms += ms(s.t_enq, Clk::now());
            q[(head + n_q) % kGenMaxQueue] = s;
            ++n_q;
            rows_q += T;
        }
        if (n_q == 0) {
            st.paused = pausing && !done && emitted < rq.budget && pos < rq.max_seq;
            break;
        }

        // ---- wait for the oldest cycle ----
        AcceptOut out{};
        if (!wait_for([&] { return port.poll(out); })) return false;
        const auto t_done = Clk::now();
        const Slot s = q[head];
        head = (head + 1) % kGenMaxQueue;
        --n_q;
        rows_q -= s.T;
        const double wall = ms(t_prev, t_done);
        t_prev = t_done;
        int64_t delta_misses = -1;            // misses planned by this cycle: the controller prices the window rows from them
        if (out.cum_misses != 0 || have_misses) {
            if (have_misses && out.cum_misses >= prev_misses) delta_misses = static_cast<int64_t>(out.cum_misses - prev_misses);
            prev_misses = out.cum_misses;
            have_misses = true;
        }
        if (done) { ++st.discarded_cycles; continue; }

        const int n = std::clamp(static_cast<int>(out.n_keep), 0, s.T);
        // The planner dropped the window's rows >= n (AcceptOut::pad0 = T_eff) and the draft of row n still matched: that
        // position was never tested, so it is neither a hit nor a rejection (like a stop token at row n - 1)
        const bool truncated = out.pad0 != 0u && static_cast<int>(out.pad0) == n && n < s.T;
        pos += n;
        float conf[kGenMaxRows - 1] = {};
        const int n_conf = s.ticket ? port.conf(s.ticket, conf) : 0;
        bool cut = false;
        const int emitted_before = emitted;
        const auto t_emit = Clk::now();
        for (int j = 0; j < n; ++j) {
            const int32_t t = out.tokens[j];
            if (is_stop(t)) { done = true; cut = true; st.hit_stop = true; break; }
            const float* lg = nullptr;
            if (rq.want_logits) {
                lg = port.logits_row(j, err);
                if (!lg) return false;
            } else if (rq.want_logprobs) {
                lg = logprob_row_of(port, j);
            }
            ++emitted;
            if (lookup) lookup->append(t);
            const bool more = on_token(t, lg);
            if (!more || emitted >= rq.budget) { done = true; cut = true; break; }
        }
        st.emit_ms += ms(t_emit, Clk::now());

        const int got = emitted - emitted_before;
        st.cycles++;
        st.committed += static_cast<uint64_t>(got);
        st.cyc_k[s.T]++;
        st.tok_k[s.T] += static_cast<uint64_t>(got);
        st.ms_k[s.T] += wall;
        if (s.drafted_plain) st.wasted_drafts++;
        if (s.lookup && lookup) {
            // the lookup's rate learns from its own drafts: draft n - 1 was compared and refused unless the window ended on a stop token, the
            // budget or the planner's row cut
            const int acc = std::max(0, n - 1);
            lookup->observe(s.T, acc, s.match, n < s.T && !cut && !truncated);
            st.lookup_cycles++;
            st.lookup_drafts += static_cast<uint64_t>(s.T - 1);
            st.lookup_accepted += static_cast<uint64_t>(acc);
        }
        if (s.T > 1) {
            st.drafted_cycles++;
            st.drafted_committed += static_cast<uint64_t>(got);
            st.drafted += static_cast<uint64_t>((out.pad0 != 0u ? std::min(static_cast<int>(out.pad0), s.T) : s.T) - 1);                            // (rows that the planner dropped checked nothing)
            st.kept += static_cast<uint64_t>(std::min(got, std::max(n - 1, 0)));
            for (int j = 1; j <= s.T - 1; ++j) {
                if (j > n || ((cut || truncated) && j == n)) break;
                st.pos_att[j]++;
                if (n > j) st.pos_acc[j]++;
            }
        }
        if (rq.on_cycle) rq.on_cycle(s.T, n, wall, conf, n_conf, out.pad0 != 0u ? s.T - static_cast<int>(out.pad0) : 0, delta_misses);
        if (ctl) {
            CycleObs o;
            o.T = s.T;
            o.n_keep = n;
            o.cut = cut;
            o.truncated = truncated;
            o.conf = s.lookup ? nullptr : conf;
            o.n_conf = s.lookup ? 0 : n_conf;
            o.lookup = s.lookup;
            o.expect = s.lookup ? s.expect : -1.0;
            // device time of the cycle: completion to completion while the queue is full (exclude graph recaptures)
            o.ms = s.recaptured ? -1.0 : (s.back_to_back ? wall : (depth == 1 ? ms(s.t_enq, t_done) : -1.0));
            o.drafted_plain = s.drafted_plain;
            o.unused_drafts = s.unused_drafts;
            o.delta_misses = delta_misses;
            ctl->observe(o);
        }
    }
    st.end_pos = pos;
    st.total_ms += ms(t_begin, Clk::now());
    return true;
}

}  // namespace bfuzed
