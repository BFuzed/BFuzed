// SpecRunner. See runner.hpp.
#include "runner.hpp"

#include "controller.hpp"
#include "draft_tap.hpp"
#include "drafters.hpp"
#include "window_engine.hpp"
#include "logprobs.hpp"
#include "../model_loader.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace bfuzed {
namespace {
// gen_loop.hpp Port over the window engine
struct WindowPort {
    WindowEngine& we;
    DraftTap* tap;     // null without a drafter

    bool enqueue(int T, uint32_t& ticket, std::string& err) {
        if (!we.enqueue_cycle(T, tap, err)) return false;      // T == 1 with a drafter: no draft, context append only
        ticket = (T > 1 && tap) ? tap->drafts() : 0u;
        return true;
    }
    bool poll(AcceptOut& out) {
        if (!we.poll(out)) return false;
        last_seq = out.seq;
        return true;
    }
    const float* logprob_row(int j) {
        const float* rec = we.logprob_record(last_seq);
        return rec ? rec + static_cast<size_t>(j) * kLogprobStride : nullptr;
    }
    uint32_t last_seq = 0;
    int conf(uint32_t ticket, float* c) { return tap ? tap->read(ticket, c) : 0; }
    const float* logits_row(int j, std::string& err) {
        const float* p = we.polled_logits();
        if (!p) { err = "SpecRunner: the engine keeps no host logits"; return nullptr; }
        return p + static_cast<size_t>(j) * kVocabSize;
    }
    bool healthy(std::string& err) { return we.check(err); }
    bool draft_ahead(int T, uint32_t& ticket, int& max_T, std::string&) {
        // a block drafter costs the same for any k, so it drafts all it can; a chain drafts what the planned window needs
        const int k = block ? k_max : std::clamp(T - 1, 1, k_max);
        tap->draft_ahead(k, we.stream());
        cudaStreamQuery(we.stream());                          // WDDM: submit now, the host waits for this draft
        ticket = tap->drafts();
        max_T = k + 1;
        return true;
    }
    bool conf_ready(uint32_t ticket) { return tap->ready(ticket); }
    // prompt lookup (gen_loop.hpp): the records of the windows in flight, the drafter's first draft, a window on host drafts
    bool peek(int i, AcceptOut& out) const { return we.peek(i, out); }
    int32_t draft_first(uint32_t ticket) const { return tap ? tap->first_token(ticket) : -1; }
    bool enqueue_lookup(int T, const int32_t* drafts, const float* conf, uint32_t& ticket, std::string& err) {
        if (!we.enqueue_cycle(T, tap, err, drafts, conf)) return false;
        ticket = (T > 1 && tap) ? tap->drafts() : 0u;
        return true;
    }
    uint64_t recaptures() const { return we.stats().recaptures; }
    int k_max = 7;
    bool block = true;
};

}  // namespace

struct SpecRunner::Impl {
    WindowEngine* we = nullptr;
    SpecOptions opt;
    DraftBegin begin;
    DraftTap tap;
    bool drafting = false;
    std::unique_ptr<SpecController> ctl;
    ControllerConfig cc;
    std::vector<float> first_logits;
    // prompt lookup beside the drafter (--suffix-draft): its index follows the turn's history and carries over to the next turn when that extends
    // it (a conversation); its acceptance rates live as long as the engine, as the controller's
    std::unique_ptr<PromptLookup> lookup;
};

SpecRunner::SpecRunner() : impl_(std::make_unique<Impl>()) {}
SpecRunner::~SpecRunner() = default;

bool SpecRunner::drafting() const { return impl_->drafting; }

DraftTap* SpecRunner::draft_tap() { return impl_->drafting ? &impl_->tap : nullptr; }
PromptLookup* SpecRunner::lookup() { return impl_->drafting && impl_->lookup && impl_->lookup->on() ? impl_->lookup.get() : nullptr; }
const SpecController* SpecRunner::controller() const { return impl_->ctl.get(); }
const SpecOptions& SpecRunner::options() const { return impl_->opt; }

const char* SpecRunner::label() const {
    if (!impl_->drafting) return "none";
    return impl_->opt.kind == DraftKind::Mtp ? "MTP" : "DFlash2";
}

bool SpecRunner::init(WindowEngine& we, Drafters* drafters, const SpecOptions& opt, std::string& err) {
    Drafter* drafter = drafters ? drafters->get() : nullptr;
    SpecOptions o = opt;
    o.kind = drafter ? drafters->kind() : DraftKind::None;
    DraftBegin begin;
    if (drafter) begin = [drafters](int32_t anchor, int pos, cudaStream_t s) { drafters->begin(anchor, pos, s); };
    if (!init(we, drafter, std::move(begin), o, err)) return false;
    if (!impl_->drafting) return true;
    auto record = [drafters](const int32_t* d_n_keep, int T, bool drafted, cudaStream_t s) {
        drafters->record_commit(d_n_keep, T, drafted, s);
    };
    // fused commit graphs (target commit + drafter commit, one linear graph): launched by WindowEngine::enqueue_cycle via the tap
    WindowEngine* wep = &we;
    auto target = [wep](int T, cudaStream_t s) { wep->record_commit(T, s); };
    return impl_->tap.capture_commit(record, we.refs().n_keep, we.stream(), err, target);
}

bool SpecRunner::init(WindowEngine& we, Drafter* drafter, DraftBegin begin, const SpecOptions& opt, std::string& err) {
    Impl& m = *impl_;
    m.we = &we;
    m.opt = opt;
    m.opt.k_max = std::clamp(opt.k_max, 1, 7);
    m.begin = std::move(begin);
    m.drafting = drafter != nullptr && opt.kind != DraftKind::None;
    if (!m.drafting) return true;
    const bool mtp = m.opt.kind == DraftKind::Mtp;
    if (!m.tap.init(drafter, mtp ? 0 : 7, err)) return false;
    if (!m.tap.capture_draft(m.opt.k_max, we.stream())) { err = "SpecRunner: draft graph capture failed"; return false; }
    ControllerConfig& cc = m.cc;
    cc.t_max = m.opt.k_max + 1;
    cc.fixed_t = opt.fixed_k > 0 ? std::min(opt.fixed_k, m.opt.k_max) + 1 : (opt.fixed_k < 0 ? 1 : 0);
    if (opt.miss_ms > 0.0) cc.miss_ms = opt.miss_ms;
    if (opt.file_ms > 0.0) cc.file_ms = opt.file_ms;
    if (mtp) { cc.prior_draft_ms = 0.1; cc.prior_draft_row_ms = 0.33; }   // MTP: 0.41 / 0.71 / 1.03 ms for k = 1 / 2 / 3
    else { cc.prior_draft_ms = 0.72; cc.prior_draft_row_ms = 0.0; }      // DFlash2: 0.63 draft + commit
    m.ctl = std::make_unique<SpecController>(cc);
    // prompt lookup decides at the confidence trim's point (gen_loop.hpp), for DFlash2 and MTP alike. Its index grows with the history it holds, up to
    // the longest context the engine takes.
    if (m.opt.suffix_draft > 0) m.lookup = std::make_unique<PromptLookup>(m.opt.suffix_draft, (size_t{1} << 20) + 4096);
    we.set_miss_cost_us(static_cast<float>(m.ctl->miss_cost_us()));   // the planner's row-cut decision starts from the controller's prices ...
    we.set_file_cost_us(static_cast<float>(m.ctl->file_cost_us()));
    WindowEngine* const wep = &we;
    m.ctl->set_price_listener([wep](double miss_us, double file_us) {   // ... and then follows the measured token time
        wep->set_miss_cost_us(static_cast<float>(miss_us));
        wep->set_file_cost_us(static_cast<float>(file_us));
    });
    return true;
}

bool SpecRunner::generate(const SpecRequest& rq, const OnToken& on_token, GenStats& st, std::string& err) {
    Impl& m = *impl_;
    st = GenStats{};
    st.end_pos = rq.pos;
    struct EndOfRequest {   // whichever way the turn ends, unless it is only paused: nothing of the request may stay bound to the engine
        WindowEngine& we;
        const GenStats& st;
        ~EndOfRequest() { if (!st.paused) we.end_request(); }
    } end_of_request{*m.we, st};
    if (rq.max_new <= 0) return true;

    int budget = rq.max_new;
    int32_t first = -1;   // a new turn's first token (from the prefill)
    if (rq.resume) {   // continue a paused turn: the accept state, the controller and the drafter context are as the pause left them
        if (!m.we->begin(rq.anchor, rq.pos, rq.prev0, rq.prev1, err)) return false;
    } else {
        WindowRequest wr;
        wr.sampling = rq.sampling;
        wr.history = rq.prompt;
        wr.n_history = rq.n_prompt;
        wr.prompt_len = rq.n_prompt;
        wr.stop_ids = rq.stop_ids;
        wr.n_stop = rq.n_stop;
        wr.max_new = rq.max_new;
        wr.want_logits = rq.want_logits;
        wr.guard = rq.guard;
        wr.logprob_top = rq.logprob_top;
        if (!m.we->start_request(wr, first, err)) return false;
        for (int i = 0; i < rq.n_stop; ++i) {
            if (rq.stop_ids[i] == first) {
                st.hit_stop = true;
                return true;
            }
        }
        const float* first_lg = nullptr;
        if (rq.want_logits) {
            m.first_logits.resize(kVocabSize);
            if (cudaMemcpy(m.first_logits.data(), m.we->refs().logits, kVocabSize * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "SpecRunner: copying the first logits failed";
                return false;
            }
            first_lg = m.first_logits.data();
        }
        if (rq.logprob_top >= 0) first_lg = m.we->logprob_record(1);
        if (!on_token(first, first_lg) || rq.max_new == 1) return true;

        if (m.drafting && m.begin) m.begin(first, rq.pos, m.we->stream());
        if (!m.we->begin(first, rq.pos, err)) return false;

        budget = rq.max_new - 1;
    }

    GenRequest gq;
    gq.pos = rq.pos;
    gq.max_seq = rq.max_seq;
    gq.budget = budget;
    gq.pause = rq.pause;
    gq.queue_depth = m.opt.queue_depth;
    gq.guard = rq.guard;
    gq.stop_ids = rq.stop_ids;
    gq.n_stop = rq.n_stop;
    gq.want_logits = rq.want_logits;
    gq.want_logprobs = rq.logprob_top >= 0;
    gq.trim = m.opt.trim && m.drafting && m.opt.fixed_k == 0;
    bool lookup = m.lookup != nullptr;
    if (lookup && gq.trim) {
        // the history up to the anchor: a new turn's prompt and its first token; a continued turn's prompt is its whole history (prompt + emitted)
        m.lookup->begin(rq.prompt, rq.prompt ? rq.n_prompt : 0);
        if (!rq.resume) m.lookup->append(first);
        gq.lookup = m.lookup.get();
    }
    if (m.drafting && !rq.resume) {
        m.ctl->new_sequence();
        m.tap.new_sequence();
    }
    bool own_times = !rq.resume;
    if (m.drafting && own_times) m.tap.reset_timers();
    WindowPort port{*m.we, m.drafting ? &m.tap : nullptr};
    port.k_max = m.opt.k_max;
    port.block = m.opt.kind != DraftKind::Mtp;
    const bool ok = run_generation(port, m.drafting ? m.ctl.get() : nullptr, gq, on_token, st, err);
    m.we->drain();
    if (m.drafting) {
        st.draft_ms = m.tap.draft_ms() * static_cast<double>(st.drafted_cycles);
        st.commit_ms = m.tap.commit_ms() * static_cast<double>(st.cycles);
    }
    return ok;
}

}  // namespace bfuzed
