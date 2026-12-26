// See batch_draft.hpp.
#include "runtime/batch_draft.hpp"

#include "draft/dflash2_gpu.hpp"
#include "draft/mtp_batch.hpp"
#include "draft/mtp_graph.hpp"
#include "runtime/controller.hpp"
#include "runtime/drafters.hpp"
#include "runtime/runner.hpp"
#include "runtime/window_engine.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace bfuzed {
namespace {
constexpr int kPassSlots = DFlash2Gpu::kPassSlots;
constexpr int kPasses = (kBatchMaxSlots + kPassSlots - 1) / kPassSlots;
constexpr int kListWords = DFlash2Gpu::kPassListWords;   // a pass's device list: its slots, its block's rows, its rows
}  // namespace

struct BatchDrafts::Impl {
    WindowEngine* we = nullptr;
    Drafters* drafters = nullptr;
    SpecRunner* runner = nullptr;
    std::unique_ptr<DFlash2Gpu> ctx[kBatchMaxSlots];
    std::unique_ptr<DraftTap> taps[kBatchMaxSlots];
    std::unique_ptr<SpecController> ctl;
    // side by side (BF16 drafter weights): one stream per slot for its draft
    cudaStream_t st[kBatchMaxSlots] = {};
    cudaEvent_t ev_fork = nullptr, ev_join[kBatchMaxSlots] = {};
    // the batched passes (FP8 drafter weights)
    bool pass = false;
    DFlash2SlotRefs* d_slots = nullptr;              // [kBatchMaxSlots]: each slot's anchor, committed length, context and record
    int32_t* d_lists = nullptr;                      // [kPasses][kListWords]: the slots of each pass of a round, its block's rows, its rows
    int list[kPasses][kPassSlots] = {};              // what the device lists hold
    int list_n[kPasses] = {};                        // ... how many (0: unknown)
    int list_b[kPasses] = {};                        // ... the block
    int block = DFlash2Gpu::kMaxT;                   // the block of the next round's passes (set_block)
    cudaGraphExec_t graph[kPasses][kPassSlots] = {}; // [pass][slots in it - 1]
    // the GPU time of a round's passes, one round in 16 timed (event pair queried without blocking), by the number of drafting slots
    cudaEvent_t t_a = nullptr, t_b = nullptr;
    bool t_pending = false;
    int t_slots = 0;
    uint64_t t_calls = 0;
    double t_sum[kBatchMaxSlots + 1] = {};
    uint64_t t_n[kBatchMaxSlots + 1] = {};
    // the MTP drafter (draft/mtp_batch.hpp): every slot's context, the round's chains, the windows' commit pass; a slot's drafts as its tap's inner drafter
    std::unique_ptr<MtpBatch> mtp;
    struct MtpSlotView final : Drafter {   // the drafts of one slot of the batch pass (the tap records them; nothing launches through it)
        MtpBatch* b = nullptr;
        int k = 0;
        bool capture_draft(int, cudaStream_t) override { return true; }
        void launch_draft(int, cudaStream_t) override {}
        void launch_commit(const int32_t*, int, cudaStream_t) override {}
        const int32_t* d_draft_tokens() const override { return b->d_tokens(k); }
        const float* d_draft_conf() const override { return b->d_conf(k); }
    };
    std::unique_ptr<MtpSlotView> views[kBatchMaxSlots];
};

BatchDrafts::BatchDrafts() : impl_(std::make_unique<Impl>()) {}

BatchDrafts::~BatchDrafts() {
    Impl& m = *impl_;
    if (m.drafters) m.drafters->set_prompt_target(nullptr);
    if (m.mtp) {   // the window engine and the drafters no longer reach it
        if (m.we) m.we->batch_set_commit_hook(nullptr);
        if (m.drafters) m.drafters->set_mtp_batch(nullptr);
    }
    for (auto& per_pass : m.graph)
        for (cudaGraphExec_t& g : per_pass)
            if (g) cudaGraphExecDestroy(g);
    for (int k = 0; k < kBatchMaxSlots; ++k) {   // the taps' graphs reference the contexts: taps first
        m.taps[k].reset();
        m.ctx[k].reset();
        if (m.st[k]) cudaStreamDestroy(m.st[k]);
        if (m.ev_join[k]) cudaEventDestroy(m.ev_join[k]);
    }
    if (m.ev_fork) cudaEventDestroy(m.ev_fork);
    if (m.t_a) cudaEventDestroy(m.t_a);
    if (m.t_b) cudaEventDestroy(m.t_b);
    if (m.d_slots) cudaFree(m.d_slots);
    if (m.d_lists) cudaFree(m.d_lists);
}

bool BatchDrafts::init_mtp(WindowEngine& we, Drafters& drafters, SpecRunner& runner, int slots, std::string& err) {
    Impl& m = *impl_;
    MtpDrafter* solo = drafters.mtp();
    if (!solo || !runner.draft_tap()) { err = "the run does not draft with MTP"; return false; }
    if (!we.batch_ready()) { err = "the batch windows are not initialised"; return false; }
    if (!we.batch_init_drafts(err, false)) return false;
    auto b = std::make_unique<MtpBatch>();
    if (!b->init(*solo, we, slots, err)) return false;
    m.we = &we;
    m.drafters = &drafters;
    m.runner = &runner;
    for (int k = 0; k < slots && k < kBatchMaxSlots; ++k) {   // every slot's records (slot 0 too: the solo path's tap is left to the solo path)
        auto v = std::make_unique<Impl::MtpSlotView>();
        v->b = b.get();
        v->k = k;
        auto t = std::make_unique<DraftTap>();
        if (!t->init(v.get(), 0, err)) return false;
        we.batch_set_slot_draft(k, b->d_tokens(k));
        m.views[k] = std::move(v);
        m.taps[k] = std::move(t);
    }
    const SpecController* sc = runner.controller();
    m.ctl = sc ? std::make_unique<SpecController>(*sc) : std::make_unique<SpecController>();
    m.ctl->set_price_listener(nullptr);   // the solo path's controller sets the planner's prices
    we.batch_set_commit_hook(b.get());
    drafters.set_mtp_batch(b.get());
    vram_bytes_ = b->vram_bytes();
    m.mtp = std::move(b);
    mtp_ = true;
    ready_ = true;
    return true;
}

bool BatchDrafts::init(WindowEngine& we, Drafters& drafters, SpecRunner& runner, int slots, std::string& err) {
    Impl& m = *impl_;
    ready_ = false;
    mtp_ = false;
    if (drafters.kind() == DraftKind::Mtp) return init_mtp(we, drafters, runner, slots, err);
    DFlash2Gpu* base = drafters.dflash();
    DraftTap* solo = runner.draft_tap();
    if (drafters.kind() != DraftKind::DFlash2 || !base || !solo) { err = "the run does not draft with DFlash2"; return false; }
    if (!we.batch_ready()) { err = "the batch windows are not initialised"; return false; }
    if (!we.batch_init_drafts(err)) return false;
    m.we = &we;
    m.drafters = &drafters;
    m.runner = &runner;
    const cudaStream_t s = we.stream();
    const auto t0 = std::chrono::steady_clock::now();
    m.pass = base->fp8();
    size_t bytes = 0;
    if (m.pass) {
        const size_t before = base->vram_bytes();
        if (!base->init_batch(err)) return false;
        bytes += base->vram_bytes() - before;
        if (cudaMalloc(reinterpret_cast<void**>(&m.d_slots), sizeof(DFlash2SlotRefs) * kBatchMaxSlots) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&m.d_lists), sizeof(int32_t) * kPasses * kListWords) != cudaSuccess ||
            cudaMemset(m.d_slots, 0, sizeof(DFlash2SlotRefs) * kBatchMaxSlots) != cudaSuccess ||
            cudaMemset(m.d_lists, 0, sizeof(int32_t) * kPasses * kListWords) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {   // the drafter's stream does not wait for the default stream: the zeros could land on slot 0's references
            err = "batch drafter: the pass tables could not be allocated";
            cudaGetLastError();
            return false;
        }
        DFlash2Gpu::set_slot_refs(m.d_slots, base->own_refs(), s);   // slot 0: the solo drafter's context and record
        if (cudaEventCreate(&m.t_a) != cudaSuccess || cudaEventCreate(&m.t_b) != cudaSuccess) {   // (no timing without them)
            cudaGetLastError();
            m.t_a = m.t_b = nullptr;
        }
    } else {
        if (cudaEventCreateWithFlags(&m.ev_fork, cudaEventDisableTiming) != cudaSuccess) { err = "batch drafter: event creation failed"; return false; }
        for (int k = 0; k < kBatchMaxSlots; ++k)
            if (cudaStreamCreateWithFlags(&m.st[k], cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.ev_join[k], cudaEventDisableTiming) != cudaSuccess) {
                err = "batch drafter: stream creation failed";
                return false;
            }
    }
    we.batch_set_slot_draft(0, solo->d_draft_tokens());
    for (int k = 1; k < slots && k < kBatchMaxSlots; ++k) {
        auto d = std::make_unique<DFlash2Gpu>();
        if (m.pass ? !d->init_context(*base, m.d_slots + k, err) : !d->init_shared(*base, err)) return false;
        const WindowEngine::BatchSlotRefs r = we.batch_slot_refs(k);
        if (!r.next_anchor || !r.kv_len || !r.pos0 || !r.aux || !r.n_keep) { err = "batch drafter: the slot's device records are missing"; return false; }
        DFlash2GpuBind b;
        b.d_anchor = r.next_anchor;
        b.d_ctx_len = r.kv_len;
        b.d_aux = r.aux;
        b.d_pos0 = r.pos0;
        d->bind(b);
        auto t = std::make_unique<DraftTap>();
        if (!t->init(d.get(), 7, err)) return false;
        if (!m.pass) {
            d->reset(s);
            if (!t->capture_draft(7, s)) { err = "batch drafter: draft graph capture failed"; return false; }
        }
        DFlash2Gpu* dp = d.get();
        auto record = [dp](const int32_t* n_keep, int T, bool, cudaStream_t st) { dp->launch_commit(n_keep, T, st); };
        if (!t->capture_commit(record, r.n_keep, s, err)) return false;
        if (m.pass) DFlash2Gpu::set_slot_refs(m.d_slots + k, d->own_refs(), s);   // no window yet: it comes with the slot's request
        bytes += d->vram_bytes();
        m.ctx[k] = std::move(d);
        m.taps[k] = std::move(t);
        we.batch_set_slot_draft(k, m.taps[k]->d_draft_tokens());
    }
    int graphs = 0;
    if (m.pass) {   // one graph per pass and number of slots in it: the table and the lists make it serve any slots
        for (int p = 0; p < kPasses; ++p)
            for (int n = 1; n <= kPassSlots && p * kPassSlots + n <= std::max(slots, 1); ++n) {
                cudaGraph_t graph = nullptr;
                cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                if (e == cudaSuccess) {
                    base->enqueue_draft_batch(m.d_slots, m.d_lists + p * kListWords, n, s);
                    e = cudaStreamEndCapture(s, &graph);
                }
                if (e == cudaSuccess) e = cudaGraphInstantiate(&m.graph[p][n - 1], graph, 0);
                if (graph) cudaGraphDestroy(graph);
                if (e != cudaSuccess) {
                    err = std::string("batch drafter: pass graph: ") + cudaGetErrorString(e);
                    cudaGetLastError();
                    return false;
                }
                ++graphs;
            }
    }
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("batch drafter: ") + cudaGetErrorString(ce); return false; }
    const SpecController* sc = runner.controller();
    m.ctl = sc ? std::make_unique<SpecController>(*sc) : std::make_unique<SpecController>();
    m.ctl->set_price_listener(nullptr);   // the solo path's controller sets the planner's prices
    vram_bytes_ = bytes;
    if (m.pass)
        console::detail("  [batch] every request of a batch drafts: one DFlash2 pass for up to %d requests (%d graphs, %.1f MiB of pass scratch and %d slot records, %.0f ms); "
                     "a slot's drafter window comes from the pool with its request (%.0f MiB)\n",
                     kPassSlots, graphs, static_cast<double>(bytes) / 1048576.0, slots - 1,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                     static_cast<double>(10 * DFlash2Gpu::kRingLayerBytes) / 1048576.0);
    else
        console::detail("  [batch] every request of a batch drafts: %d DFlash2 context%s on the shared weights (%.1f MiB)\n", slots - 1, slots == 2 ? "" : "s",
                     static_cast<double>(bytes) / 1048576.0);
    ready_ = true;
    return true;
}

DraftTap* BatchDrafts::tap(int slot) const {
    if (!ready_ || slot < 0 || slot >= kBatchMaxSlots) return nullptr;
    if (slot == 0 && !mtp_) return impl_->runner->draft_tap();
    return impl_->taps[slot].get();
}

bool BatchDrafts::pooled() const { return ready_ && !mtp_ && impl_->pass; }

void BatchDrafts::begin(int slot, int32_t anchor, int pos, cudaStream_t s) {
    if (mtp()) impl_->mtp->begin(slot, anchor, pos, s);
}

void BatchDrafts::settle(const int* slots, int n, cudaStream_t s) {
    if (mtp()) impl_->mtp->settle(slots, n, s);
}

void BatchDrafts::settle_solo(cudaStream_t s) {
    if (!mtp()) return;
    DraftTap* t = impl_->runner->draft_tap();
    if (t && t->pending())
        if (MtpDrafter* d = impl_->drafters->mtp()) d->restore_tail(s);
    if (t) t->new_sequence();
}

void BatchDrafts::bind_ring(int slot, uint16_t* const k[5], uint16_t* const v[5], cudaStream_t s, bool keep) {
    Impl& m = *impl_;
    if (!pooled() || slot < 1 || slot >= kBatchMaxSlots || !m.ctx[slot]) return;
    m.ctx[slot]->bind_ring(k, v, s, keep);
    DFlash2Gpu::set_slot_refs(m.d_slots + slot, m.ctx[slot]->own_refs(), s);
}

void BatchDrafts::unbind_ring(int slot, cudaStream_t s) {
    Impl& m = *impl_;
    if (!pooled() || slot < 1 || slot >= kBatchMaxSlots || !m.ctx[slot]) return;
    m.ctx[slot]->unbind_ring();
    DFlash2Gpu::set_slot_refs(m.d_slots + slot, m.ctx[slot]->own_refs(), s);
}

void BatchDrafts::launch(const int* slots, const bool* want, int n, cudaStream_t s, uint32_t* tickets, const int* k) {
    Impl& m = *impl_;
    if (mtp_) {   // the round's chains (a pass a step), then each slot's record of its drafts
        int ks[kBatchMaxSlots], kk[kBatchMaxSlots], at[kBatchMaxSlots];
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            tickets[i] = 0;
            const int sl = slots[i];
            if (!want[i] || sl < 0 || sl >= kBatchMaxSlots || !m.taps[sl] || cnt >= kBatchMaxSlots) continue;
            ks[cnt] = sl;
            kk[cnt] = std::clamp(k ? k[i] : 1, 1, kMtpMaxK);
            at[cnt] = i;
            ++cnt;
        }
        if (cnt == 0) return;
        m.mtp->draft(ks, kk, cnt, s);
        DraftTapBatch tb;
        tb.n = cnt;
        for (int j = 0; j < cnt; ++j) {
            DraftTap* t = m.taps[ks[j]].get();
            tb.tok[j] = m.mtp->d_tokens(ks[j]);
            tb.conf[j] = m.mtp->d_conf(ks[j]);
            tickets[at[j]] = t->note_draft(&tb.rec[j], &tb.confs);
            tb.ticket[j] = tickets[at[j]];
            tb.n_conf[j] = kk[j];
        }
        launch_draft_tap_batch(tb, s);
        cudaStreamQuery(s);   // WDDM: submit now, the host waits for these drafts
        return;
    }
    if (!m.pass) {
        cudaEventRecord(m.ev_fork, s);
        for (int i = 0; i < n; ++i) {
            tickets[i] = 0;
            const int k = slots[i];
            DraftTap* t = want[i] ? tap(k) : nullptr;
            if (!t || k < 0 || k >= kBatchMaxSlots) continue;
            cudaStreamWaitEvent(m.st[k], m.ev_fork, 0);
            t->launch_draft(7, m.st[k]);
            tickets[i] = t->drafts();
            cudaEventRecord(m.ev_join[k], m.st[k]);
            cudaStreamWaitEvent(s, m.ev_join[k], 0);
        }
        for (int k = 0; k < kBatchMaxSlots; ++k) cudaStreamQuery(m.st[k]);   // WDDM: submit now, the host waits for these drafts
        cudaStreamQuery(s);
        return;
    }
    int ks[kBatchMaxSlots], at[kBatchMaxSlots];
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        tickets[i] = 0;
        const int k = slots[i];
        if (!want[i] || k < 0 || k >= kBatchMaxSlots || !tap(k) || (k > 0 && (!m.ctx[k] || !m.ctx[k]->ring_bound())) || cnt >= kBatchMaxSlots) continue;
        ks[cnt] = k;
        at[cnt] = i;
        ++cnt;
    }
    if (cnt == 0) return;
    auto run_pass = [&](int p, const int* list, int c) {   // the pass's slots are written only when they changed (a pass queued earlier read the old ones)
        if (m.list_n[p] != c || m.list_b[p] != m.block || !std::equal(list, list + c, m.list[p])) {
            DFlash2Gpu::set_pass_list(m.d_lists + p * kListWords, list, c, s, m.block);
            std::copy(list, list + c, m.list[p]);
            m.list_n[p] = c;
            m.list_b[p] = m.block;
        }
        cudaGraphLaunch(m.graph[p][c - 1], s);
    };
    if (m.t_pending && cudaEventQuery(m.t_b) == cudaSuccess) {   // the last timed round's passes
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, m.t_a, m.t_b) == cudaSuccess) {
            m.t_sum[m.t_slots] += ms;
            ++m.t_n[m.t_slots];
        }
        m.t_pending = false;
    }
    cudaGetLastError();
    const bool timed = m.t_a && !m.t_pending && (m.t_calls++ % 16) == 0;
    if (timed) cudaEventRecord(m.t_a, s);
    for (int p = 0, i0 = 0; i0 < cnt; ++p, i0 += kPassSlots) run_pass(p, ks + i0, std::min(kPassSlots, cnt - i0));
    if (timed) {
        cudaEventRecord(m.t_b, s);
        m.t_pending = true;
        m.t_slots = cnt;
    }
    DraftTapBatch tb;
    tb.n = cnt;
    for (int j = 0; j < cnt; ++j) {
        DraftTap* t = tap(ks[j]);
        tb.tok[j] = t->d_draft_tokens();
        tb.conf[j] = t->d_draft_conf();
        tickets[at[j]] = t->note_draft(&tb.rec[j], &tb.confs);
        tb.ticket[j] = tickets[at[j]];
    }
    tb.confs = std::min(tb.confs, m.block - 1);   // a round's shorter blocks make fewer drafts: the records say how many
    launch_draft_tap_batch(tb, s);
    cudaStreamQuery(s);   // WDDM: submit now, the host waits for these drafts
}

DFlash2Gpu* BatchDrafts::context(int slot) const {
    if (!ready_ || slot < 1 || slot >= kBatchMaxSlots) return nullptr;
    return impl_->ctx[slot].get();
}

void BatchDrafts::move_to_primary(int slot, cudaStream_t s) {
    Impl& m = *impl_;
    if (mtp()) {
        if (slot >= 1 && slot < kBatchMaxSlots) {
            m.mtp->move_to_primary(slot, s);
            if (DraftTap* t = m.runner->draft_tap()) t->new_sequence();   // the solo path's next commit is that of the context it got
        }
        return;
    }
    if (!ready_ || slot < 1 || slot >= kBatchMaxSlots || !m.ctx[slot]) return;
    if (DFlash2Gpu* base = m.drafters->dflash()) {
        base->copy_context_from(*m.ctx[slot], s);
        if (m.pass) cudaStreamSynchronize(s);   // the slot's window is pool pages that go back with its state right after this
    }
}

SpecController& BatchDrafts::controller() { return *impl_->ctl; }

void BatchDrafts::set_block(int rows) { impl_->block = std::clamp(rows, 2, static_cast<int>(DFlash2Gpu::kMaxT)); }

double BatchDrafts::pass_ms(int slots, uint64_t* samples) const {
    const Impl& m = *impl_;
    if (m.mtp) return m.mtp->pass_ms(slots, samples);
    const int k = std::clamp(slots, 0, kBatchMaxSlots);
    if (samples) *samples = m.t_n[k];
    return m.t_n[k] ? m.t_sum[k] / static_cast<double>(m.t_n[k]) : 0.0;
}

}  // namespace bfuzed
