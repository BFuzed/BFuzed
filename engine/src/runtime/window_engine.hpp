#pragma once
// WindowEngine is THE forward path after integration: plain decode = T=1 cycles, speculative verify = T=B cycles, all from
// one graph per T built only from window ops (window/window_ops.hpp), the planner (cache/expert_pool.hpp), paged KV in the VRAM
// pool (memory/vram_pool.hpp, kv/paged_kv.hpp) and the deferred-commit state (state/session_state.hpp).
//
// Cycle (everything enqueued by the host on one stream; no host wait inside or between cycles):
//   [drafter.launch_draft(T-1)]      optional: writes draft tokens (device) from the device anchor
//   [gather]                         rows = {anchor, draft[0..T-2]} gathered ON THE DEVICE: tokens, embeddings, window start
//                                    position; the tokens also go to the mapped record the PLE feeder thread polls
//   [window graph T]                 layer 0, PLE-wait node (flag set by the PLE feeder), layers 1..39, final LM
//                                    -> logits[T][V], argmax[T]
//   [accept]                         runtime/accept_sample (greedy: 1 launch; sampling: 3), plain launches so that the sampling
//                                    parameters are not baked into the window graphs -> AcceptOut to device + the mapped ring
//   [commit graph T]                 gdn_commit_all, qsa_commit_all, ple_commit, ExpertPool::commit_stats, kv_len += n_keep
//                                    (T == 1: in-place GDN and the other commits inside the window graph; only kv_len here)
//   [drafter.launch_commit(n_keep)]  optional: drafter context append
// The next anchor stays on the device, so the host may enqueue several cycles ahead (queue depth Q). The host learns results only
// by polling the mapped ring (AcceptOut.seq). KV pages are grown between cycles by the host (VramPool::ensure_kv, stream-ordered)
// with a margin of >= Q * 8 tokens. Graph budget: the host's cudaGraphLaunch of a cycle takes less than half of that cycle's time on the
// card, so queueing ahead hides it. WindowEngineStats reports node counts and launch times per T.
//
// Typical use:
//   init(i, err)                      once, after the expert cache has its device tables
//   set_request(r, err)               per request: sampling, history, stop tokens, budget
//   begin(anchor, pos, err)           after prefill left committed state + KV for positions < pos
//   enqueue_cycle(T, drafter, err)*   up to kWinMaxQueued ahead
//   poll(out)                         next finished cycle, in order
//   drain()                           end of generation
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "kv/paged_kv.hpp"
#include "kv/rope_map.hpp"
#include "memory/integrity_scrub.hpp"
#include "runtime/spec_runner.hpp"
#include "sampler.hpp"

namespace bfuzed {
struct LoadedModel;
class VramPool;
class ExpertCache;
class PleReader;

inline constexpr int kWinMaxQueued = 32;   // cycles enqueued and not yet polled

struct WindowEngineStats {
    uint64_t cycles = 0, tokens = 0;
    double gpu_ms_window[9] = {};    // per T, measured with events off the hot path (sampled)
    uint64_t gpu_n[9] = {};          // samples behind gpu_ms_window (running mean)
    int graph_nodes[9] = {};
    double launch_us[9] = {};        // host cudaGraphLaunch time per T (window graph; running mean)
    uint64_t launches[9] = {};
    uint64_t recaptures = 0;         // full window-graph recaptures (one-time ~120 ms events excluded from controller timing)
    // The PLE wait node, per window class (0: T == 1, 1: T > 1), read back at drain(): window count, windows that found the rows not
    // yet staged, mean / max time the node ran (GPU idle), mean gather-publish -> rows-staged latency, mean gather-publish -> node start
    // (the layer-0 cover). Times in microseconds.
    struct PleWait {
        uint64_t n = 0, blocked = 0;
        double wait_us = 0, wait_max_us = 0, lat_us = 0, cover_us = 0;
    } ple_wait[2];
};

namespace peer { class PeerTier; class PeerScrub; class PeerAdapt; }

struct WindowEngineInit {
    const LoadedModel* model = nullptr;
    ExpertCache* cache = nullptr;          // exclusive tiers + freq eviction, init_device() done
    PleReader* ple = nullptr;
    // committed sequence state, the engine's layouts (prefill writes the same buffers)
    float* gdn_rec = nullptr;              // [30][524288]
    float* gdn_conv = nullptr;             // [30][3 * 8192]
    float* idx_tail = nullptr;             // [10][4][128]
    float* ple_hist = nullptr;             // [8192][9]
    KvView kv;                             // contiguous or paged
    VramPool* kv_pool = nullptr;           // paged: grown between cycles (margin >= kWinMaxQueued * 8 tokens)
    const float* rope_cos = nullptr;       // [max_seq][32]
    const float* rope_sin = nullptr;
    const RopeMap* rope_map = nullptr;     // rotary positions of the primary sequence (null: the cell index)
    int max_seq = 0;
    bool admit = false;                    // planner admission control
    float* d_logits = nullptr;             // [max(8, batch_rows)][vocab], owned by the caller
    // Rows of the widest batch window this engine runs (8 .. kBatchMaxRows; batch_window_rows: every slot's whole segment side by side, up
    // to the widest window the expert side takes). The window buffers (arena, logits, GDN / QSA / PLE scratch, the HC exchange tiles) are sized for
    // it; 8 = one slot's window = the solo sizes (a request alone loses nothing).
    int batch_rows = 8;
    uint16_t* d_aux = nullptr;             // optional [8][5 * 2048] BF16: DFlash2 taps of every window row
    cudaStream_t stream = nullptr;         // stream of every cycle (the caller's prefill stream); null = the engine creates one
    // Runtime integrity scrub: CRC32C of the RAM-tier / VRAM experts and the dense weights against the model's sidecar, on
    // background threads; a confirmed damaged blob is repaired from the model file at the top of the next cycle (streams drained).
    // `enabled` = false: nothing starts. Events go to `on_event` (null = the details of util/console.hpp).
    ScrubOptions scrub;
    // Quiescent-point work of the memory contract (dynamic VRAM): `memory_pending` is polled before every cycle (one relaxed load);
    // when it says yes, every stream is drained and `memory_resize(stream)` runs, then the cycle goes on.
    std::function<bool()> memory_pending;
    std::function<void(cudaStream_t)> memory_resize;
    std::function<std::string()> external_error;   // polled by check(): a non-empty text fails the run (SSD tier read errors)
    // Speculative-row early truncation (cache/plan_body.cuh). lambda > 0 arms the planner's forward-looking dead_from
    // decision (weight of the value of a speculative row against the expert misses it is projected to cost; 0 = off, the graphs are then
    // byte-identical to before). t_tok_ms = the time one committed token is worth (baked into the graphs).
    float dead_from_lambda = 0.0f;
    float t_tok_ms = 4.0f;
    // Second-GPU expert tier (null: none): the experts it owns are computed by the peer card through the ring; every window graph then
    // publishes the layer's ring after the planner and combines with win_combine_peer.
    peer::PeerTier* peer = nullptr;
    peer::PeerAdapt* peer_adapt = nullptr;   // its placement rounds, at the same quiescent point
    peer::PeerScrub* peer_scrub = nullptr;   // its integrity scrub: a confirmed damaged blob is rewritten at the top of a cycle
};

class TokenGuard;   // serve/token_guard.hpp

struct WindowRequest {
    SamplingParams sampling;
    const int32_t* history = nullptr;      // prompt + every token emitted so far; history[n_history - 1] is the anchor
    size_t n_history = 0;
    size_t prompt_len = 0;
    const int32_t* stop_ids = nullptr;     // <= 16
    int n_stop = 0;
    int max_new = 0x7FFFFFFF;              // tokens the cycles may still emit (stop tokens not counted)
    uint64_t rng_draws = 0;                // 64-bit draws the host sampler already took from this seed
    bool want_logits = false;              // also copy every cycle's logits to the host
    TokenGuard* guard = nullptr;           // constrains the request's tokens (a grammar); null = unconstrained. Must outlive the request
    int logprob_top = -1;                  // >= 0: log probabilities of every emitted token with that many candidates (0..20); -1 = off
};

// Device values a drafter reads (fixed for the lifetime of the engine).
struct WindowDeviceRefs {
    const int32_t* next_anchor = nullptr;  // anchor of the next cycle (= AcceptOut::next_anchor)
    const int32_t* n_keep = nullptr;       // committed rows of the last cycle
    const int32_t* kv_len = nullptr;       // committed length
    const int32_t* pos0 = nullptr;         // start position of the current window
    const float* R = nullptr;              // [8][8192] residual rows of the current window (MTP drafter)
    const uint16_t* aux = nullptr;         // [8][5 * 2048] DFlash2 taps (WindowEngineInit::d_aux)
    const float* logits = nullptr;         // [8][vocab]
    const int32_t* argmax = nullptr;       // [8]
    const uint16_t* embed_mapped = nullptr;// device alias of the host embedding table [vocab][2048]
};

// ---- Batch family: windows whose rows belong to several sequences (runtime/window_engine_batch.cpp) ----
// A "slot" is one sequence's state. The batch windows read and write every slot's state through device tables, so one captured graph (keyed by
// the row count) serves any composition. Phase 1: one row per sequence per cycle, no drafter. The solo path is untouched: with one request
// in the primary slot the solo graphs run.
inline constexpr int kBatchMaxSlots = 8;
struct BatchSlotInit {
    float* gdn_rec[30] = {};      // [128][32][128] fp32 per GDN layer (layer l of the state, any address)
    float* gdn_conv[30] = {};     // [3][8192] fp32 per GDN layer
    float* idx_tail = nullptr;    // [10][4][128]
    float* ple_hist = nullptr;    // [8192][9]
    const RopeMap* rope = nullptr;// the slot's rotary positions (null: the cell index)
    KvView kv;                    // the slot's tiered KV (its tables are what the window kernels read)
    std::function<bool(int tokens, cudaStream_t, std::string&)> ensure_kv;   // grows the slot's KV pages (host, between windows)
};
struct QsaBatchSlot;     // kv/kv_batch.hpp
struct QsaBatchTab;
struct QsaBatchScratch;  // window/qsa_batch.hpp
// A batch window as a batch drafter's commit reads it (device; valid until the next window's gather on the engine stream): its segments, its input
// tokens, its final residual rows and the rows each segment kept.
struct BatchWindowView {
    const QsaBatchTab* tab = nullptr;     // the window's segments
    const int32_t* tokens = nullptr;      // [rows] the window's input tokens (each segment's anchor, then its drafts)
    const float* R = nullptr;             // [rows][8192] the window's final residual rows
    const int32_t* keep = nullptr;        // [segments] the rows each segment kept
    int rows = 0, n_seg = 0;
    bool drafted = false;
};
// A batch drafter whose contexts take the rows of every batch window in one pass (the MTP drafter's commit, draft/mtp_batch.hpp).
class BatchCommitHook {
public:
    virtual ~BatchCommitHook() = default;
    virtual void batch_commit(const BatchWindowView& v, cudaStream_t s) = 0;
};

class WindowEngine {
public:
    WindowEngine();
    ~WindowEngine();
    WindowEngine(const WindowEngine&) = delete;
    WindowEngine& operator=(const WindowEngine&) = delete;

    bool init(const WindowEngineInit& i, std::string& err);   // allocates, captures the graphs, starts the PLE feeder
    void release();
    // Device bytes of the window buffers that grow with the rows of the widest batch window (arena, arg-max, GDN replay scratch, QSA temporaries at
    // this context, the HC exchange tiles, the expert intermediate, the batch PLE scratch and indexer keys): the VRAM plan prices rows - 8 of them.
    // Not counted: the logits (the caller's) and the KV decode stage (its staging set's).
    static size_t batch_buffer_bytes(int rows, int max_seq);
    // Device bytes of the drafted batch graphs of the buckets past 8 rows up to `rows` (the index modes this context can reach, and each bucket's commit
    // graph), 4 MiB a graph.
    static size_t batch_graph_bytes(int rows, int max_seq);
    bool ready() const { return impl_ != nullptr; }
    cudaStream_t stream() const;                              // the stream every cycle is enqueued on

    // Per request. Drains first. Resets the accept state (RNG, penalties, limits).
    bool set_request(const WindowRequest& r, std::string& err);
    // The request is over (not paused): drops what points into it (its grammar guard) and its log-probability mode, so that the plain steps
    // the engine runs between requests (a prompt served entirely from the prefix cache) never use a guard that no longer exists.
    void end_request();
    // set_request + the FIRST token on the device: accept/sample (T = 1) of the logits currently in d_logits row 0 (the
    // prefill's last row), so that every draw of the request comes from one RNG stream. Here r.history is the prompt only (no
    // anchor). Blocking (between requests). Then begin(first_token, pos).
    bool start_request(const WindowRequest& r, int32_t& first_token, std::string& err);
    // Starts decoding at `pos`: `first_token` is the anchor (not yet in the state). The two tokens before it (PLE n-gram) are
    // taken from the request history. Prefill must have left the committed state + KV for positions < pos.
    // After a stop token the queued cycles still run and advance the state: the next request must start from a prefill
    // (snapshot resume or reset).
    bool begin(int32_t first_token, int pos, std::string& err);
    // Same, with the two previous tokens given explicitly (-1 = none) and the accept state left as it is.
    bool begin(int32_t first_token, int pos, int32_t prev0, int32_t prev1, std::string& err);
    // Enqueue one cycle of window size T (1..8). `drafter` may be null (T must then be 1).
    // `host_draft` (T >= 2, prompt lookup): the window's drafts are host_draft[0..T-1) with the stated chances host_conf[0..T-1) (the planner's row
    // value) instead of the drafter's; the drafter's own draft of this window (already queued) is not used, its commit runs as always.
    bool enqueue_cycle(int T, Drafter* drafter, std::string& err, const int32_t* host_draft = nullptr, const float* host_conf = nullptr);
    // Non-blocking: next finished cycle in order, or false if none yet.
    bool poll(AcceptOut& out);
    // Non-blocking: the record of the i-th finished cycle not polled yet (0 = the next poll's), without consuming it; false if it is not there yet.
    bool peek(int i, AcceptOut& out) const;
    // Logits of the cycle the last poll() returned ([T][vocab], rows < n_keep are meaningful); null without want_logits.
    // Valid until kWinMaxQueued further cycles have been enqueued.
    const float* polled_logits() const;
    // The log-probability record (8 rows of kLogprobStride floats, see runtime/logprobs.hpp) that belongs to the accept record with sequence number
    // `seq` (AcceptOut::seq); null when the request did not ask for log probabilities. The first token's record is seq 1.
    const float* logprob_record(uint32_t seq) const;
    // The same for a batch slot (slot 0 is the solo path's).
    const float* batch_logprob_record(int slot, uint32_t seq) const;
    // Accept stages of guarded requests that had to draw a row again, and the host time that took.
    uint64_t guard_refusals() const;
    double guard_mask_seconds() const;
    // Host-side health check for a long wait (device error, PLE timeout, bad token). False = failed, err says why.
    bool check(std::string& err);
    // Runs the pending quiescent-point work of the memory contract (a dynamic-VRAM resize) now, for an engine with no generation in flight. Cheap when nothing is pending.
    void run_pending_memory_work();
    // The same, and damaged weights are put right. The server calls it while it waits for a request, so none of this waits for the next one.
    void idle_work();
    // All weights once with their checksums, at once (the computer has slept). False with `why`: what lies on a card is not what it was. No generation is in flight.
    bool verify_weights(std::string& why);
    // Blocks until every enqueued cycle is finished (at the end of a generation, never in the decode loop). Unpolled
    // results stay available to poll().
    void drain();
    // The target's commit of a window of T rows as plain stream work on `s` (capture-safe): ONE linear chain, no fork, the same
    // kernels and the same results as the com[T] graph (T = 1: the kv_len advance only). A drafter's commit graph records it in front of
    // its own kernels (Drafter::launch_commit_fused): one graph launch per cycle instead of two.
    void record_commit(int T, cudaStream_t s);

    // Prefill's final HC + LM head of ONE residual row `R_row` (device [8192]): win_final_lm (T = 1) with this instance's scratch on `s`. The logits go to
    // row 0 of WindowEngineInit::d_logits, the arg-max to `d_argmax` (device or mapped word). Nothing else of the engine is touched.
    void final_lm_row(const float* R_row, int32_t* d_argmax, cudaStream_t s);

    // Drains, destroys the window graphs and captures them again (T = 1..8). Also resets the sampled window GPU times.
    bool recapture_windows(std::string& err);

    // Exposed cost of one extra expert miss (microseconds), read by the next gather. Safe at any time (one mapped word).
    // Default 50 us = ControllerConfig::miss_ms. No effect while the truncation is off.
    void set_miss_cost_us(float us);
    // Exposed cost of one extra read of an expert from the model file (microseconds), the same way. Default kFallbackFileQd1Ms
    // (memory/machine_rates.hpp). Only experts that live in the model file (SSD tier) are priced with it.
    void set_file_cost_us(float us);

    // Batch family. batch_init: after init(); allocates the tables and captures the batch graphs (R = 1..8 x index mode). Needs the engine's
    // own state to be the primary slot's: bind it as slot 0 (the buffers the solo path uses). Every slot of one engine has the same KV geometry
    // (dtype, page and block counts); its hot budget (the Selection-LRU size) is its own.
    bool batch_init(std::string& err);
    bool batch_ready() const;
    bool batch_bind_slot(int slot, const BatchSlotInit& init, std::string& err);
    void batch_unbind_slot(int slot);   // after its last cycle was polled
    // A bound slot's KV manager changed its hot budget (its Selection-LRU size): the kernels read the slot's new tables from the next window on.
    // Between windows, nothing of this slot in flight.
    bool batch_rebind_kv(int slot, const KvView& kv, std::string& err);
    // The slot's request: accept state (sampling, history, stop ids, budget) + the FIRST token sampled from row 0 of the logits buffer (the
    // prefill's last row), like start_request. Nothing of this slot may be in flight.
    bool batch_start_request(int slot, const WindowRequest& r, int32_t& first_token, std::string& err);
    // Starts the slot's decoding at `pos` (committed length) with `first_token` as the anchor and the two tokens before it.
    bool batch_begin(int slot, int32_t first_token, int pos, int32_t prev0, int32_t prev1, std::string& err);
    // One cycle: a window of n rows, one per listed slot (distinct, begun). Up to 6 cycles per slot may be in flight. When a slot's KV cannot grow,
    // nothing is enqueued and `failed_slot` (if given) names it: the other slots can go on without it. commit[i] (optional, with the drafted family
    // initialised): slot i's drafter appends the row to its context after the cycle (as in a drafted window).
    bool batch_enqueue(const int* slots, int n, std::string& err, int* failed_slot = nullptr, Drafter* const* commit = nullptr);
    bool batch_poll(int slot, AcceptOut& out);   // the slot's next finished cycle, in order
    // The request of secondary slot `slot` continues on the solo path (its sequence state was moved to the primary's buffers): its accept state
    // (RNG position, penalty history, budget, stop ids, cycle counter), sampling parameters, guard and log-probability mode become the solo path's,
    // exactly as they are, and the slot keeps no request. Nothing of the slot or of the solo path may be in flight. Then
    // begin(anchor, pos, prev0, prev1) resumes it: every later draw is the one the slot would have made.
    bool batch_promote(int slot, std::string& err);
    int batch_in_flight(int slot) const;
    void batch_drain();

    // ---- Drafted batch windows: every request of a window drafts ----
    // A segment is the window of rows[i] rows (1..kBatchSegMaxRows) of one sequence: its anchor, then its drafter's drafts. One graph per row bucket R
    // (batch_graph_bucket, up to WindowEngineInit::batch_rows; and per QSA index mode) serves any split: the GDN window
    // does not write the committed state, the QSA / PLE / GDN commits of the rows each segment keeps run in a commit graph per R after the accepts,
    // and every row's DFlash2 taps go to its slot's aux region (the slot's drafter appends the kept rows to its context after the commit).
    // batch_init_drafts: after batch_init, when the run has DFlash2 taps (WindowEngineInit::d_aux).
    static constexpr int kBatchSegMaxRows = 8;
    // `taps` false: the drafters read no DFlash2 taps (the MTP drafter: its commit hook reads the window's residual rows).
    bool batch_init_drafts(std::string& err, bool taps = true);
    bool batch_drafts_ready() const;
    // A drafter whose contexts append the rows of every batch window (plain or drafted) in one pass after the window's own commit; null: none.
    // Between windows, nothing in flight.
    void batch_set_commit_hook(BatchCommitHook* h);
    // What a batch drafter shares with the batch windows (device, for the engine's lifetime): every slot's KV tables as the window kernels read them
    // (kept current by batch_bind_slot / batch_rebind_kv), the KV geometry every slot shares, the segmented QSA scratch (one user at a time: the
    // windows and the drafter's passes run one after another on stream()).
    struct BatchDrafterTables {
        const QsaBatchSlot* slots = nullptr;
        KvView geom;
        QsaBatchScratch* qsa = nullptr;
    };
    BatchDrafterTables batch_drafter_tables() const;
    // Rows of the widest batch window (WindowEngineInit::batch_rows) and whether a drafted window of `rows` rows has a graph (a bucket <= that).
    int batch_rows() const;
    // The rows the expert side plans in one window (every expert resident: its widest window; experts in RAM: the rows it plans on the device;
    // experts read from the model file: 8), and the rows of a round of `slots` drafting slots now (runtime/batch_budget.hpp batch_round_rows over the
    // cache's residency at this moment, within batch_rows()).
    static int moe_rows(bool all_resident, bool file_tier);
    int batch_round_rows(int slots) const;
    // The rows a round of `slots` slots may hold where its extra rows are prompt-lookup rows: the round's rows (batch_round_rows
    // with the expert side's own bound - every expert resident: the whole window; else the device-planned rows, 32 - within the window's buffers).
    int batch_lookup_round_rows(int slots) const;
    // What the drafter of `slot` binds: its anchor, kept-row count, committed length, window start and aux taps (slot 0: the solo path's own).
    struct BatchSlotRefs {
        const int32_t* next_anchor = nullptr;
        const int32_t* n_keep = nullptr;
        const int32_t* kv_len = nullptr;
        const int32_t* pos0 = nullptr;
        const uint16_t* aux = nullptr;
    };
    BatchSlotRefs batch_slot_refs(int slot) const;
    // The draft tokens rows j > 0 of the slot's segments are gathered from (device [7], the slot's drafter's output). Nothing of the slot in flight.
    void batch_set_slot_draft(int slot, const int32_t* d_draft_tokens);
    // One drafted cycle (the rows of all segments: a graph bucket, batch_graph_rows, at most batch_rows()). The drafts of the segments with rows[i] > 1
    // must have been launched on the engine stream before this call (they are read by the
    // gather). commit[i] (may be null) appends the kept rows of segment i to its slot's drafter context after the cycle's commit
    // (Drafter::launch_commit with the slot's n_keep, batch_slot_refs(slot).n_keep). When a slot's KV cannot grow, nothing is enqueued and
    // `failed_slot` (if given) names it, as batch_enqueue does. host_draft[i] (optional, host memory, rows[i] - 1 tokens): segment i verifies these
    // drafts instead of its drafter's (prompt lookup); they travel in the cycle's mapped record, so the pointers need not outlive the call.
    bool batch_enqueue_drafted(const int* slots, const int* rows, int n, Drafter* const* commit, std::string& err, int* failed_slot = nullptr,
                               const int32_t* const* host_draft = nullptr);

    WindowDeviceRefs refs() const;
    const WindowEngineStats& stats() const;
    // The integrity scrub begins: every expert is in its place (one that is still on its way would count as damaged).
    void start_scrub();
    // One line for the run summary ("" when the scrub is off) and the counters.
    bool scrub_on() const;
    ScrubStats scrub_stats() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace bfuzed
