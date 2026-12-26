#pragma once

#include "config/engine_config.hpp"
#include "dflash2.hpp"
#include "embed_pooling.hpp"
#include "expert_cache.hpp"
#include "model_loader.hpp"
#include "ple_reader.hpp"
#include "prefill_v2.hpp"
#include "prefix_backing.hpp"
#include "prefill/media_prompt.hpp"
#include "runtime/rope_store.hpp"
#include "kv/kv_tiers.hpp"
#include "memory/vram_budget.hpp"
#include "memory/host_measure.hpp"
#include "memory/memory_contract.hpp"
#include "memory/vram_pool.hpp"
#include "memory/machine_rates.hpp"
#include "runtime/window_engine.hpp"
#include "peer/peer_tier.hpp"
#include "peer/peer_scrub.hpp"
#include "peer/peer_adapt.hpp"
#include "peer/peer_rows.hpp"
#include "peer/prompt_ways.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bfuzed {
namespace lora { struct LoraSet; }

class Drafters;   // runtime/drafters.hpp
class DFlash2Gpu;   // draft/dflash2_gpu.hpp

inline constexpr int kPrefillMaxChunk = 1024;
// The prefill piece of a request that joins running ones (runtime/batch_port.hpp): the largest chunk its workspace lease asks for while their KV
// holds its own reclaimable RAM slots.
inline constexpr int kBatchPrefillPiece = 8192;

enum class SpecMode {
    NONE = 0,
    MTP = 1,
    DFLASH2 = 2,
};

// What BFuzedEngine::init needs, filled from the one configuration (config::EngineConfig) by its caller.
struct EngineConfig {
    std::string model_path;
    std::string model_sidecar;        // where the checksums are: a .f16sum or the model file (empty = in the model file, else <model>.f16sum)
    bool verify_integrity = true;     // false: the model has no checksums (or --no-checksums): no integrity check, the caller also turns the scrub off
    std::string ple_path;
    double vram_cache_gb = 0.0;       // 0 = auto-size to available VRAM minus headroom
    MemSpec vram_spec;                // --vram: ceiling on the engine's VRAM (unset = free minus a margin)
    MemSpec ram_spec;                 // --ram: ceiling on the engine's host RAM (unset = available minus the reserve)
    MemSpec ram_reserve_spec;         // --ram-reserve: RAM kept available for the system (unset = the default share of the machine's RAM)
    bool ssd_io_cached = false;       // the SSD tier reads the model file through the OS file cache (false: around it)
    int parallel_hint = 0;            // --parallel: requests decoded at once (0 = auto: every slot; 1 outside the server); the SSD tier keeps read slots free for that many rows
    bool dynamic_vram = false;        // --dynamic-vram
    bool dynamic_ram = false;         // --dynamic-ram
    int vram_segment_mib = 256;       // size of one segment of the pool with --dynamic-vram
    bool gpu_peer = false;            // a second card holds experts (--gpu)
    // --gpu auto (the default) with two supported cards: the second card is only a candidate, the engine decides at start-up (engine.cpp)
    struct GpuAuto {
        bool on = false;
        std::string main_label, peer_label;   // "RTX 4090 (1)"
        double main_gbps = 0, peer_gbps = 0;  // memory bandwidth of the cards
        double link_gbps = 0;                 // host -> main card payload rate
        uint64_t peer_free = 0;               // free memory of the second card at the start
    } gpu_auto;
    double link_expected_gbps = 0.0;  // the main card's PCIe payload rate from its link (generation x width, the management library), 0 = unknown
    int peer_slots = 0;               // experts the second card takes (0 = what fits)
    MemSpec peer_vram_spec;           // --peer-vram: ceiling on the second card's expert tier
    int peer_adapt_every = 128;       // cycles between placement rounds of the second card (0 = off)
    double expert_floor_frac = 0.75;  // min fraction of S_av kept for experts (guard, not target)
    int pf_expert_floor = 256;        // min expert slots kept during prefill workspace lease
    int max_seq_len = 32768;
    size_t ple_cache_rows = 1048576;  // 256 MiB RAM row cache (--ple-cache-mb)
    int kv_dtype = 0;                 // the forms of the KV cache's keys and values as one tag (kv/kv_dtype.hpp): 0 bf16 (model dtype, exact), 1 fp16, 2 fp8 E4M3, 3 nvfp4, else a pair
    int kv_policy = 0;                // 0=auto, 1=ring, 2=lru
    int kv_hot_tokens = 0;            // tokens of KV kept on the card (0 = by the plan)
    SpecMode draft_mode = SpecMode::NONE;   // drafter of the run (runtime/spec_stack builds it on the window engine)
    // --spec auto with the drafter files present: draft_mode is DFLASH2 as a candidate and init() keeps it only when no routed expert is served
    // from the model file (config/spec_auto.hpp); otherwise it ends as NONE, exactly as if --spec none had been given.
    bool draft_auto = false;
    std::string dflash_path;           // the DFlash2 drafter's .safetensors file
    int dflash_tap_mode = 1;          // 0=mean(R), 1=mixed, 2=R[0]
    std::string draft_vocab_path;     // int32 token-id list for the reduced draft LM head
    int draft_vocab_size = 32768;
    float dead_from_lambda = 1.0f;    // speculative-row early truncation (default 1.0, 0 = off)
    bool draft_fp8 = false;           // W8A16 FP8 E4M3 DFlash2 drafter weights
    bool dense_raw = false;           // decompress compressed dense tensors at load
    std::shared_ptr<lora::LoraSet> lora;   // LoRA adapters merged into the weights (lora/lora_setup.hpp); null = none
    int prefill_chunk = 16384;        // max prefill chunk (tokens)
    int prompt_hint = 0;              // prompt length if known before init (limits the prefill workspace); 0 = unknown
    uint64_t vision_vram_bytes = 0;   // device memory the picture encoder keeps at rest (measured before the cache is sized): part of what the engine holds
    uint64_t vision_host_bytes = 0;   // host RAM the picture encoder will hold (its weights and its cache of encoded rows): counted by the RAM contract
    bool admit = false;               // admission bypass: misses that do not beat the victim's frequency score
    ScrubOptions scrub;               // runtime integrity scrub (memory/integrity_scrub.hpp), copied into WindowEngineInit
};

struct PrefillCalib {
    double h2d_bw_gbs = 0.0;   // measured pinned-RAM -> VRAM H2D bandwidth (GB/s)
    double r_comp_tps = 0.0;   // measured prefill compute throughput (tok/s)
    double warmup_ms = 0.0;    // total wall time of init prefill warmup (ms)
    bool valid = false;
};

uint64_t largest_expert_bytes(const std::string& model_path, bool want_mtp);   // of the model file's experts, rounded up to 4 KiB; 0 when they cannot be read

class BFuzedEngine {
public:
    BFuzedEngine() = default;
    ~BFuzedEngine();
    BFuzedEngine(const BFuzedEngine&) = delete;
    BFuzedEngine& operator=(const BFuzedEngine&) = delete;

    // The whole start; or in two steps: behind begin() everything is made that can be made while the experts are still read, by threads of their own, and whoever builds on the engine (drafters, windows for several
    // requests) may do so. Nothing runs before finish(): it waits for the experts, sends a first prompt through the card, and lets the watchers go.
    bool init(const EngineConfig& cfg, std::string& err) { return begin(cfg, err) && finish(err); }
    bool begin(const EngineConfig& cfg, std::string& err);
    bool finish(std::string& err);
    void release();
    void reset_sequence();

    // Chunked prefill (cuBLAS BF16 tensor-core GEMMs, grouped-expert MoE, batched PLE reads)
    bool prefill_tokens(const int32_t* tokens,
                        int n_tokens,
                        int start_pos,
                        int32_t init_prev0,
                        int32_t init_prev1,
                        int32_t& next_token_out,
                        std::string& err,
                        int snap_at = -1,          // absolute position (multiple of kPrefixBoundary): cut a chunk here and capture the resumable snapshot
                        bool force_chunked = false);   // use the chunked prefill path even for short remainders (prefix-cache resume)

    // Embedding of a token sequence: a prefill of `tokens` from an empty sequence (the engine's own prefill path, no prefix cache) that keeps the final
    // hyper-connection mixer output (the LM head's input) of every row, reduced to `out` [2048] floats: the last row (EmbedPooling::Last) or the mean over
    // the rows (EmbedPooling::Mean, summed in double in row order), L2-normalised. The sequence is empty again afterwards. Engine thread only; no request
    // may be running (it uses the primary sequence).
    bool embed_tokens(const std::vector<int32_t>& tokens, EmbedPooling pooling, std::vector<float>& out, std::string& err);

    // Single-token decode step on the window engine (CUDA graph)
    bool step_token(int32_t token_id,
                    int pos,
                    int32_t prev0,
                    int32_t prev1,
                    bool compute_logits,
                    int32_t& next_token_out,
                    std::string& err);

    // The forward path of every decode (runtime/window_engine.hpp); runtime/spec_stack builds the drafter on it.
    WindowEngine& window() { return we_; }
    // ---- several sequences (runtime/window_engine.hpp "Batch family") ----
    // The state of the primary sequence slot = the engine's own buffers (the ones the solo graphs run).
    BatchSlotInit primary_slot_init();
    // The tiered-KV configuration the primary KV manager was created with (a slot's KvTierManager takes the same one).
    const KvTierConfig& kv_tier_config() const { return kv_cfg_; }
    // The owner of the primary sequence's pool slots.
    OwnerId primary_kv_owner() const { return kv_tiers_.owner(); }
    KvTierManager& primary_tiers() { return kv_tiers_; }   // the primary sequence's KV manager (a batch swaps its request's pages out and in)
    // The pinned RAM cold KV may take (0: unbounded). A plan whose sequence spills reserves the planner's bound for it. A plan where every sequence
    // fits in VRAM reserves none, yet the parallel request slots that divide the hot budget spill: their room is the RAM the plan leaves free.
    uint64_t cold_kv_budget_bytes() const {
        return vram_plan_.all_vram_fits ? ram_left_free() : static_cast<uint64_t>(vram_plan_.cold_kv_ram_max_gib * 1073741824.0);
    }
    // The RAM the plan leaves free for cold KV (0: unbounded): the RAM cap less the RAM pool and the engine's own memory, within the page-lock room
    // (less the slack the engine's other pinned buffers keep).
    uint64_t ram_left_free() const {
        const uint64_t pool = static_cast<uint64_t>(std::max(0, cache_.ram_chunks_total() - cache_.ram_chunks_retired())) * cache_.ram_chunk_bytes();
        uint64_t room = UINT64_MAX;
        if (ram_budget_.cap != UINT64_MAX) room = ram_budget_.cap > pool + ram_other_bytes_ ? ram_budget_.cap - pool - ram_other_bytes_ : 1;
        if (ram_budget_.pinned_cap != UINT64_MAX) {
            const uint64_t slack = std::max<uint64_t>(1ull << 30, ram_budget_.pinned_cap / 32);
            room = std::min<uint64_t>(room, ram_budget_.pinned_cap > pool + slack ? ram_budget_.pinned_cap - pool - slack : 1);
        }
        return room == UINT64_MAX ? 0 : room;
    }
    // Pinned RAM the cold KV of more than one spilling sequence can count on beyond that reserve: the optional live copies of the RAM pool, which give
    // their RAM back (the copies go first) when a cold-KV slab cannot be locked, less what the machine's RAM watch took of them already. 0: nothing to give.
    uint64_t cold_kv_yield_bytes() const;
    // The cold KV the running requests were promised at admission (the request loop sets it when a request starts or ends): a RAM give-back for the
    // machine leaves the part of it the plan's reserve does not cover and that was not yielded yet in the RAM pool, ready to yield to their slabs.
    void set_cold_kv_promised(uint64_t bytes) { cold_kv_promised_.store(bytes, std::memory_order_relaxed); }
    // ... and the pool slots promised to them and not taken yet (the primary slot's request takes its KV as it grows): a give-back, also one for a
    // cold-KV slab, keeps the RAM places the experts of those slots need, so a promise never meets a refused eviction.
    void set_cold_kv_promised(uint64_t bytes, int kv_slots) {
        set_cold_kv_promised(bytes);
        kv_promised_slots_.store(std::max(0, kv_slots), std::memory_order_relaxed);
    }
    VramPool& pool() { return kv_pool_; }   // the pool a sequence slot's state and KV managers take their slots from
    // The state of another sequence: its prefill (prefill_tokens) runs on these buffers and this KV manager until bind_sequence(nullptr).
    // The prefix cache of one sequence: the tokens whose state is resident, the resumable snapshot taken during prefill at a multiple of
    // kPrefixBoundary (prefill-produced state only), and what a repeated identical prompt needs.
    struct PrefixState {
        std::vector<int32_t> cached_tokens;
        int snap_pos = 0;                   // 0 = none
        int prefill_end = 0;                // length of cached_tokens whose last logits / next token come from a prefill (decode appends beyond it)
        int64_t last_resume_pos = 0;
        std::vector<float> snap_gdn, snap_conv, snap_idxtail, snap_ple;
        int32_t last_prefill_next_tok = 0;
        uint64_t cycles_at_prefill = 0;
        uint64_t epoch = 0;                 // prefills done in the engine when this one ended: another prefill since overwrote the logits row
        bool filling = false;               // a prefill of this sequence started and did not complete: snap_pos and cached_tokens may come from two prompts (no point)
    };
    struct SeqBinding {
        float* gdn_rec[30] = {};      // layer l: [128][32][128] (any address: a sequence's state is carved from pool slots)
        float* gdn_conv[30] = {};     // layer l: [3][8192]
        float* idx_tail = nullptr;    // [10][4][128]
        float* ple_hist = nullptr;    // [8192][9]
        KvTierManager* tiers = nullptr;
        PrefixState* prefix = nullptr;   // the sequence's prefix cache (null: none is kept)
        RopeStore* rope = nullptr;       // the sequence's rotary positions (null: the primary's)
        DFlash2Gpu* draft_ctx = nullptr; // the sequence's own drafter context, which its prefill fills (null: the run's drafter)
        int draft_slot = 0;              // MTP: the batch slot whose drafter context its prefill fills (0: the run's drafter)
    };
    void bind_sequence(const SeqBinding* b);
    // The primary sequence takes over the sequence of another slot `from` (a request left alone on a secondary slot goes back to the solo path, whose
    // graphs read the primary's addresses): its KV pages are handed over as they are (KvTierManager::adopt), its GDN recurrent / conv state, indexer tail,
    // PLE history and rotary positions are copied into the primary's buffers (device to device), and its prefix cache becomes the primary's. Its cold KV
    // for `planned_tokens` is then held as a primary request's is (a lock that cannot be had now is reported, not waited for). The primary must be bound
    // and hold no sequence (reset_sequence), nothing may be in flight. False with `err`: the primary still holds no sequence and `from` is as it was (the KV hand-over refused).
    bool can_adopt_sequence(const SeqBinding& from, std::string& err) const;
    bool adopt_sequence(const SeqBinding& from, int planned_tokens, std::string& err);
    // A store of resumable prefix points (prefix_backing.hpp): consulted when a prompt is longer than the backing's minimum and memory offers a shorter
    // resume point. It is fed lazily: a conversation that keeps its request slot is not stored; capture_sequence() hands its latest point over when the
    // slot is taken, released or reset, and when the server stops. Null = none. The engine does not own it.
    void set_prefix_backing(PrefixBacking* b) { backing_ = b; }
    PrefixBacking* prefix_backing() const { return backing_; }   // null: none (a swapped request's image then has no drive to go to)
    PrefixBackingStats backing_stats() const { return backing_ ? backing_->stats() : PrefixBackingStats{}; }
    bool has_prefix_backing() const { return backing_ != nullptr; }
    // Hands the bound sequence's latest resumable point (its snapshot and the KV pages below it) to the backing, unless the backing holds it already. Call it
    // BEFORE the sequence is reset or reused, while its KV pages and snapshot are intact. True when a point was handed over.
    bool capture_sequence();
    // The host RAM the machine should keep available: what the RAM watcher defends (--dynamic-ram) and what the prompt cache's RAM tier never takes.
    uint64_t ram_reserve_bytes() const;
    uint64_t ram_later_bytes() const { return ram_later_bytes_; }   // the room the plan keeps free above the reserve for the engine's own later growth
    // Run by the RAM watcher before it retires expert chunks: the prompt cache's RAM tier gives memory back first and returns the bytes it freed.
    // Null = none. The call is made under a lock, so setting null waits for one that is running.
    void set_ram_pressure_hook(std::function<uint64_t()> hook);
    bool ram_watch_active() const { return ram_watch_.joinable(); }
    size_t page_image_bytes() const { return tiers_cur_->page_image_bytes(); }   // KV page image size of the bound sequence's tier manager
    const KvView& kv_view() const { return kv_view_; }
    int kv_pages() const { return kv_pool_.kv_pages(); }   // pool pages currently holding KV
    const float* rope_cos() const { return d_rope_cos_; }
    const float* rope_sin() const { return d_rope_sin_; }
    const RopeMap* rope_map() const { return rope_prim_.device(); }   // rotary positions of the primary sequence
    void attach_drafters(Drafters* d) { drafters_ = d; }   // the prefill then fills the drafter's context

    const EngineConfig& config() const { return cfg_; }
    // The rates of this machine measured at start (memory/machine_rates.hpp); fields stay 0 when a rate was not measured.
    const MachineRates& machine_rates() const { return rates_; }

    // Dynamic VRAM (--dynamic-vram): positive = give that many bytes of the pool back to the driver, negative = take that many again.
    // Thread-safe; the engine does it at the next quiescent point of the decode loop (between cycles, with every stream drained).
    void request_vram_resize(int64_t bytes);
    std::vector<int> devices() const { return peer_on_ ? std::vector<int>{0, peer_.device()} : std::vector<int>{0}; }   // the cards of this engine, the main one first
    // Whether requests run: whoever runs them says so (util/activity.hpp). Behind rest() nothing of this engine works, on the cards neither, but for one look in five seconds at the machine's memory.
    Activity& activity() { return activity_; }
    // What wakes the thread of this engine where that sleeps while nothing runs: called by whoever leaves work for a quiescent point (a resize, a damaged weight). Null: nobody has to be woken.
    void set_wake(std::function<void()> wake);
    void wake();
    bool dynamic_vram_active() const { return cfg_.dynamic_vram && cache_.segmented(); }
    // Bytes of the pool given back so far (segments given back x the segment size).
    int64_t vram_lent_bytes() const { return static_cast<int64_t>(lent_segments_.load()) * (static_cast<int64_t>(std::max(2, cfg_.vram_segment_mib)) << 20); }
    // Dynamic RAM (--dynamic-ram): positive = retire that many chunks of RAM slots, negative = restore. Thread-safe, done at the next quiescent point.
    void request_ram_resize(int64_t chunks);

    void warn_if_card_is_short() const;   // after the load: somebody else took memory of the card meanwhile
    // Expert slots the workspace lease of a request that joins running ones takes (a kBatchPrefillPiece chunk), in pool slots; 0 when only one
    // sequence runs. The reclaimable RAM slots its experts go to are part of the protected reserve, and the KV pool leaves them (set_lease_reserve).
    int parallel_lease_slots() const { return parallel_lease_slots_; }

    // Multi-turn Prefix Caching helper: reuses KV/GDN state when new prompt extends previous prefix
    // `media`: the pictures of the prompt (null: text only). It must outlive the prefill.
    bool prefill_with_prefix_cache(const std::vector<int32_t>& tokens,
                                   int32_t& next_token_out,
                                   std::string& err,
                                   MediaPrompt* media = nullptr);
    // The same prefill in pieces (the server runs decode windows of other requests between two pieces). A piece is a multiple of kPrefixBoundary
    // tokens except the last; the result is bit for bit that of prefill_with_prefix_cache (resume from the snapshot, chunks start on the 512 grid).
    struct PrefixPrefill {
        const std::vector<int32_t>* tokens = nullptr;   // must outlive the prefill
        int pos = 0;                                    // tokens whose state is in place
        int snap_at = -1;
        int32_t next = 0;                               // the first token's argmax, valid when done
        bool done = false;
        MediaPrompt* media = nullptr;                   // the pictures of the prompt; must outlive the prefill
        std::vector<int32_t> key;                       // the prompt's cache key when it has pictures (MediaPrompt::key)
    };
    // `planned_tokens`: the length the request is expected to reach (prompt + the reply it may produce; 0 = the prompt alone). When this is the primary
    // sequence, its cold KV for that length is locked in RAM first, waiting up to `cold_wait_ms` for RAM if the machine has none free now (0: no wait,
    // the server's queue asks again); a refusal comes before any token, as the error text "ColdSlabPool: ..." (a capacity refusal). A secondary
    // sequence slot locks its own at admission (runtime/batch_port.cpp).
    bool begin_prefix_prefill(const std::vector<int32_t>& tokens, PrefixPrefill& pp, std::string& err, MediaPrompt* media = nullptr, int planned_tokens = 0,
                              uint64_t cold_wait_ms = 30000);
    // A piece of the prefill. A refusal of the piece's memory (its KV pages, a cold slab, its workspace lease: everything a piece takes is taken before
    // any of its chunks runs) leaves the sequence as it was and prefill_refused_clean() true: the same piece can be asked again later. Any other
    // failure resets the sequence.
    // `reached`: told between two chunks, how many tokens of the prompt have been read.
    bool continue_prefix_prefill(PrefixPrefill& pp, int max_tokens, std::string& err, const std::function<void(int)>& reached = {});
    bool prefill_refused_clean() const { return pf_refused_clean_; }
    // The pinned RAM the primary sequence's cold KV takes for a request of `planned_tokens` (0: none, the plan never spills), and the most one request's
    // cold KV can ever lock on this machine (the plan's reserve and what the RAM pool's optional copies give back, within the page-lock room and the RAM
    // above the reserve; UINT64_MAX: no bound known). A request above it is refused at once (it could never start).
    uint64_t primary_cold_need(int planned_tokens) const;
    uint64_t cold_lock_ceiling() const;
    static constexpr int kPrefixBoundary = 512;   // resumable snapshots only at multiples of this (prefill-produced state)
    int prefix_snapshot_pos() const { return px_->filling ? 0 : px_->snap_pos; }
    int64_t last_prefix_resume_pos() const { return px_->last_resume_pos; }
    void append_cached_prefix_token(int32_t tok) { px_->cached_tokens.push_back(tok); }
    const std::vector<int32_t>& cached_prefix_tokens() const { return px_->cached_tokens; }

    // A device region on loan for a borrower that gives it back (the vision encoder): the last slots of the expert cache, sized for `bytes`.
    // The decode is drained first and a request in flight resumes after return_region(), which puts every displaced expert back into its
    // own slot, so the cache is what it was. One loan at a time; a second call first takes the old one back (its user must be done with it).
    void* lend_region(uint64_t bytes, std::string& err);
    void return_region();
    // The most lend_region can hand over (bytes, aligned), from the slots of the expert side above the prefill floor.
    uint64_t lendable_region_bytes() const;

    const LoadedModel& model() const { return model_; }
    // Where the weights lie, in bytes: on the main card, on the second one, in RAM, and those that stay in the model file. While windows run the card is not asked, which would hold them up: which experts lie
    // on it is then known to nobody else, but not how many, and that is reckoned from the slots that conversations have taken since. The engine's thread.
    struct WeightPlaces { uint64_t card = 0, second = 0, ram = 0, file = 0; };
    WeightPlaces weight_places();
    uint64_t avg_expert_bytes() const { return avg_expert_bytes_ ? avg_expert_bytes_ : model_.max_expert_slot_bytes; }
    ExpertCache& expert_cache() { return cache_; }
    const PrefillCalib& prefill_calib() const { return pf_calib_; }
    double link_again() const { return link_again_; }         // GB/s from RAM to the card, measured a second time (machine_rates() has the first one)

private:
    Activity activity_;                      // first: every thread of the engine sleeps on it
    std::mutex wake_mu_;
    std::function<void()> wake_;
    MachineRates rates_;   // filled during init (start-up measurements)
    int parallel_slots_ = 0;  // --parallel auto: every slot (kBatchMaxSlots)
    int batch_rows_ = 8;      // rows of the widest batch window (engine.cpp engine_batch_rows; 8 = the solo window's)
    bool prefill_warmup(std::string& err);
    bool prefill_chunk(const int32_t* tokens,
                       int T,
                       int start_pos,
                       int32_t init_prev0,
                       int32_t init_prev1,
                       int dflash_tail_start,
                       bool compute_last_logits,
                       int32_t& next_token_out,
                       std::string& err);
    void gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_tk, float* Y_tn, int T, int N, int K);

    // ---- Chunked prefill (prefill_v2.cpp) ----
    bool prefill_v2_init(std::string& err);
    void prefill_v2_release();
    PfExpertSrc pf_expert_src(int layer, int expert);
    void pfv2_issue_decode(int layer, int group);
    void pfv3_issue_copy(int gseq);
    void pfv3_issue_dec(int gseq);
    void pfv2_prefetch_layer(int layer, int T);
    void pfv2_route(int T);
    bool pfv2_experts(int layer, int T, std::string& err);
    int pfv2_workspace_acquire(int tmax);
    void pfv2_workspace_release();
    bool pfv2_ws_ok_ = false;
    void pfv2_warm_last();
    // The prefill layer loop (prefill/pf_forward.cpp) and the PLE read-ahead of the prompt (prefill_v2.cpp)
    bool pf_forward_chunk(const int32_t* tokens, int T, int start_pos, int32_t prev0, int32_t prev1, bool capture_dflash_aux,
                          bool compute_last_logits, int32_t* out_next_token, std::string& err);
    void pf_ple_prefetch(const int32_t* tokens, int n_tokens, int32_t init_prev0, int32_t init_prev1);
    // Receives the final hidden rows of every prefill chunk while embed_tokens runs (null otherwise).
    struct EmbedTap {
        EmbedPooling pooling = EmbedPooling::Last;
        std::vector<double> sum;           // Mean: running sum of the rows
        std::vector<float> last;           // Last: the latest row
        std::vector<float> rows;           // chunk staging on the host
        int64_t count = 0;
        bool failed = false;
        std::string err;
    };
    EmbedTap* embed_tap_ = nullptr;
    void embed_tap_collect(const float* d_rows, int T, cudaStream_t s);
    bool pfv2_in_prefill_ = false;   // set while prefill_chunk runs the layer loop
    int pf_layer_ = -1;              // layer whose routing pfv2_route captures (set by pfv2_prefetch_layer)
    bool pfv2_active() const { return pfv2_in_prefill_ && pfv2_ && pfv2_->ready; }
    int pf_chunk_ = kPrefillMaxChunk;
    // Tokens a second of a long chunk that has nothing to read, over all layers. (The start-up's own chunk of 1,024 tokens reads its experts too, so its rate
    // says little about a card that holds only a part of them.)
    double pf_work_tps() const { return 89.0 * rates_.card_sms; }
    int pf_read_ahead(int T);
    std::vector<void*> hc_raw_keep_;   // private raw copies of HC matrices that HCC cannot hold
    std::unique_ptr<PrefillV2> pfv2_;

    // ---- window engine (engine_pipeline.cpp) ----
    bool window_init(std::string& err);
    // second-GPU expert tier (engine_pipeline.cpp): opens it, checks it against the main card bit for bit, fills it and tells the planner
    bool peer_open(std::string& err);   // before the VRAM budget is measured: the arena takes its memory first
    bool peer_fill(std::string& err);   // after the expert cache has its RAM pool
    void peer_release();
    bool peer_owns(int gid) const { return peer_on_ && peer_adapt_.placement().slot_of(gid) >= 0; }
    void gpu_auto_decide(const EngineConfig& cfg, int main_exp_slots, uint64_t stride, uint64_t avg_bytes, int total_experts);   // --gpu auto with two cards: one or two, and the start line
    int peer_slots_for(const EngineConfig& cfg, std::string& err);   // experts the second card takes, from its free memory and --peer-vram
    int peer_planned_ = 0;
    int peer_copies(int first_slot, std::vector<int32_t>& table, std::vector<int>& gid_of_slot, std::vector<uint8_t>& hold, std::string& err);   // the room left on the second card
    peer::PeerTier peer_;
    peer::PeerScrub peer_scrub_;
    peer::PeerAdapt peer_adapt_;
    bool peer_on_ = false;
    // prefill rows share of the second card (prefill_peer_rows.cpp)
    peer::PeerRows peer_rows_;
    bool peer_rows_ok_ = false;
    double peer_rows_stat_rows_ = 0, peer_rows_stat_pred_ = 0; int peer_rows_stat_experts_ = 0;   // this chunk: returned rows (MB), predicted (MB), experts as rows
    const uint8_t* peer_blob_prestage(int gseq, const PfExpertSrc* srcs, int n);   // second card -> pinned host ring, ahead of the copy to this card
    void peer_blob_release(int gseq);
    void peer_rows_open();
    void peer_rows_close();
    bool peer_rows_selftest(std::string& report);
    bool peer_rows_choose(int T, int owned);
    peer::PromptWays prompt_ways_;                                // measured: which way the second card's experts take in a chunk of 1,024 tokens and more
    peer::PromptWay peer_way_ = peer::PromptWay::Read;            // of the chunk under way
    std::chrono::steady_clock::time_point peer_way_from_;         // its third layer's routing was there (the word table's rows are in by then)
    void peer_way_time(int layer, int T);                         // at every layer's routing
    void pfv2_peer_rows_send(int layer, int T);
    bool pfv2_peer_rows_run(int layer, const int32_t* off, std::string& err);
    bool pf_rows_excl(int layer, int e) const { return pfv2_ && pfv2_->rows_on && peer_rows_mask_[static_cast<size_t>(layer) * kNumExperts + e] != 0; }
    std::vector<float> peer_freq_;         // [layer * 256 + expert] routed rows per prompt token (last chunks, moving average; -1 = not seen)
    std::vector<uint8_t> peer_rows_mask_;  // [layer * 256 + expert] this chunk: the second card computes the expert's rows (else its blob is staged)
    void peer_rows_learn(int layer, int T, const int32_t* off);
    int peer_owned_count() const { return peer_on_ ? static_cast<int>(cache_.peer_gids().size()) : 0; }
    int32_t* d_peer_slot_ = nullptr;
    // Copies in RAM of the second card's experts, for prompts: a chunk of 1,024 tokens and more reads every expert of a layer, and out of RAM they come
    // as with one card, ahead of the layer and over one link. Only from RAM that the plan leaves free (the hottest first when it is not enough for all),
    // and given back before anything the decode needs.
    std::vector<uint8_t*> peer_ram_;         // [gid]: the copy, null = none
    std::vector<void*> peer_ram_blocks_;     // page-locked
    std::mutex peer_ram_mu_;                 // held by a prompt's chunk while it copies from them, and by whoever frees them
    uint64_t peer_ram_open(const std::vector<int>& owned);   // the places (peer_fill writes the bytes); returns their size
    uint64_t peer_ram_give_back();           // frees them all unless a chunk is reading; returns the bytes freed
    bool window_wait(AcceptOut& out, std::string& err);
    bool window_step(int32_t token_id, int pos, int32_t prev0, int32_t prev1, int32_t& next_token_out, std::string& err);
    // The QSA KV every reader and writer uses (window engine, prefill): the contract view and whether it is paged.
    KvView kv_view_;
    bool kv_paged_ = false;
    VramPool kv_pool_;         // shared VRAM slot pool (experts + IndexerPool + Hot-KV)
    SeqBinding prim_{};        // the primary sequence's buffers while another one is bound
    float* st_rec_[30] = {};   // the GDN recurrent / conv state of the bound sequence, per layer
    float* st_conv_[30] = {};
    bool bound_other_ = false;
    KvTierConfig kv_cfg_{};    // what kv_tiers_ was created with
    KvTierManager kv_tiers_;   // IndexerPool (VRAM) + 64-tok Hot-KV + 64 MiB pinned-RAM Cold-KV
    VramPlan vram_plan_{};     // resolved card-independent VRAM/KV/Prefill plan
    VramBudget vram_budget_{}; // the memory contract: what the engine may allocate on the card
    RamBudget ram_budget_{};   // ... and take from host RAM
    // the quiescent-point hooks of the window engine
    bool memory_resize_pending();
    void memory_resize(cudaStream_t s);
    std::atomic<int64_t> resize_request_{0};
    std::atomic<int64_t> ram_request_{0};   // + retire that many RAM chunks, - restore
    std::thread ram_watch_;
    std::atomic<bool> ram_watch_stop_{false};
    std::mutex ram_hook_mu_;
    std::function<uint64_t()> ram_pressure_hook_;
    const std::function<void(int)>* pf_reached_ = nullptr;   // who is told how far a prompt has been read (continue_prefix_prefill)
    void start_ram_watch();
    void stop_ram_watch();
    std::atomic<int> lent_segments_{0};     // segments of the pool given back so far
    std::thread memory_watch_;              // --dynamic-vram: polls the card's free memory (memory/card_watch.hpp)
    std::atomic<bool> memory_watch_stop_{false};
    void start_memory_watch();
    void stop_memory_watch();
    bool resolve_ram_contract(const EngineConfig& cfg, bool want_mtp, std::string& err);
    bool resolve_vram_contract(const VramInputs& in, size_t free_b, size_t total_b, std::string& err);
    int vram_must_slots_ = 0;        // the pool never gives back below this many slots (the memory contract's musts)
    int pre_pool_slots_ = 0;         // the first (pre-load) plan's pool size and cold-KV bound: inputs of the RAM contract
    double pre_cold_kv_gib_ = 0.0;
    bool auto_file_tier_ = false;   // --spec auto: the plan before the load reads routed experts from the model file (only then does a prediction drop the drafter)
    uint64_t ram_other_bytes_ = 0;   // the engine's host memory beside the expert pool as the plan counts it: embeddings, caches, buffers, and the room for what comes later
    uint64_t ram_other_est_ = 0;     // ... its estimate before the load (the plan takes the larger of this and what was measured)
    uint64_t ram_later_bytes_ = 0;   // ... the part of ram_other_bytes_ that is room for what comes after the plan
    ProcessMemory ram_base_{};       // what the process held when the RAM contract was resolved (the plan measures the engine's own host memory against it)
    uint64_t ram_vram_free0_ = 0;    // the card's free memory at that moment (video memory handed out since is not host memory)
    void refine_ram_plan();
    bool give_back_for_pinned(uint64_t bytes);   // a cold-KV slab needs page-lockable RAM: chunks go back (kv_set_pin_yield_hook)
    // locks the primary sequence's cold KV for a request (begin_prefix_prefill; a sequence that moves to the primary slot: no wait)
    bool reserve_primary_cold(int planned_tokens, std::string& err, uint64_t wait_ms = 30000);
    bool pf_refused_clean_ = false;   // the last prefill piece was refused before anything of it ran (continue_prefix_prefill)
public:
    // The primary sequence's request ended: its cold-KV slabs are no longer held against the RAM watch's trim (the next request locks its own).
    void release_primary_cold();
private:
    std::atomic<int> cold_yield_chunks_{0};      // RAM chunks given back for cold-KV slabs so far (the rest went back for the machine's sake)
    std::atomic<int64_t> ram_yield_request_{0};  // chunks to give back for a cold-KV slab (served before ram_request_; the promised cold KV is not their floor)
    std::atomic<uint64_t> cold_kv_promised_{0};  // set_cold_kv_promised
    std::atomic<int> kv_promised_slots_{0};      // set_cold_kv_promised(bytes, kv_slots)
    ExpertCache::RetireNeeds retire_needs(bool for_machine) const;   // what a give-back leaves in the RAM pool (memory_resize)
    uint64_t start_free_vram_ = 0;   // free VRAM when init began (everything the engine allocates is measured against it)
    uint64_t start_held_vram_ = 0;   // what this process held of the card then, by the system's count; 0: not known, or nobody has set a limit
    bool ensure_kv(int tokens, std::string& err);
    int parallel_lease_slots_ = 0;   // parallel_lease_slots
    WindowEngine we_;
    Drafters* drafters_ = nullptr;
    uint16_t* d_win_aux_ = nullptr;   // [8][5 * 2048] DFlash2 taps of the window rows

    PrefillCalib pf_calib_{};
    double link_again_ = 0;
    uint64_t avg_expert_bytes_ = 0;
    WeightPlaces places_;                                     // when the experts were last looked at,
    int places_slots_ = -1;                                   // with so many slots for them; -1: never yet
    EngineConfig cfg_{};
    LoadedModel model_{};
    PleReader ple_{};
    ExpertCache cache_{};
    CacheOptions cache_opt_{};

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_compute_ = nullptr;
    cudaStream_t stream_dma_ = nullptr;
    cudaEvent_t ev_dma_done_ = nullptr;

    // The rotary positions of the primary sequence, and of the bound one while another sequence is bound
    RopeStore rope_prim_;
    RopeStore* rope_cur_ = &rope_prim_;
    ExpertCache::TailLoan region_loan_;       // the slots lent by lend_region
    uint64_t region_bytes_ = 0;
    uint8_t* region_ptr_ = nullptr;           // the aligned start of the lent region
    const MediaPrompt* pf_media_ = nullptr;   // the pictures of the prompt a prefill is running

    // Precomputed RoPE cos/sin tables [max_seq_len, 32] on GPU
    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;

    // Persistent sequence state on GPU (KV BF16/FP16 + GDN FP32 + QSA Indexer + PLE hist)
    float* d_gdn_states_ = nullptr;
    float* d_gdn_conv_states_ = nullptr;
    float* d_idx_k_tail_ = nullptr;        // 10 * 4 * 128 FP32
    float* d_ple_hist_ = nullptr;          // 9 * 8192 FP32

    // Decode scratch buffers on GPU
    float* d_moe_mid_ = nullptr;
    float* d_logits_ = nullptr;           // [8][vocab] logits of the window engine; row 0 also holds the prefill's last row

    // Prefill workspace pointers published while the workspace lease is held (read by prefill_chunk for MTP/DFlash2).
    float* d_pf_R_ = nullptr;
    uint16_t* d_dense_scratch_ = nullptr;  // BF16 scratch for decoding a compressed dense matrix before a cuBLAS GEMM
    size_t dense_scratch_bytes_ = 0;

    // Host staging + zero-stall mapped pinned doorbell buffers
    uint16_t* h_pf_emb_pinned_ = nullptr;  // [B, 2048]
    float* h_pf_ple_pinned_ = nullptr;     // [B, 2048]
    int32_t* h_pf_top_ids_pinned_ = nullptr;// [B, 8]
    float* h_pf_top_w_pinned_ = nullptr;   // [B, 8]
    int32_t* h_pf_tok_idx_pinned_ = nullptr;// [B]
    float* h_pf_tok_w_pinned_ = nullptr;   // [B]

    int32_t* h_next_tok_mapped_ = nullptr;
    int32_t* d_next_tok_mapped_ = nullptr;

    // Prefix-cache snapshot (prefill-produced state at a kPrefixBoundary multiple; KV/indexer pool are positional and stay in place)
    PrefixBacking* backing_ = nullptr;
    uint64_t backing_hits_ = 0;
    bool restore_from_backing(const std::vector<int32_t>& tokens, int pos, std::string& err);
    void store_to_backing(const std::vector<int32_t>& tokens, int pos);
    PrefixState prefix_prim_;          // the primary sequence's prefix cache
    PrefixState prefix_dummy_;         // a bound sequence that keeps no prefix cache
    PrefixState* px_ = &prefix_prim_;  // the prefix cache of the bound sequence
    uint64_t prefill_epoch_ = 0;       // counts the prefills of all sequences
    KvTierManager* tiers_cur_ = &kv_tiers_;   // the KV manager of the bound sequence
    void capture_prefix_snapshot(int pos);
    void restore_prefix_snapshot();

    // DFlash2 state & workspace
    uint16_t* d_pf_dflash_aux_ = nullptr; // [kPrefillMaxChunk, 5 * 2048]
};

}  // namespace bfuzed
