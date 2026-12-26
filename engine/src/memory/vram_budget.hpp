#pragma once
// Card-independent VRAM/KV/Prefill budget planner.
// Computes expert pool size S, indexer slots I(L), Hot-KV slot budget B*, prefill chunk C*, spare RAM slots,
// and the reserve for page-locked RAM from the free memory F of the card. Pure host code.
#include <cstdint>
#include <string>

namespace bfuzed {
struct VramInputs {
    double free_gib = 0.0;             // cudaMemGetInfo free GiB after model + HCC + scratch + RoPE
    double desktop_margin_gib = 1.5;   // absolute WDDM desktop margin (nvidia-smi free >= 1.0 GiB)
    double post_cache_gib = 0.40;      // what is allocated after the expert pool (window engine, graphs, drafter) + the driver's full-card reserve
    double kappa_per_pinned_gib = 0.0; // VRAM per GiB of page-locked host RAM (none on Windows)
    uint64_t slot_bytes = 0;           // page unit: largest class slot stride (~4.304 MiB)
    uint64_t avg_expert_bytes = 0;     // mean class-padded bytes per expert (0 = slot_bytes, single-class pool)
    int total_experts = 10240;         // 10240 (40L) or 10496 (41L with MTP)
    int n_kv_layers = 10;              // 10 (plain/DF2) or 11 (MTP)
    int kv_dtype = 0;                  // the tag of the forms of keys and values (kv/kv_dtype.hpp: 0 bf16, 1 fp16, 2 fp8, 3 nvfp4, else a pair)
    int max_seq = 32768;
    int draft_mode = 0;                // 0=none, 1=mtp, 2=dflash2
    int kv_policy = 0;                 // 0=auto, 1=ring, 2=lru
    int kv_hot_tokens_override = 0;    // > 0: the hot KV token budget
    double expert_floor_frac = 0.75;   // minimum expert fraction of S_av (guard, not target)
    int pf_expert_floor = 256;         // minimum expert slots kept during prefill workspace lease
    int max_pf_chunk = 16384;          // user --prefill cap
    double pcie_h2d_gbps = 45.0;       // measured H2D GB/s (or conservative default)
    double pf_comp_tps = 15000.0;      // measured prefill compute tok/s
    double card_mem_gbps = 0.0;        // memory bandwidth of the card (0 = unknown: the reference card of the gate's constants)
    int card_sms = 0;                  // SM count of the card (0 = unknown)
    int peer_experts = 0;              // experts the second card holds (they are no RAM misses; 0 = one card)
    double host_link_gbps = 0.0;       // measured host -> card rate for the drafting gate only (0 = unknown: pcie_h2d_gbps / 45)
};

struct VramPlan {
    int pool_slots = 0;                // total VramPool slots S
    int indexer_slots_max = 0;         // I(max_seq): indexer VRAM slots at max_seq (lazy)
    int hot_kv_slots = 0;              // B*: VRAM slots budgeted for Hot-KV tier
    int hot_kv_tokens = 0;             // approximate token capacity of B* across n_kv_layers
    int expert_slots_at_max = 0;       // S - I(max_seq) - B*
    int expert_floor = 0;              // E_floor = max(512, ceil(phi * S_av))
    int ring_min_tokens = 0;           // sinks + active prefill chunk + decode headroom
    int prefill_chunk = 0;             // C*: optimal prefill chunk for this GPU
    int spare_ram_slots = 0;           // dynamic spare RAM slots = I(max_seq) + B_max + W_pf(C*) + 128
    double cold_kv_ram_max_gib = 0.0;  // upper bound on lazy pinned Cold-KV RAM at max_seq
    bool all_vram_fits = false;        // true when full max_seq KV fits inside B* (zero cold spill)
    double est_decode_bytes_per_tok = 0.0; // modeled PCIe + tiered-overhead equivalent bytes/tok at max_seq
    int experts_at_max = 0;            // experts the E@max pages hold
    double est_kv_bytes_per_tok = 0.0; // the KV part (RAM block fetches + tiered overhead) of est_decode_bytes_per_tok
    std::string note;                  // human-readable diagnostic / small-card hint
};

VramPlan plan_vram(const VramInputs& in);

// DFlash2 (draft_mode == 2) against plain decoding (draft_mode == 0): returns true when DFlash2's
// VRAM displacement pushes expert/KV traffic over a cliff where even optimistic drafting cannot beat plain.
bool vram_draft_loses_to_plain(const VramInputs& in_draft, const VramPlan& p_draft,
                               const VramInputs& in_plain, const VramPlan& p_plain,
                               double* est_draft_ms_out = nullptr, double* est_plain_ms_out = nullptr);

// Compressed vs raw dense weights (the load decision of model_loader's dense_raw): price one window of both. `in_c` / `p_c` are the plan with the
// dense tensors kept compressed in VRAM, `in_r` / `p_r` the plan with them decoded at load (more VRAM, fewer expert slots). Same roofline and miss
// model as the dflash2 gate above. Raw dense weights add to EVERY window (plain step and drafted window alike) the bytes they are bigger than the
// coded form: `extra_read_mib` / the card's memory bandwidth. A drafted window also pays the in-kernel decode of the codec-5 tensors, which is hidden
// under their reads on some cards and not on others, so it is measured: `q_window` = the real window kernels on real codec-5 tensors of the file, coded
// and raw, on this card (model_loader's measure_dense_q_window); its scale is `q_stored_mib` / `q_sample_mib`.
struct DenseRawPrice {
    bool raw = false;          // true: decoding them once at load is cheaper
    double ms_comp = 0.0;      // ms per window with the compressed dense weights (misses + the measured coded-minus-raw kernel time)
    double ms_raw = 0.0;       // ms per window with the raw ones (misses + the extra bytes read)
    double read_ms = 0.0;      // the extra read of the raw tensors per window on this card
    double kernel_ms = 0.0;    // measured: window kernels of all codec-5 dense tensors, coded minus raw (negative = coded is faster)
    bool measured = false;
};
struct DenseRawIn {
    double extra_read_mib = 0.0;     // bytes the raw form is bigger than the coded one, all kept-compressed tensors + hyper-connection matrices
    double q_extra_read_mib = 0.0;   // of the codec-5 tensors alone (covered by the measurement when there is one)
    double q_stored_mib = 0.0;       // stored size of the codec-5 tensors
    bool have_measure = false;       // drafted window with a measurement
    double q_sample_mib = 0.0, q_sample_ms_coded = 0.0, q_sample_ms_raw = 0.0;
};
DenseRawPrice vram_price_dense_raw(const VramInputs& in_c, const VramPlan& p_c, const VramInputs& in_r, const VramPlan& p_r, const DenseRawIn& d);

// Pool slots the configuration cannot run without: the indexer slots of max_seq, the expert floor the planner never goes below (or the
// prefill's expert floor plus its smallest workspace, whichever is more) and one Hot-KV slot.
int vram_must_slots(const VramInputs& in, const VramPlan& plan);

// Pure host geometry helpers shared by the budget planner and KvTierManager.
int kv_block_bytes_layer_host(int kv_dtype);    // 4-token block (K+V, 2 heads), 1 layer: 8192 / 4096 / 2304 B, a pair: 8 rows of keys + 8 rows of values
int kv_page64_bytes_layer_host(int kv_dtype);   // 64-token page (16 blocks), 1 layer: 131072 / 65536 / 36864 B
int kv_indexer_tokens_per_slot(uint64_t slot_bytes, int n_kv_layers);
int kv_hot_pages_per_slot(int kv_dtype, uint64_t slot_bytes);
int kv_pf_workspace_slots(int chunk, int max_seq, int draft_mode, uint64_t slot_bytes);
int kv_default_policy();   // resolved default for KvPolicy::Auto (1=ring, 2=lru; locked by Rule A)

// The expert side's window buffers that grow with the window rows (window/expert_window.hpp, cache/expert_pool.hpp): the EXL3 workspace
// (one for both phases, one chunk of kMoeX2ChunkBytes an 8-row tile; the 8-row engine held two chunks, one a phase) and the plan's group
// tables (32 B a group, at most 8 a row, + the routing [rows][8]). Bytes past what one 8-row window takes, for windows of up to `rows`
// rows (the rows the slots can fill: 8 for one request, so a request alone loses nothing); exl3 = the experts use the EXL3 chain.
inline constexpr uint64_t kMoeX2ChunkBytes = 4466944ull;   // window/x2_exl3.cuh kChunkBytes (static_assert in window/expert_window.cu)
double moe_window_extra_gib(int rows, bool exl3);

}  // namespace bfuzed
