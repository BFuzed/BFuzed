#pragma once
// Builds the drafter of a run (DFlash2 or MTP) on the window engine's device values, with its
// proposal-side head (a shortlist of lm_head rows: drafts only, the target verifies the full vocabulary).
#include "runner.hpp"
#include "../cache/device_cache_view.hpp"   // DeviceCacheView
#include "window_engine.hpp"
#include "../kv/rope_map.hpp"

#include <memory>
#include <string>

namespace bfuzed {
struct LoadedModel;
class DFlash2Gpu;
class MtpDrafter;
class MtpBatch;

struct DrafterEnv {
    const LoadedModel* model = nullptr;
    WindowDeviceRefs refs;                    // WindowEngine::refs()
    int max_seq = 0;
    std::string draft_vocab_path;             // token ids of the shortlist, most useful first
    int draft_vocab_size = 32768;             // 0 = every row of lm_head
    std::string dflash;                       // DFlash2: the drafter's .safetensors file
    bool draft_fp8 = false;                   // W8A16 FP8 E4M3 DFlash2 weights
    KvView kv{};                              // MTP: the engine's paged KV view (pool created with kKvLayersWithMtp layers)
    const float* rope_cos = nullptr;          // MTP: [max_seq][32]
    const float* rope_sin = nullptr;
    const RopeMap* rope_map = nullptr;       // MTP: rotary positions of the primary sequence
    DeviceCacheView cache{};                  // MTP: expert cache view with the MTP layer
};

class Drafters {
public:
    Drafters();
    ~Drafters();
    Drafters(const Drafters&) = delete;
    Drafters& operator=(const Drafters&) = delete;

    bool create(DraftKind kind, const DrafterEnv& env, cudaStream_t s, std::string& err);
    void release();
    DraftKind kind() const;
    Drafter* get() const;                     // null for DraftKind::None
    DFlash2Gpu* dflash() const;               // the DFlash2 drafter (null for MTP / none)
    MtpDrafter* mtp() const;                  // the MTP drafter (null for DFlash2 / none)
    // The context the prompt rows go to (append_prompt): another DFlash2 instance on the same weights (a batch slot's drafter, while that slot's
    // prompt is prefilled); null = this run's own drafter.
    void set_prompt_target(DFlash2Gpu* d);
    // MTP: the batch slot whose context the prompt rows go to (a secondary slot's prefill: its own context in `batch`, draft/mtp_batch.hpp);
    // 0 = this run's own drafter. set_mtp_batch: the batch drafter (null: none).
    void set_prompt_slot(int slot);
    void set_mtp_batch(MtpBatch* batch);

    // The one prefill hook: the prompt rows of positions start_pos .. start_pos+n-1, chunk by chunk in order. start_pos == 0
    // starts a new context (a prefix-cache resume keeps the rows before start_pos).
    //   d_aux  [n][5 * 2048] BF16 aux taps        (DFlash2; may be null for MTP)
    //   d_R    [n][8192] final residual rows      (MTP; may be null for DFlash2)
    //   tokens [n] host token ids                 (MTP)
    bool append_prompt(const uint16_t* d_aux, const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s,
                       std::string& err);
    // Which of the two the prefill has to provide.
    bool wants_aux() const { return kind() == DraftKind::DFlash2; }
    bool wants_residuals() const { return kind() == DraftKind::Mtp; }
    // After the first token of a turn, before the first cycle (SpecRunner calls it).
    void begin(int32_t anchor, int pos, cudaStream_t s);
    // The kernels of the drafter's commit, for graph capture (drafted = the cycle ran a draft).
    void record_commit(const int32_t* d_n_keep, int T, bool drafted, cudaStream_t s);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bfuzed
