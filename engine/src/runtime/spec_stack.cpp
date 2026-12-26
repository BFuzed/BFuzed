// See spec_stack.hpp.
#include "spec_stack.hpp"

#include "../engine.hpp"
#include "planner_prices.hpp"

namespace bfuzed {
bool SpecStack::create(BFuzedEngine& engine, const SpecOptions& opt, std::string& err) {
    if (!engine.window().ready()) { err = "decode: the window engine is not initialised"; return false; }
    SpecOptions local_opt = opt;
    const EngineConfig& c = engine.config();
    if ((local_opt.kind == DraftKind::DFlash2 || local_opt.kind == DraftKind::Mtp) && c.draft_mode == SpecMode::NONE) {
        // The start budget turned the drafter off: DFlash2 displacement cannot beat plain on this card / context, or the MTP head does not fit it.
        local_opt.kind = DraftKind::None;
    }
    if (local_opt.kind != DraftKind::None) {
        // The planner's prices from this machine's rates (runtime/planner_prices.hpp).
        const MachineRates& rates = engine.machine_rates();
        if (local_opt.miss_ms <= 0.0) {
            const double link = planner_link_gbps(rates, engine.link_again());
            // Exposed per-miss cost (~1.10x raw H2D time: DMA + victim check + write-back; ~0.087 ms on d16, ~0.045 ms on 6.59 at 57 GB/s).
            const double ms = planner_miss_ms(link, static_cast<double>(engine.avg_expert_bytes()));
            if (ms > 0.0) local_opt.miss_ms = ms;
        }
        if (local_opt.file_ms <= 0.0) local_opt.file_ms = planner_file_ms(rates);   // priced only for experts that live in the model file
        DrafterEnv env;
        env.model = &engine.model();
        env.refs = engine.window().refs();
        env.max_seq = c.max_seq_len;
        env.draft_vocab_path = c.draft_vocab_path;
        env.draft_vocab_size = c.draft_vocab_size;
        env.dflash = c.dflash_path;
        env.draft_fp8 = c.draft_fp8;
        env.kv = engine.kv_view();
        env.rope_cos = engine.rope_cos();
        env.rope_sin = engine.rope_sin();
        env.rope_map = engine.rope_map();
        env.cache = engine.expert_cache().device_view();
        if (!drafters.create(local_opt.kind, env, engine.window().stream(), err)) return false;
        engine.attach_drafters(&drafters);
    }
    return runner.init(engine.window(), &drafters, local_opt, err);
}

}  // namespace bfuzed
