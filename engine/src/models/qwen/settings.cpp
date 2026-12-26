#include "models/qwen/settings.hpp"

#include "config/spec_auto.hpp"
#include "kv/kv_dtype.hpp"
#include "serve/vision_service.hpp"

namespace bfuzed::qwen {
bool choose_cards(const config::EngineConfig& c, EngineConfig& cfg, ChosenCards& out, std::string& err) {
    if (!gpu::parse_gpu_spec(c.experts.gpu, out.spec, err)) return false;
    if (out.visible.empty()) out.visible = gpu::read_visible_cards(out.known);
    const std::vector<gpu::GpuCard>& visible = out.visible;
    out.choice = gpu::choose_gpus(out.spec, visible, out.known);
    const gpu::GpuChoice& choice = out.choice;
    if (!choice.error.empty()) { err = choice.error; return false; }
    cfg.gpu_peer = choice.cards.size() >= 2 && !choice.auto_decide;
    if (!out.known || visible.empty() || choice.cards.empty()) return true;
    const gpu::GpuCard& main = visible[static_cast<size_t>(choice.cards[0])];
    cfg.link_expected_gbps = gpu::pcie_effective_gbps(main.pcie_gen, main.pcie_width);
    if (out.spec.kind != gpu::GpuSpec::Kind::List && choice.auto_decide) {              // the engine decides about the second one when it knows how much fits on the first
        const gpu::GpuCard& second = visible[static_cast<size_t>(choice.cards[1])];
        cfg.gpu_auto.on = true;
        cfg.gpu_auto.main_label = gpu::card_label(main, choice.cards[0]);
        cfg.gpu_auto.peer_label = gpu::card_label(second, choice.cards[1]);
        cfg.gpu_auto.main_gbps = main.mem_gbps;
        cfg.gpu_auto.peer_gbps = second.mem_gbps;
        cfg.gpu_auto.link_gbps = cfg.link_expected_gbps;
        cfg.gpu_auto.peer_free = second.vram_free;
    }
    return true;
}

std::string engine_settings(const config::EngineConfig& c, EngineConfig& cfg, SpecOptions& spec) {
    std::string line;
    const bool serve = c.mode == config::RunMode::Serve;
    cfg.model_path = c.paths.model;
    cfg.ple_path = c.paths.ple;
    cfg.max_seq_len = c.model.max_seq_len;
    cfg.ple_cache_rows = c.ple.cache_rows;
    cfg.kv_dtype = kv_tag_of(c.model.kv);
    config::DraftKind kind = c.draft.kind;
    if (kind == config::DraftKind::Auto) {
        config::SpecAutoInput in;
        in.drafter_files = config::drafter_files_present(c);
        const config::SpecAutoChoice choice = config::choose_spec(in);
        kind = choice.kind;
        cfg.draft_auto = kind == config::DraftKind::DFlash2;
        if (kind == config::DraftKind::None) line = choice.line;
    }
    cfg.draft_mode = kind == config::DraftKind::Mtp ? SpecMode::MTP : kind == config::DraftKind::DFlash2 ? SpecMode::DFLASH2 : SpecMode::NONE;
    cfg.dflash_path = c.paths.dflash;
    cfg.draft_vocab_path = c.paths.draft_vocab;
    cfg.draft_vocab_size = c.draft.draft_vocab_size;
    cfg.draft_fp8 = true;
    cfg.prefill_chunk = c.prefill.chunk;
    cfg.vram_spec = c.experts.vram;
    cfg.peer_vram_spec = c.experts.peer_vram;
    cfg.ram_spec = c.experts.ram;
    cfg.ram_reserve_spec = c.experts.ram_reserve;
    cfg.parallel_hint = serve ? c.server.parallel : 1;
    cfg.dynamic_vram = c.experts.dynamic_vram;
    cfg.dynamic_ram = c.experts.gives_ram_back();   // an explicit --ram keeps the size that was asked for
    if (serve && c.server.vision != "off") cfg.vision_host_bytes = VisionConfig{}.row_cache_bytes;   // (the encoder's weights are in RAM by the time the engine looks; these rows are still to come)
    cfg.scrub.enabled = c.derived.scrub_enabled;
    cfg.scrub.ram_pass_seconds = c.scrub.ram_pass_s;
    cfg.scrub.gpu_slices_per_s = c.scrub.gpu_slices_per_s;
    cfg.scrub.gpu_blocks = c.scrub.gpu_blocks;

    spec.kind = kind == config::DraftKind::Mtp ? DraftKind::Mtp : kind == config::DraftKind::DFlash2 ? DraftKind::DFlash2 : DraftKind::None;
    spec.k_max = c.derived.spec_k_max;
    spec.suffix_draft = c.draft.suffix_draft;
    return line;
}

}  // namespace bfuzed::qwen
