#include "models/qwen/plan.hpp"

#include "kv/kv_dtype.hpp"
#include "memory/start_plan.hpp"
#include "models/qwen/settings.hpp"

#include <algorithm>

namespace bfuzed::qwen {
namespace {
// Pictures: the encoder's weights lie in RAM, its passes borrow the room of experts; a second card or the CPU keeps nothing on the main card.
constexpr uint64_t kEncoder = 920ull << 20, kPicture = 3ull << 30;

uint64_t kv_token(int layers, int kv_dtype) { return static_cast<uint64_t>(layers) * static_cast<uint64_t>(kv_block_bytes(kv_dtype) / kKvBlockTokens + 128); }   // the indexer's keys: 128 floats for four tokens of a layer

class Plan : public Forecaster {
public:
    Plan(const PlanFacts& f) : facts_(f) {}
    ChosenCards cards;
    StartSizes plain, mtp;                                    // of the file, without and with the layer of the MTP head (read when it is asked for)

    uint64_t token_bytes(const KvForms& kv) const override { return kv_token(kQsaLayers, kv_tag_of(kv)); }

    // Auto takes the shortest context when no longer one fits, so that one decides.
    bool fits(const config::EngineConfig& c) override {
        config::EngineConfig shortest = c;
        if (!c.model.max_seq_given) shortest.model.max_seq_len = kAutoContexts[std::size(kAutoContexts) - 1], shortest.model.max_seq_given = true;
        return with(shortest).fits;
    }

    Forecast with(const config::EngineConfig& c) override {
        Forecast r;
        EngineConfig cfg;
        SpecOptions spec;
        ChosenCards chosen;
        chosen.visible = cards.visible, chosen.known = cards.known;
        if (!choose_cards(c, cfg, chosen, r.why)) return r;
        engine_settings(c, cfg, spec);
        const auto fact = [&](size_t i) -> const PlanCard* {
            if (i >= chosen.choice.cards.size()) return nullptr;
            const int at = chosen.choice.cards[i];
            return facts_.of(at < static_cast<int>(chosen.visible.size()) ? chosen.visible[static_cast<size_t>(at)].smi : at);
        };
        const PlanCard* const main = fact(0);
        if (!main) { r.why = "No NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed)."; return r; }
        StartFacts f;
        f.card = main->free;
        if (const PlanCard* const second = fact(1)) f.second = second->free;
        f.host = facts_.host;
        if (!chosen.visible.empty()) f.sm86 = chosen.visible[static_cast<size_t>(chosen.choice.cards[0])].cc_major == 8 && chosen.visible[static_cast<size_t>(chosen.choice.cards[0])].cc_minor == 6;
        const bool pictures = c.mode == config::RunMode::Serve && c.server.vision != "off";
        if (pictures) r.vision_ram = kEncoder + cfg.vision_host_bytes, r.vision_picture = c.server.vision == "dynamic" ? kPicture : 0;
        if (pictures) cfg.vision_host_bytes += kEncoder;
        if (cfg.draft_mode == SpecMode::MTP && !mtp.mtp && !read_start_sizes(c.paths.model, true, mtp)) { r.why = "The model file cannot be read."; return r; }
        const StartSizes& sizes = cfg.draft_mode == SpecMode::MTP ? mtp : plain;
        if (!c.model.max_seq_given) cfg.max_seq_len = auto_context(cfg, sizes, f);

        const PlannedStart p = plan_start(cfg, sizes, f);
        const int layers = sizes.mtp ? kKvLayersWithMtp : kQsaLayers;
        r.fits = p.fits;
        r.why = p.why;
        r.of = p.of == PlannedStart::Short::Vram ? Forecast::Short::Vram : p.of == PlannedStart::Short::Ram ? Forecast::Short::Ram : Forecast::Short::None;
        r.short_bytes = p.short_bytes;
        r.locked = p.locked;
        r.context = cfg.max_seq_len;
        r.parallel = c.mode != config::RunMode::Serve ? 1 : c.server.parallel ? c.server.parallel : kBatchMaxSlots;
        r.spec = p.draft == SpecMode::DFLASH2 ? "dflash2" : p.draft == SpecMode::MTP ? "mtp" : "none";
        if (p.draft_reads_file) r.no_draft = "Part of the weights is read from the drive while a reply is written; guessing ahead would make that slower.";
        else if (cfg.draft_mode != SpecMode::NONE && p.draft == SpecMode::NONE) r.no_draft = cfg.draft_mode == SpecMode::MTP ? "The MTP head does not fit in VRAM beside the model." : "The draft model does not fit in VRAM beside the model.";
        r.conversation_full = kv_token(layers, cfg.kv_dtype) * static_cast<uint64_t>(cfg.max_seq_len);
        const uint64_t expert = sizes.expert_bytes / sizes.base.n_experts, slots = p.on_card * sizes.experts.avg_bytes;
        r.whole = p.fits && !p.in_ram && !p.in_file && p.vram.all_vram_fits && p.vram.experts_at_max + static_cast<int>(p.on_second) >= static_cast<int>(sizes.base.n_experts);
        Forecast::Card card{main->index, main->name, f.card.total, f.card.card};
        card.weights = p.dense + p.on_card * expert;
        card.conversations = p.pool > slots ? p.pool - slots : 0;                                          // what no expert fills; a conversation takes the places of experts when it needs more
        card.buffers = p.held - p.dense + p.behind;
        card.left = card.free - std::min(card.free, p.held + p.behind + p.pool);
        r.card.push_back(card);
        if (p.on_second) {
            const PlanCard& second = *fact(1);
            Forecast::Card s{second.index, second.name, second.free.total, second.free.card};
            s.weights = p.on_second * expert;
            s.buffers = p.second_held - std::min(p.second_held, s.weights);
            s.left = s.free - std::min(s.free, s.weights + s.buffers);
            r.card.push_back(s);
        }
        r.ram_free = host_available(f.host);
        r.ram_weights = p.in_ram * expert;
        r.ram_engine = p.ram_other + p.ram_cold + p.ram_spare;
        r.disk_weights = p.in_file * expert;
        return r;
    }

private:
    const PlanFacts facts_;
};

}  // namespace

std::unique_ptr<Forecaster> forecaster(const config::EngineConfig& c, const PlanFacts& facts, std::string& err) {
    auto p = std::make_unique<Plan>(facts);
    if (!read_start_sizes(c.paths.model, false, p->plain)) { err = "'" + c.paths.model + "' cannot be read, is damaged or not complete, or was made for another version of this program."; return nullptr; }
    p->cards.visible = gpu::read_visible_cards(p->cards.known);
    p->weights = p->plain.dense.card_bytes + p->plain.base.embed_bytes + p->plain.expert_bytes;
    return p;
}

}  // namespace bfuzed::qwen
