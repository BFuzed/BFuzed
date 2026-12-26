#include "models/muse/plan.hpp"

#include "cache/direct_file.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/pictures.hpp"
#include "models/muse/setup.hpp"
#include "models/muse/two_clock.hpp"

#include <algorithm>
#include <filesystem>

namespace bfuzed::muse {
namespace {
// What a loaded engine holds in RAM beside what its cards read there: the program; and the encoder of pictures, where there is plenty.
constexpr uint64_t kProgram = 1200ull << 20, kEncoder = 2700000000ull, kPlenty = 16ull << 30;

class Plan : public Forecaster {
public:
    Plan(const PlanFacts& f) : facts_(f) {}
    ChosenCards cards;
    std::string drafter;                                      // its file; empty: there is none
    uint64_t drafter_card = 0;
    std::shared_ptr<const Model::Tables> tables;

    uint64_t token_bytes(const KvForms& kv) const override { return static_cast<uint64_t>(KvCache::token_bytes(kv)); }

    Forecast with(const config::EngineConfig& c) override {
        Forecast r;
        ChosenCards chosen;
        chosen.visible = cards.visible, chosen.known = cards.known;
        if (!choose_cards(c.experts.gpu, c.paths.model, chosen, r.why)) return r;
        std::vector<const PlanCard*> fact;
        for (size_t i = 0; i < std::max<size_t>(chosen.choice.cards.size(), 1); ++i) {
            const int at = i < chosen.choice.cards.size() ? chosen.choice.cards[i] : 0;
            fact.push_back(facts_.of(at < static_cast<int>(chosen.visible.size()) ? chosen.visible[static_cast<size_t>(at)].smi : at));
            if (!fact.back()) { r.why = "No NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed)."; return r; }
        }
        r.ram_free = host_available(facts_.host);
        const auto none_of_it = [&](Forecast::Short of, uint64_t bytes, const std::string& why) {                         // nothing is placed: the cards as they are
            r.of = of, r.short_bytes = bytes, r.why = why;
            r.card.clear();
            for (const PlanCard* c : fact) r.card.push_back({c->index, c->name, c->free.total, c->free.card, 0, 0, 0, c->free.card});
            return r;
        };
        if (c.draft.kind == config::DraftKind::DFlash2 && !drafter_card) return none_of_it(Forecast::Short::None, 0, "The draft model is not there.");
        const bool draft = c.draft.kind != config::DraftKind::None && drafter_card, pictures = c.mode == config::RunMode::Serve && c.server.vision != "off";
        const uint64_t d = draft ? drafter_card : 0, spare = pictures ? PictureService::card_bytes() : 0;
        const int64_t context = c.model.max_seq_given ? c.model.max_seq_len : 0;
        if (pictures) r.vision_ram = r.ram_free > kPlenty ? kEncoder : 0, r.vision_picture = spare;

        const uint64_t limit = c.experts.vram.given ? mem_spec_bytes(c.experts.vram, fact[0]->free.total) : 0;
        if (limit && limit > free_by_both(fact[0]->free)) return none_of_it(Forecast::Short::Vram, limit - free_by_both(fact[0]->free), "The VRAM limit is larger than the VRAM that is free.");
        Setup s = setup(c, chosen.split, context, {fact[0]->free.own, limit, spare, d, fact[0]->free.pages});
        s.model.verify = false;
        std::vector<CardHas> have;
        for (size_t i = 0; i < fact.size(); ++i) {
            CardHas h{fact[i]->free, chosen.visible.empty() ? 0 : chosen.visible[static_cast<size_t>(chosen.choice.cards[i])].mem_gbps};
            if (!i) h.free.own -= std::min(h.free.own, d), h.free.card -= std::min(h.free.card, d);
            have.push_back(h);
        }
        std::vector<Model::Planned> planned;
        if (!Model::plan(s.model, have, planned, r.why, &tables)) return none_of_it(Forecast::Short::Vram, 0, r.why);

        // behind the load: the windows, the prompt's buffers, the kernels; what is left is for conversations
        const ModelInfo& m = planned[0].info;
        const bool several = several_at_once(s, m, draft), two = !several && draft && m.two_clocks;
        const uint64_t buffers = s.model.split.card.size() > 1 ? s.model.split.window : beside(s, several, two, draft);
        const uint64_t drafting = draft ? drafter_context_bytes() : 0;
        r.context = kMaxContext;
        bool in_ram = false;
        for (size_t i = 0; i < planned.size(); ++i) {
            const Model::Planned& p = planned[i];
            size_t at = 0;
            while (at + 1 < fact.size() && s.model.split.card.size() > 1 && s.model.split.card[at] != p.stage.device) ++at;
            const uint64_t weights = p.info.card_bytes + p.info.slot_bytes + (at ? 0 : d), taken = p.info.card_bytes + p.tables + p.info.slot_bytes + buffers + kGraphsOnCard;
            CardFree left = have[at].free;
            left.own -= std::min(left.own, taken + kKernels), left.card -= std::min(left.card, taken);
            const uint64_t keep = at ? 0 : spare + (several ? drafting : 0);
            const uint64_t room = several ? room_for_conversations(left, p.info.less, s.batch.keep) : room_on_card(left, {0, two ? kUntouchedTwo : kUntouched});
            const uint64_t mine = room > keep ? room - keep : 0;
            const int64_t fits = several ? KvCache::positions(mine, p.stage.first, p.stage.last, c.model.kv) - kSpareCells : tokens_in(left, p.stage, c.model.kv, keep, two ? kUntouchedTwo : kUntouched);
            r.context = std::min(r.context, std::max<int64_t>(fits, 0));
            Forecast::Card card{fact[at]->index, fact[at]->name, fact[at]->free.total, fact[at]->free.card, weights, mine, taken - (weights - (at ? 0 : d))};
            card.left = card.free - std::min(card.free, card.weights + card.buffers + card.conversations);
            r.card.push_back(card);
            r.ram_weights += p.info.ram_bytes;
            in_ram = in_ram || p.info.ram_bytes;
        }
        if (several) r.context = std::min(std::max(r.context, context ? context : kLeastContext), context ? context : kMaxContext);                                     // the weights have left room for the least one
        else r.context = context || s.one.model.card_limit ? (context ? context : kLeastContext) : std::max(r.context, kLeastContext);
        r.parallel = c.mode != config::RunMode::Serve || !several ? 1 : s.asked ? s.asked : config::kMostParallel;
        r.spec = draft ? "dflash2" : "none";
        if (!draft && c.draft.kind != config::DraftKind::None) r.no_draft = "The draft model is not there.";
        r.fast_prefill = fast_prompt(c.prefill.fast, m.level);
        std::vector<int> compute;
        for (const int at : chosen.choice.cards) if (at < static_cast<int>(chosen.visible.size())) compute.push_back(10 * chosen.visible[static_cast<size_t>(at)].cc_major + chosen.visible[static_cast<size_t>(at)].cc_minor);
        r.fast_decode = fast_replies(c.model.fast_decode, m.level, compute);
        r.whole = !in_ram;
        for (size_t i = 0; i < r.card.size(); ++i) {          // for a lossless file the start gives up every margin before it gives up its two clocks: beside a program that holds the card, every window would then wait for memory
            const uint64_t need = r.card[i].weights + r.card[i].buffers, there = r.card[i].free + kCardKeeps;
            if (!fact[0]->free.pages || need <= there) continue;
            r.of = Forecast::Short::Vram, r.short_bytes = need - r.card[i].free;
            r.why = "Other programs hold the card.";
            return r;
        }
        r.conversation_fixed = drafting + KvCache::bytes(KvCache::kRing, 0, kLayers, c.model.kv) - token_bytes(c.model.kv) * KvCache::kRing;                        // the rings of the window layers
        r.conversation_full = KvCache::bytes(r.context + kSpareCells, 0, kLayers, c.model.kv) + drafting;
        const uint64_t tables = kWordTable + (draft ? kCodebooks : 0), other = kProgram + r.vision_ram;
        r.ram_engine = tables + other;
        if (const RamLack lack = ram_lack(c, facts_.host, r.ram_weights + tables, other); lack.bytes) {
            r.of = Forecast::Short::Ram, r.short_bytes = lack.bytes, r.locked = lack.locked;
            r.why = "There is too little free RAM.";
            return r;
        }
        r.fits = true;
        return r;
    }

private:
    static constexpr uint64_t kGraphsOnCard = 128ull << 20;
    static constexpr uint64_t kKernels = 128ull << 20;        // that the runtime counts by the time the conversations get their room
    // The buffers of the port that will be made.
    static uint64_t beside(const Setup& s, bool several, bool two, bool draft) {
        PromptConfig p;
        p.rows = several ? s.batch.prompt_rows : s.one.prompt_rows;
        p.tap_rows = draft ? p.rows / 2 : 0;
        if (two) return Window::bytes(TwoClock::exact_window()) + Window::bytes(TwoClock::fast_window()) + TwoClock::bytes() + PromptPath::bytes(p);
        WindowConfig w;
        w.rows = several ? dense::kMaxRows : static_cast<int>(kPromptTail);
        w.taps = draft;
        return Window::bytes(w) + PromptPath::bytes(p);
    }
    const PlanFacts facts_;
};

}  // namespace

std::unique_ptr<Forecaster> forecaster(const config::EngineConfig& c, const PlanFacts& facts, std::string& err) {
    auto p = std::make_unique<Plan>(facts);
    p->cards.visible = gpu::read_visible_cards(p->cards.known);
    if (c.draft.kind == config::DraftKind::Mtp) { err = "--spec mtp: this model has no MTP head. Its draft model is DFlash2."; return nullptr; }
    p->drafter = std::find(c.given.begin(), c.given.end(), "--model-draft") != c.given.end() ? c.paths.dflash : drafter_beside(c.paths.model);
    set_cached_reads(std::vector<std::string>{c.paths.model, p->drafter});                                                 // as memory/reports.cpp
    if (std::error_code none; !p->drafter.empty() && std::filesystem::is_regular_file(p->drafter, none)) p->drafter_card = drafter_bytes(p->drafter);
    std::vector<Model::Planned> out;
    ModelConfig only;
    only.file = c.paths.model, only.verify = false;
    CardHas none;
    none.free.own = none.free.card = none.free.total = 1ull << 40;
    if (!Model::plan(only, {none}, out, err, &p->tables)) return nullptr;
    p->weights = out[0].info.card_bytes;
    return p;
}

}  // namespace bfuzed::muse
