#include "models/muse/setup.hpp"

#include "memory/memory_probe.hpp"

#include <algorithm>
#include <filesystem>

namespace bfuzed::muse {
namespace {
// Bytes of a weight in the layers of this file: all of it but the word table and the encoder of pictures, which are the same in every file.
double weight_bytes(const std::string& file) {
    constexpr double kOthers = 4.5e9, kWeights = 26.5e9;
    std::error_code none;
    const std::uintmax_t size = std::filesystem::file_size(file, none);
    return none || static_cast<double>(size) < 2 * kOthers ? 0.5 : (static_cast<double>(size) - kOthers) / kWeights;
}

// What has to fit beside the weights, for several requests: their windows, the prompts' buffers, the least context of one conversation or the one that somebody has asked for, and what the port has taken by the time it
// counts its room: its drafter's contexts, the graphs of its windows. The other conversations share what is left.
constexpr uint64_t kGraphs = 128ull << 20;
void make_room(ModelConfig& m, const BatchPortConfig& b, uint64_t drafter, int64_t context) {
    const int64_t least = context ? context : kLeastContext;
    WindowConfig w;
    w.rows = dense::kMaxRows;
    w.taps = drafter != 0;
    w.banks = std::max(1, static_cast<int>(m.split.card.size()));
    PromptConfig p;
    p.rows = b.prompt_rows;
    p.tap_rows = drafter ? b.prompt_rows / 2 : 0;
    const uint64_t buffers = Window::bytes(w) + PromptPath::bytes(p);
    m.beside = buffers + KvCache::bytes(least + kSpareCells, 0, kLayers, b.kv) + b.spare + kGraphs + (drafter ? drafter_context_bytes() : 0);
    m.later = kLaterSeveral;
    if (m.split.card.size() < 2) return;
    m.beside = 0;
    m.split.window = buffers;
    m.split.context = least;
    m.split.wished = context ? 0 : kLongContext;
    m.split.kv = b.kv;
    m.split.reads = drafter;
}

}  // namespace

bool choose_cards(const std::string& text, const std::string& file, ChosenCards& out, std::string& err) {
    gpu::GpuSpec spec;
    if (!gpu::parse_gpu_spec(text, spec, err)) return false;
    if (out.visible.empty()) out.visible = gpu::read_visible_cards(out.known);
    out.choice = gpu::choose_gpus(spec, out.visible, out.known);
    const gpu::GpuChoice& choice = out.choice;
    if (!choice.error.empty()) { err = choice.error; return false; }
    if (choice.cards.size() < 2) return true;
    SplitConfig& split = out.split;
    split.card = {0, 1};
    split.if_needed = choice.auto_decide;
    if (!out.known) return true;
    const gpu::GpuCard &main = out.visible[static_cast<size_t>(choice.cards[0])], &second = out.visible[static_cast<size_t>(choice.cards[1])];
    const double bytes = weight_bytes(file);
    if (main.mem_gbps > 0 && second.mem_gbps > 0 && (main.sm_ghz > 0) == (second.sm_ghz > 0))
        split.speed = {dense::window_speed(main.mem_gbps, main.sm_ghz, main.cc_major, bytes), dense::window_speed(second.mem_gbps, second.sm_ghz, second.cc_major, bytes)};
    const double bus[2] = {gpu::pcie_effective_gbps(main.pcie_gen, main.pcie_width), gpu::pcie_effective_gbps(second.pcie_gen, second.pcie_width)};
    if (bus[0] > 0 && bus[1] > 0) split.bus = {bus[0], bus[1]};
    out.extra = choice.auto_decide && !split.speed.empty() && gpu::share_alike(main, second, split.speed[0], split.speed[1]);
    if (out.extra) split.if_needed = false;
    return true;
}

uint64_t ram_floor(const config::EngineConfig& c, uint64_t total) {
    MemPolicy keep;
    keep.ram_reserve = c.experts.ram_reserve;
    return requested_ram_reserve_bytes(keep, total);
}

RamLack ram_lack(const config::EngineConfig& c, const HostProbe& host, uint64_t read_by_cards, uint64_t other) {
    if (!host.total) return {};
    MemPolicy keep;
    keep.ram_reserve = c.experts.ram_reserve;
    const auto over = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    const uint64_t all = over(read_by_cards + other + least_ram_reserve_bytes(keep, host.total), host_available(host)), locked = over(read_by_cards, host.pin_room);
    return {std::max(all, locked), locked > all};
}

Setup setup(const config::EngineConfig& c, const SplitConfig& split, int64_t context, const OnMainCard& card) {
    Setup s;
    PortConfig& p = s.one;
    p.model.file = c.paths.model;
    p.model.split = split;
    p.spare = card.spare;
    p.kv = c.model.kv;
    p.context = context;
    p.ram_floor = ram_floor(c);
    p.scrub.enabled = c.scrub.enabled;
    p.scrub.ram_pass_seconds = c.scrub.ram_pass_s;
    p.scrub.gpu_slices_per_s = c.scrub.gpu_slices_per_s;
    p.scrub.gpu_blocks = c.scrub.gpu_blocks;
    s.asked = c.server.parallel;
    s.several = c.mode == config::RunMode::Serve && s.asked != 1;
    BatchPortConfig& b = s.batch;
    b.slots = s.asked ? s.asked : config::kMostParallel;
    b.context = context ? context : kMaxContext;              // or what fits
    b.kv = p.kv;
    b.spare = p.spare;
    if (card.limit) {                                         // for all of the engine: the plan of the weights gets what the drafter, which is there already, and the kernels leave
        const uint64_t rest = card.drafter + kLater.own;
        p.model.card_limit = card.limit > rest ? card.limit - rest : 1;
        b.keep = card.free > card.limit ? card.free - card.limit : 0;
    }
    b.ram_floor = p.ram_floor;
    b.scrub = p.scrub;
    b.copies = c.draft.suffix_draft;
    s.model = MusePort::room(p, card.drafter, card.pages);
    if (s.several) make_room(s.model, b, card.drafter, context);
    if (s.several && s.asked) s.model.beside_ram.clear();
    return s;
}

bool fast_prompt(config::FastMode asked, uint32_t level) { return level != kLevelLossless && (asked == config::FastMode::On || (asked == config::FastMode::Auto && level < 500)); }

bool fast_replies(config::FastMode asked, uint32_t level, const std::vector<int>& compute) {
    if (level == kLevelLossless || asked != config::FastMode::Auto) return level != kLevelLossless && asked == config::FastMode::On;
    return level < 500 && !compute.empty() && std::all_of(compute.begin(), compute.end(), [](int c) { return c >= 80 && c <= 88; });
}

}  // namespace bfuzed::muse
