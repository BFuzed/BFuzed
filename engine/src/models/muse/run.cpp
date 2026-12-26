#include "models/muse/run.hpp"

#include "app/cli.hpp"
#include "cache/direct_file.hpp"
#include "cache/file_walk.hpp"
#include "cache/load_progress.hpp"
#include "config/gpu_select.hpp"
#include "memory/memory_now.hpp"
#include "memory/memory_probe.hpp"
#include "memory/reports.hpp"
#include "memory/vmm.hpp"
#include "model_loader.hpp"
#include "models/muse/batch_port.hpp"
#include "models/muse/pictures.hpp"
#include "models/muse/port.hpp"
#include "models/muse/program.hpp"
#include "models/muse/setup.hpp"
#include "product.hpp"
#include "util/console.hpp"
#include "weights/f16sum.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>

namespace bfuzed::muse {
namespace {
// The engine: one of the two ports. `several` answers several requests at once, `one` a request at a time, and a lossless model with parts in RAM by two clocks.
struct Engine {
    std::shared_ptr<Model> model;
    std::unique_ptr<BatchPort> several;
    std::unique_ptr<MusePort> one;
    bool fast = false;                                        // prompts are computed in INT8 (PromptConfig::fast)
    bool fast_decode = false;                                 // replies are (Model::set_bytes)
    bool drafter = false;
    bool no_ram = false;                                      // why there is none: too little RAM

    EnginePort& port() const { return several ? static_cast<EnginePort&>(*several) : *one; }
    int64_t context() const { return several ? several->context() : one->context(); }
};

// Ten times the major number of a card's compute capability and the minor one, of all cards of the model; empty: one does not say.
std::vector<int> compute_of(const Model& m) {
    std::vector<int> all;
    for (const dense::Stage& card : m.stages()) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, card.device) != cudaSuccess || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, card.device) != cudaSuccess) return {};
        all.push_back(10 * major + minor);
    }
    return all;
}

// Whether the files of this start stay in the memory that the computer has to spare (cache/file_walk.hpp): where it has room for them beside the word table, twice while it is decoded, and the weights that go
// beyond the card.
void keep_files(const std::string& model, const std::string& drafter, uint64_t card) {
    constexpr uint64_t kWords = 7ull << 30;
    std::error_code none;
    std::vector<std::string> file = {model};
    if (!drafter.empty()) file.push_back(drafter);
    uint64_t bytes = 0;
    for (const std::string& f : file)
        if (const std::uintmax_t n = std::filesystem::file_size(f, none); !none) bytes += n;
    set_cached_reads(worth_keeping(model, bytes, kWords + (bytes > card ? bytes - card : 0)) ? file : std::vector<std::string>{});
}

// `drafter`: its file, or empty. `context`: tokens; 0: what fits on the card. Of the main card: `free` was free at first, `limit` is the most the engine may take, 0: all, `spare` is borrowed for a while now and then.
bool start_on(const SplitConfig& split, const config::EngineConfig& c, const std::string& drafter, int64_t context, uint64_t free, uint64_t limit, uint64_t spare, Engine& out, std::string& err) {
    const config::SidecarChoice sums = config::locate_sidecar(c.paths.model, c.paths.model_sidecar, c.paths.no_checksums);
    if (!sums.found && !load_progress::given_up()) console::warn("%s\n", console::reason(config::checksums_line(c.paths.model, sums)));       // (a start that nobody wants any more has not read the header either)
    std::atomic<bool> stop{false};                            // one of the two files is not to be had: then nobody reads the other one to its end
    std::shared_ptr<DrafterWeights> weights;
    if (!drafter.empty() && !(weights = begin_drafter(drafter, err, config::locate_sidecar(drafter, "", c.paths.no_checksums).path, &stop))) return false;

    CardFree now;
    Setup s = setup(c, split, context, {free, limit, spare, weights ? drafter_bytes(*weights) : 0, card_free(now) && now.pages});
    s.model.sums = sums.path;
    s.model.verify = sums.found;                              // a file without checksums starts without them
    s.model.keep = cached_reads_for(c.paths.model);
    s.model.stop = &stop;
    s.model.room_in_ram = [&](uint64_t bytes, std::string& why) {
        if (!bytes && !c.experts.ram_reserve.given && host_available_now() > kWordTable + (10ull << 30)) return true;       // a few milliseconds are not worth the question
        HostProbe host;
        std::string note;
        int here = 0;
        cudaGetDevice(&here);
        const RamLack lack = probe_host(here, host, note) ? ram_lack(c, host, bytes + kWordTable, 0) : RamLack{};
        if (!lack.bytes) return true;
        out.no_ram = true;
        std::string options = lack.locked ? "" : c.experts.ram_reserve.given ? "close other programs | a smaller --ram-reserve" : "close other programs";
        if (bytes) options += (options.empty() ? "" : " | ") + std::string("a larger --vram | a shorter --ctx-size | a smaller level");
        why = "Not enough RAM to start: " + format_gb(lack.bytes) + " more needed than " + (lack.locked ? "the system lets one program use" : "there is") + (options.empty() ? "" : "\nOptions: " + options);
        return false;
    };
    load_progress::step("weights");
    if (!(out.model = Model::load(s.model, err))) stop = true;
    if (std::string why; weights && !drafter_there(*weights, why)) {
        if (!why.empty()) err = why;
        return false;
    }
    if (!out.model) return false;
    const ModelInfo& m = out.model->info();
    console::detail("  read %.1f GB in %.1f s, %.1f GB/s; the files %s\n", static_cast<double>(m.read_bytes) / 1e9, m.read_seconds, static_cast<double>(m.read_bytes) / 1e9 / std::max(m.read_seconds, 1e-3),
                    s.model.keep ? "stay in the memory that the computer has to spare, for the next start" : "do not stay in memory");
    out.drafter = weights != nullptr;
    if (m.level == kLevelLossless && c.prefill.fast == config::FastMode::On) console::warn("--fast-prefill has no effect with BFuzed16\n");
    if (m.level == kLevelLossless && c.model.fast_decode == config::FastMode::On) console::warn("--fast-decode has no effect with BFuzed16\n");
    out.fast = s.one.fast_prompt = s.batch.fast_prompt = fast_prompt(c.prefill.fast, m.level);
    out.fast_decode = fast_replies(c.model.fast_decode, m.level, compute_of(*out.model));
    out.model->set_bytes(out.fast_decode);
    if (weights) set_bytes(*weights, out.fast_decode);
    load_progress::step("first windows");
    if (several_at_once(s, m, weights != nullptr)) {
        if (weights) s.batch.drafter = [weights, m = out.model.get()](const Batch& at, std::string& e) { return Drafters::make(weights, {m->embedding(), &m->head(), at.scratch()}, at.places(), e); };
        if (!(out.several = BatchPort::make(out.model, s.batch, err))) return false;
    } else if (!(out.one = MusePort::make(out.model, weights, s.one, err))) {
        return false;
    }
    load_progress::told();
    if (out.model->next())
        for (const Model* p = out.model.get(); p; p = p->next().get())
            console::detail("  GPU %d: layers %d-%d, %.1f GB in VRAM, %.1f GB in RAM\n", p->device(), p->first(), p->last() - 1, static_cast<double>(p->info().card_bytes) / 1073741824.0, static_cast<double>(p->info().ram_bytes) / 1073741824.0);
    // of a lossless file with parts in RAM, whether its high planes run ahead on the card; and what a token of a conversation takes there, and how many there is room for
    const char* const clocks = m.level != kLevelLossless || !m.ram_bytes ? "" : out.one && out.one->two_clocks() ? ", two clocks" : ", one clock";
    console::detail("  loaded in %.1f s: %.2f GB in VRAM, %.2f GB in RAM | context %lld tokens, --kv %s: %.1f KB a token, room for %lld | %s%s%s%s | %s\n", m.seconds,
                 static_cast<double>(m.card_bytes) / 1e9, static_cast<double>(m.ram_bytes) / 1e9, static_cast<long long>(out.context()), console::ours(kv_forms_name(c.model.kv)), static_cast<double>(KvCache::token_bytes(c.model.kv)) / 1e3,
                 static_cast<long long>(std::max(out.context(), tokens_that_fit(*out.model, c.model.kv, spare))), weights ? "DFlash2" : "no drafter", console::ours(clocks), out.fast ? " | fast prefill" : "", out.fast_decode ? " | fast decode" : "",
                 console::ours(out.one ? "one request at a time" : s.asked ? (std::to_string(s.asked) + " requests at once").c_str() : "as many requests at once as there is memory for"));
    if (m.high_in_ram) console::warn("%.1f GB of the model run from RAM; a shorter --ctx-size or --kv int8 is faster\n", static_cast<double>(m.ram_bytes) / 1073741824.0);
    return true;
}

// `pictures`: null, or gets its tower here, before the free memory is counted. A second card that nobody asked for and the model does not need must not keep the engine from starting.
bool start_engine(const config::EngineConfig& c, const std::string& drafter, int64_t context, PictureService* pictures, Engine& out, std::string& err) {
    load_progress::step("card");
    ChosenCards cards;
    if (!choose_cards(c.experts.gpu, c.paths.model, cards, err)) return false;
    if (!cards.choice.warning.empty()) console::warn("%s\n", console::reason(cards.choice.warning));
    if (cards.known && !cards.visible.empty()) gpu::apply_gpu_choice(cards.choice, cards.visible);
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) { err = "no NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed)."; return false; }
    int device = 0;
    cudaDeviceProp card{};
    if (cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&card, device) == cudaSuccess)
        console::detail("  card: %s, %.1f of %.1f GB free | RAM: %.1f of %.1f GB available\n", console::ours(card.name), static_cast<double>(free) / 1073741824.0, static_cast<double>(total) / 1073741824.0,
                        static_cast<double>(host_available_now()) / 1073741824.0, static_cast<double>(host_total_now()) / 1073741824.0);
    else cudaGetLastError();
    load_progress::step("files");
    // addresses for as many conversations as there may be, each of the longest context with its drafter's, and for the weights that have memory of their own: before any RAM is locked
    keep_files(c.paths.model, drafter, total);
    vmm::set_aside(static_cast<uint64_t>(config::kMostParallel) * (KvCache::bytes(kMaxContext + kSpareCells, 0, kLayers, c.model.kv) + drafter_context_bytes()) + 4 * static_cast<uint64_t>(total));
    if (pictures) {
        if (!pictures->open(c.paths.model, host_available_now() > 16ull << 30, c.server.ffmpeg_dir, err)) return false;   // its weights stay in RAM where there is plenty
        console::detail("  %s\n", console::reason(pictures->describe()));
    }
    const uint64_t limit = c.experts.vram.given ? mem_spec_bytes(c.experts.vram, total) : 0, spare = pictures ? PictureService::card_bytes() : 0;
    if (CardFree now; limit && card_free(now)) {              // more than there is
        VramBudget none;
        if (!resolve_vram(c.experts.vram, {total, free_by_both(now)}, {}, [](uint64_t) { return MustsResult{}; }, none, err)) return false;
    }
    if (start_on(cards.split, c, drafter, context, free, limit, spare, out, err)) return true;
    if (!cards.extra || load_progress::given_up()) return false;
    console::warn("The second GPU is not used: %s\n", console::reason(err));
    out = Engine{};
    err.clear();
    return start_on({}, c, drafter, context, free, limit, spare, out, err);
}

// The prompt cache of a port. What the cells of its conversations depend on: the model file, how many of its layers run, and on which cards; the forms the cells have and how they lie; how prompts
// and replies are computed.
template <class Port>
void use_cache(const config::EngineConfig& c, const Engine& e, Port* port, Served& s) {
    s.set_cache = [port](PrefixBacking* b) { port->set_cache(b); };
    s.keep_all = [port] { port->keep_all(); };
    s.cache.page_bytes = port->page_bytes();
    s.cache.activity = &port->activity();
    s.cache.boundary = kPlace;
    s.cache.later = Parked::most_bytes(port->slots());
    const auto put = [&id = s.cache.identity](const void* p, size_t n) { id.insert(id.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    F16Sums sums;
    std::string none;
    if (const config::SidecarChoice there = config::locate_sidecar(c.paths.model, c.paths.model_sidecar, c.paths.no_checksums); there.found && sums.load(there.path, none)) {
        put(sums.manifest, sizeof(sums.manifest));
    } else {                                                  // the file's size and time say which one it is
        uint64_t bytes = 0, time = 0;
        f16_file_identity(c.paths.model, bytes, time);
        put(&bytes, sizeof(bytes)), put(&time, sizeof(time));
    }
    for (const dense::Stage& card : e.model->stages()) put(&card.first, sizeof(card.first)), put(&card.last, sizeof(card.last));
    put(&c.model.kv.k, sizeof(KvForm)), put(&c.model.kv.v, sizeof(KvForm)), put(&KvCache::kLayout, sizeof(KvCache::kLayout));
    const uint8_t fast = static_cast<uint8_t>(e.fast | e.fast_decode << 1);
    if (fast) put(&fast, 1);                                  // nothing otherwise: what was stored before there was a choice stays valid
    s.cache.reserve = [bytes = ram_floor(c)] { return bytes; };
}

}  // namespace

int run(const config::EngineConfig& c) {
    std::string err;
    fetch_program();
    const auto failed = [&] { return cli::failed(err); };
    if (!config::validate_shared(c, err)) return cli::failed(err, 2);
    Program p;
    if (!prepare(c, p, err)) return failed();
    if (c.mode == config::RunMode::TokenizeOnly) {
        for (size_t i = 0; i < p.prompt.size(); ++i) std::printf("%s%d", i ? "," : "", p.prompt[i]);
        std::printf("\n");
        return 0;
    }
    int64_t context = c.model.max_seq_given ? c.model.max_seq_len : 0;
    if (c.mode == config::RunMode::Generate && c.gen.max_tokens >= 0) context = std::max(context, static_cast<int64_t>(p.prompt.size()) + c.gen.max_tokens);
    std::shared_ptr<PictureService> pictures;
    if (const std::string& v = c.server.vision; c.mode == config::RunMode::Serve && v != "off") {
        if (v != "dynamic") { err = "--vision '" + v + "': this model reads images on its own card, with memory borrowed for the request: off or dynamic"; return failed(); }
        pictures = std::make_shared<PictureService>(p.media);
    }
    uint32_t level = kLevelLossless;
    read_model_level(c.paths.model, level);
    cli::loading(kMuseModelAlias, level);
    Engine engine;
    const bool started = [&] {
        const struct Progress { ~Progress() { load_progress::end(); } } ends;
        load_progress::begin(c.paths.model);
        return start_engine(c, p.drafter, context, pictures.get(), engine, err);
    }();
    if (!words_there(p, err)) return failed();
    if (uint64_t least = 0, most = 0; !started && !engine.no_ram && c.experts.vram.given && vram_limits(c, least, most) && mem_spec_bytes(c.experts.vram, most) < least && !c.experts.vram.percent)
        err = "Not enough GPU memory to start: --vram allows " + format_gb(mem_spec_bytes(c.experts.vram, 0)) + ", needs at least " + format_gb(least) + "\nOptions: a larger --vram | a shorter --ctx-size | --kv int8 | a smaller level";
    if (!started) return failed();
    cli::Ready ready;
    ready.seconds = engine.model->info().seconds;
    for (const Model* m = engine.model.get(); m; m = m->next().get()) {
        ready.card_bytes += m->info().card_bytes, ready.ram_bytes += m->info().ram_bytes;
        cudaDeviceProp card{};
        ready.card_held += card_held(m->device());
        if (cudaGetDeviceProperties(&card, m->device()) == cudaSuccess) ready.card_total += card.totalGlobalMem;
        else cudaGetLastError();
    }
    if (c.mode != config::RunMode::Generate) ready.context = engine.context();
    ready.drafter = engine.drafter ? "DFlash2" : engine.fast || engine.fast_decode ? "none" : "";
    if (engine.fast) ready.drafter += ", fast prefill";
    if (engine.fast_decode) ready.drafter += ", fast decode";
    cli::ready(ready);
    if (c.mode == config::RunMode::Serve) {
        Served s;
        s.context = static_cast<int>(engine.context());
        s.drafter = engine.drafter;
        s.pictures = pictures;
        if (engine.several) use_cache(c, engine, engine.several.get(), s);
        else use_cache(c, engine, engine.one.get(), s);
        set_cached_reads("");                                 // whoever reads the files from now on, to repair something, reads the drive
        return serve(engine.port(), p, c, s, err) ? 0 : failed();
    }
    set_cached_reads("");
    MusePort* const port = engine.one.get();
    if (c.mode == config::RunMode::Chat) { chat(*port, engine.context(), p, c); return 0; }

    const Finished f = generate(*port, engine.context(), p, c, err);
    if (!f.ok) return failed();
    const JobEnd& end = f.end;
    const PortInfo i = port->info();
    cli::speed(end.prompt_tokens, end.cached_tokens, i.last_prefill_tps, end.completion_tokens, i.last_decode_tps);
    console::detail("  %.2f tokens a window%s\n", port->stats().cycles ? static_cast<double>(port->stats().tokens) / static_cast<double>(port->stats().cycles) : 0.0, end.hit_stop ? ", ended by the model" : "");
    return 0;
}

}  // namespace bfuzed::muse
