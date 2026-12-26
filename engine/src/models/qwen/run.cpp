#include "models/qwen/run.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "app/cli.hpp"
#include "cache/direct_file.hpp"
#include "cache/file_walk.hpp"
#include "cache/load_progress.hpp"
#include "chat_format.hpp"
#include "config/generation_defaults.hpp"
#include "config/gpu_select.hpp"
#include "config/spec_auto.hpp"
#include "engine.hpp"
#include "host_priority.hpp"
#include "lora/lora_setup.hpp"
#include "memory/start_plan.hpp"
#include "models/qwen/settings.hpp"
#include "model_loader.hpp"
#include "outwriter.hpp"
#include "per_device.hpp"
#include "product.hpp"
#include "runtime/spec_stack.hpp"
#include "sampler.hpp"
#include "serve/documents.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/server_options.hpp"
#include "serve/server_run.hpp"
#include "serve/vision_service.hpp"
#include "tokenizer.hpp"
#include "util/console.hpp"
#include "util/run_log.hpp"
#include "vision/vision.hpp"

namespace bfuzed::qwen {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

ChatMsg message(const char* role, const std::string& text) {
    ChatMsg m;
    m.role = role;
    m.has_content = true;
    m.content_parts.push_back(text);
    return m;
}

ChatOptions chat_options(const config::EngineConfig& c) {
    ChatOptions o;
    if (c.chat.enable_thinking != config::Thinking::Unset) o.enable_thinking = c.chat.enable_thinking == config::Thinking::On ? 1 : 0;
    o.reasoning_effort = config::effort_name(c.chat.reasoning_effort);
    o.preserve_thinking = c.chat.preserve_thinking;
    return o;
}

}  // namespace

namespace {
// The cards, with what there is to say about them. This process sees them alone from here on.
bool take_cards(const config::EngineConfig& c, EngineConfig& cfg, std::string& err) {
    ChosenCards cards;
    if (!choose_cards(c, cfg, cards, err)) return false;
    const gpu::GpuChoice& choice = cards.choice;
    if (!choice.warning.empty()) console::warn("%s\n", console::reason(choice.warning));
    for (const std::string& note : choice.notes) console::detail("  %s\n", console::reason(note));
    if (!cards.known || cards.visible.empty()) return true;
    gpu::apply_gpu_choice(choice, cards.visible);
    if (cards.spec.kind == gpu::GpuSpec::Kind::List) console::detail("  %s\n", console::reason(gpu::gpus_line(choice, cards.visible)));
    else if (!choice.cards.empty() && !choice.auto_decide) console::detail("  card: %s\n", console::ours(gpu::card_label(cards.visible[static_cast<size_t>(choice.cards[0])], choice.cards[0])));
    return true;
}

// The checksums and the adapters, which may need a merged copy of the model.
bool prepare_files(const config::EngineConfig& c, EngineConfig& cfg, std::string& err) {
    // the checksums of the model; a merged copy of it (LoRA adapters of experts) has its own
    config::SidecarChoice sums = config::locate_sidecar(c.paths.model, c.paths.model_sidecar, c.paths.no_checksums);
    cfg.model_sidecar = sums.path;
    if (!c.model.lora.empty()) {
        if (!lora::prepare_lora(c.model.lora, c.model.lora_cache_dir, cfg.model_path, cfg.model_sidecar, cfg.lora, err)) return false;
        if (cfg.model_sidecar.empty() && cfg.model_path != c.paths.model) sums = config::locate_sidecar(cfg.model_path, "", c.paths.no_checksums);
    }
    cfg.model_sidecar = sums.path;
    cfg.verify_integrity = sums.found;
    if (!sums.found) {
        cfg.scrub.enabled = false;
        if (!load_progress::given_up()) console::warn("%s\n", console::reason(config::checksums_line(cfg.model_path, sums)));       // (a start that nobody wants any more has not read the header either)
    }
    return true;
}

// The prompt of --prompt as token ids.
bool prompt_ids(const config::EngineConfig& c, const BpeTokenizer& tok, const ChatOptions& chat, std::vector<int32_t>& ids, std::string& err) {
    std::string text = c.prompt.text;
    if (c.prompt.raw) {
        ids = tok.encode(text);
    } else {
        std::vector<ChatMsg> m;
        if (!c.chat.system_prompt.empty()) m.push_back(message("system", c.chat.system_prompt));
        m.push_back(message("user", text));
        if (!build_chat_prompt_ids(tok, m, nullptr, chat, ids, err)) return false;
    }
    if (ids.empty()) err = "the prompt is empty";
    return !ids.empty();
}

const char* drafter_name(const BFuzedEngine& e) {
    const SpecMode d = e.config().draft_mode;
    return d == SpecMode::DFLASH2 ? "DFlash2" : d == SpecMode::MTP ? "MTP" : "";
}

cli::Ready ready_line(BFuzedEngine& e, double seconds, bool with_context) {
    cli::Ready r;
    r.seconds = seconds;
    const BFuzedEngine::WeightPlaces w = e.weight_places();
    r.card_bytes = w.card + w.second;
    r.ram_bytes = w.ram;
    for (int d = 0; d < (w.second ? 2 : 1); ++d) {
        cudaDeviceProp card{};
        r.card_held += card_held(d);
        if (cudaGetDeviceProperties(&card, d) == cudaSuccess) r.card_total += card.totalGlobalMem;
        else cudaGetLastError();
    }
    if (w.file) {
        char b[96];
        std::snprintf(b, sizeof(b), "%.1f GB read from the drive when needed", static_cast<double>(w.file) / 1e9);
        r.more = b;
    }
    if (with_context) r.context = e.config().max_seq_len;
    r.drafter = drafter_name(e);
    return r;
}

struct Reply {
    std::string text;                                         // all of it, the thinking included
    int tokens = 0;
    double prompt_ms = 0.0, reply_ms = 0.0;
};

// Reads the prompt and writes the reply to the terminal. `max_new` < 0: until the model ends it or the context is full. `keep`: a turn of a chat, whose prompt starts with the turns before it.
bool reply(BFuzedEngine& engine, const BpeTokenizer& tok, SpecStack& decode, const std::vector<int32_t>& ids, const SamplingParams& sampling, int max_new, bool raw, bool thinks, bool keep, Reply& out, std::string& err) {
    const int room = engine.config().max_seq_len - static_cast<int>(ids.size());
    if (room <= 0) { err = "the prompt has " + console::grouped(static_cast<long long>(ids.size())) + " tokens, the context " + console::grouped(engine.config().max_seq_len) + ". Start with a larger --ctx-size."; return false; }
    int32_t first = 0;
    const Clock::time_point t0 = Clock::now();
    if (!(keep ? engine.prefill_with_prefix_cache(ids, first, err) : engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, -1, -1, first, err))) return false;
    out.prompt_ms = ms_since(t0);

    cli::ReplyView view;
    SpecRequest rq;
    rq.sampling = sampling;
    rq.prompt = ids.data();
    rq.n_prompt = ids.size();
    rq.stop_ids = kStopTokens;
    rq.n_stop = 2;
    rq.max_new = max_new < 0 ? room : max_new;
    rq.pos = static_cast<int>(ids.size());
    rq.max_seq = engine.config().max_seq_len;
    GenStats stats;
    const Clock::time_point t1 = Clock::now();
    const bool ok = rq.max_new == 0 || decode.runner.generate(rq, [&](int32_t t, const float*) {
        const std::string piece = tok.decode_token(t);
        out.text += piece;
        ++out.tokens;
        if (keep) engine.append_cached_prefix_token(t);
        if (raw) view.plain(piece);
        else if (thinks && piece == "</think>") thinks = false;
        else if (thinks) view.thinking(piece);
        else view.answer(piece);
        return true;
    }, stats, err);
    out.reply_ms = ms_since(t1);
    view.finish();
    return ok;
}

void show_speed(const Reply& r, int prompt_tokens, int known) {
    const int read = prompt_tokens - known;
    cli::speed(prompt_tokens, known, r.prompt_ms > 0 ? read * 1e3 / r.prompt_ms : 0, r.tokens, r.reply_ms > 0 && r.tokens > 1 ? (r.tokens - 1) * 1e3 / r.reply_ms : 0);
}

void chat(BFuzedEngine& engine, const BpeTokenizer& tok, SpecStack& decode, const config::EngineConfig& c, const ChatOptions& options, const SamplingParams& sampling) {
    std::vector<ChatMsg> conv;
    if (!c.chat.system_prompt.empty()) conv.push_back(message("system", c.chat.system_prompt));
    const size_t start = conv.size();
    uint64_t turn = 0;
    const auto rest = [&] { engine.window().drain(), engine.activity().rest(); };                                     // while the person reads and types
    rest();
    cli::chat([&] { engine.reset_sequence(); conv.resize(start); }, [&](const std::string& text) {
        engine.activity().work();
        const struct Rests { const decltype(rest)& f; ~Rests() { f(); } } rests{rest};
        conv.push_back(message("user", text));
        std::string effort, err;
        std::vector<int32_t> ids;
        Reply r;
        SamplingParams s = sampling;
        s.seed = c.sampling_given.seed ? sampling.seed + turn++ : cli::new_seed();
        if (!normalize_thinking(options, effort, err) || !build_chat_prompt_ids(tok, conv, nullptr, options, ids, err) ||
            !reply(engine, tok, decode, ids, s, c.gen.max_tokens, false, effort != "off", true, r, err)) {
            cli::failed(err);
            conv.pop_back();
            return;
        }
        show_speed(r, static_cast<int>(ids.size()), static_cast<int>(std::max<int64_t>(0, engine.last_prefix_resume_pos())));
        const ParsedAssistant a = parse_assistant_text(r.text, effort != "off");
        ChatMsg m = message("assistant", a.content);
        m.has_reasoning = a.has_reasoning;
        m.reasoning = a.reasoning;
        conv.push_back(m);
    });
}

}  // namespace

int run(config::EngineConfig& c) {
    std::string err;
    fetch_program();
    if (!config::finalize_and_validate(c, err)) return cli::failed(err, 2);
    if (!config::check_input_files(c, err)) return cli::failed(err);
    if (c.mode == config::RunMode::Serve && !c.server.prompt_cache_disk_off && !prompt_cache_folder(c.server.prompt_cache_dir, err)) return cli::failed(err);
    if (std::error_code none; std::find(c.given.begin(), c.given.end(), "--model-draft") != c.given.end() && !std::filesystem::is_regular_file(c.paths.dflash, none))
        return cli::failed("--model-draft: there is no file '" + c.paths.dflash + "'.");                              // never a start without what somebody has chosen
    const ChatOptions options = chat_options(c);
    const bool one = c.mode == config::RunMode::Generate, only_tokens = c.mode == config::RunMode::TokenizeOnly, serve = c.mode == config::RunMode::Serve;
    BpeTokenizer tok;                                         // for the server and a conversation it is read while the model is loaded
    std::string tok_error;
    const auto read_tok = [&] {
        std::string why;
        if (tok.load(c.paths.tokenizer, why)) return true;
        tok_error = "the tokenizer '" + c.paths.tokenizer + "' cannot be read: " + why;
        load_progress::give_up();
        return false;
    };
    std::future<bool> tok_coming = std::async(one || only_tokens ? std::launch::deferred : std::launch::async, read_tok);
    const auto tok_there = [&](std::string& why) {            // a start that was given up for it fails with other words than its own
        if (!tok_coming.valid() || tok_coming.get()) return true;
        why = tok_error;
        return false;
    };
    if ((one || only_tokens) && !tok_there(err)) return cli::failed(err);
    std::vector<int32_t> ids;
    if ((one || only_tokens) && !prompt_ids(c, tok, options, ids, err)) return cli::failed(err);
    if (only_tokens) {
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
    }
    SamplingParams sampling;
    if (!sampling_of(c, sampling, err)) return cli::failed(err);
    console::detail("  sampling: temperature %g, top-p %g, top-k %d\n", static_cast<double>(sampling.temp), static_cast<double>(sampling.top_p), sampling.top_k);
    if (!c.sampling_given.seed) sampling.seed = cli::new_seed();

    uint32_t level = kLevelLossless;
    read_model_level(c.paths.model, level);
    cli::loading(kModelAlias, level);
    cli::not_used(c.given, {"--fast-prefill", "--fast-decode"}, kMuseModelAlias);

    set_host_prio(c.host.priority == config::HostPriority::High ? HostPrio::High : c.host.priority == config::HostPriority::Off ? HostPrio::Off : HostPrio::Normal);
    host_prio_apply_process();
    ple_options().io = c.ple.io == config::PleIoMode::Mmap ? PleIo::Mmap : c.ple.io == config::PleIoMode::Direct ? PleIo::Direct : PleIo::Auto;
    ple_options().inflight = c.ple.inflight;
    // the model file is read through the OS file cache until the engine's first plan decides (cache/direct_file.hpp): a read around the cache before that would make NTFS drop the pages an
    // earlier start left in it
    set_cached_reads(c.paths.model);

    EngineConfig cfg;
    SpecOptions spec;
    if (!take_cards(c, cfg, err)) return cli::failed(err);
    if (const std::string line = engine_settings(c, cfg, spec); !line.empty()) console::detail("  %s\n", console::reason(line));
    if (!prepare_files(c, cfg, err)) return cli::failed(err);
    cudaDeviceProp card{};
    if (cudaGetDeviceProperties(&card, kMainDevice) != cudaSuccess) return cli::failed("no NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed).");
    console::detail("  card: %s, compute capability %d.%d, %.1f GB\n", console::ours(card.name), card.major, card.minor, static_cast<double>(card.totalGlobalMem) / 1073741824.0);
    if (one) cfg.prompt_hint = static_cast<int>(ids.size());

    // Pictures and video: the encoder starts before the engine sizes its expert cache, which is then made around what the encoder keeps. Where a picture, a video or a document may come from is
    // one policy for all of them.
    std::shared_ptr<VisionService> vision;
    std::shared_ptr<DocumentService> documents;
    if (serve) {
        MediaPolicy policy;
        if (!media_policy_of(c, policy, err)) return cli::failed(err, 2);
        DocumentConfig d;
        d.pdfium_dir = c.server.pdfium_dir;
        d.policy = policy;
        documents = std::make_shared<DocumentService>(d);
        console::detail("  %s\n", console::reason(documents->describe()));
        if (c.server.vision != "off") {
            VisionConfig v;
            v.mode = c.server.vision;
            v.pack_path = c.paths.model;
            v.video_max_tokens = c.server.video_max_tokens;
            v.ffmpeg_dir = c.server.ffmpeg_dir;
            v.policy = policy;
            if (!VisionService::start(v, vision, err)) return cli::failed("--vision '" + c.server.vision + "': " + err);
            cfg.vision_vram_bytes = vision->resident_vram_bytes();
            console::detail("  %s\n  the image encoder keeps %.0f MiB of VRAM\n", console::reason(vision->describe()), static_cast<double>(vision->resident_vram_bytes()) / 1048576.0);
        }
    }

    if (StartSizes sizes; !c.model.max_seq_given && read_start_sizes(cfg.model_path, cfg.draft_mode == SpecMode::MTP, sizes)) {
        c.model.max_seq_len = cfg.max_seq_len = auto_context(cfg, sizes, start_facts(cfg));
        console::detail("  context: %d tokens (nobody has said how long a conversation may get)\n", cfg.max_seq_len);
    }

    const outw::DrainGuard out;
    load_progress::begin(c.paths.model);
    const struct ProgressEnds { ~ProgressEnds() { load_progress::end(); } } progress_ends;
    const Clock::time_point t0 = Clock::now();
    BFuzedEngine engine;
    SpecStack decode;
    if (!engine.begin(cfg, err) || !load_progress::go_on("drafter", err) || !decode.create(engine, spec, err)) {
        tok_there(err);
        return cli::failed(err);
    }
    cli::Ready ready;
    const auto finish = [&](std::string& why) {               // the end of the start: nothing has run on the card before it
        const bool ok = engine.finish(why);
        if (!tok_there(why) || !ok) return false;
        load_progress::end();
        load_progress::told();
        ready = ready_line(engine, ms_since(t0) / 1e3, !one);
        cli::ready(ready);
        engine.warn_if_card_is_short();
        return true;
    };
    if (!serve && !finish(err)) return cli::failed(err);

    if (serve) {
        ServerOptions so = server_options(c, qwen4_dialect(), sampling);
        so.vision = vision;
        so.documents = documents;
        so.drafter = drafter_name(engine);
        if (so.behind_server) so.reread = [](const std::vector<std::string>& words, ServerOptions& fresh, std::string& e) { return read_server_options(words, qwen4_dialect(), sampling_of, fresh, e); };
        if (!load_progress::go_on("several requests", err)) {
            tok_there(err);
            return cli::failed(err);
        }
        if (!run_server(engine, tok, decode, so, c.server.parallel, finish, err)) return cli::failed(err);
        // The server has stopped in order: the prompt cache is on the drive. The operating system takes back what the process holds, so taking the state on the card apart, which can take long, is
        // skipped.
        std::fflush(stdout);
        std::fflush(stderr);
        runlog::finish();
        console::end();
        std::_Exit(0);
    }
    if (c.mode == config::RunMode::Chat) {
        chat(engine, tok, decode, c, options, sampling);
        return 0;
    }
    std::string effort;
    Reply r;
    if (!normalize_thinking(options, effort, err) || !reply(engine, tok, decode, ids, sampling, c.gen.max_tokens, c.prompt.raw, effort != "off", false, r, err)) return cli::failed(err);
    show_speed(r, static_cast<int>(ids.size()), 0);
    return 0;
}

}  // namespace bfuzed::qwen
