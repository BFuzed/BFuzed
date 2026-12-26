#include "models/muse/program.hpp"
#include "models/muse/run.hpp"

#include <algorithm>
#include <filesystem>
#include <sstream>

#include "app/cli.hpp"
#include "cache/load_progress.hpp"
#include "config/generation_defaults.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/geometry.hpp"
#include "product.hpp"
#include "serve/documents.hpp"
#include "serve/response_assembler.hpp"
#include "serve/serve_port.hpp"
#include "serve/shutdown_signal.hpp"
#include "util/console.hpp"

namespace bfuzed::muse {
namespace {
ChatMsg message(const char* role, const std::string& text) {
    ChatMsg m;
    m.role = role;
    m.has_content = true;
    m.content_parts.push_back(text);
    return m;
}

struct RawSink : TokenSink {                 // every token as it comes
    explicit RawSink(const BpeTokenizer& t) : tok(t) {}
    bool on_tokens(const int32_t* t, int n, const LogprobRow*) override {
        for (int i = 0; i < n; ++i) view.plain(tok.decode_token(t[i]));
        return true;
    }
    const BpeTokenizer& tok;
    cli::ReplyView view;
};

// The text of the messages, the thinking and the answer apart; keeps them for the conversation. A thinking that was turned off is not shown.
struct ReplySink : TokenSink {
    ReplySink(const BpeTokenizer& t, const ChatOptions& chat) {
        const bool hide = chat.enable_thinking == 0 || chat.reasoning_effort == "off";
        AssemblerOptions o;
        o.tok = &t;
        o.dialect = &chat_dialect();
        o.think_prefilled = true;
        reader = std::make_unique<ResponseAssembler>(o, [this, hide](Event&& e) {
            if (e.type != Event::Text && e.type != Event::Break) return;
            const std::string text = e.type == Event::Break ? "\n\n" : e.text;      // the next message of the same kind
            std::string& whole = e.reasoning ? thought : said;
            whole += text;
            if (e.reasoning && !hide) view.thinking(text);
            if (!e.reasoning) view.answer(text);
        });
    }
    bool on_tokens(const int32_t* t, int n, const LogprobRow* lp) override { return reader->on_tokens(t, n, lp); }
    std::unique_ptr<ResponseAssembler> reader;
    std::string thought, said;
    cli::ReplyView view;
};

Finished run(EnginePort& port, const std::vector<int32_t>& prompt, const SamplingParams& sampling, int max_new, TokenSink& sink, uint64_t id, std::string& err) {
    GenJob job;
    job.id = id;
    job.prompt = prompt;
    job.sampling = sampling;
    job.max_new = max_new;
    job.stop_ids = chat_dialect().stop_ids().data();
    job.n_stop = static_cast<int>(chat_dialect().stop_ids().size());
    job.sink = &sink;
    Finished f;
    if (!port.admit(std::move(job), err)) return f;
    std::vector<JobEnd> ended;
    while (ended.empty() && port.step(ended)) {}
    if (ended.empty()) { err = "the request did not end"; return f; }
    f.end = ended[0];
    f.ok = !f.end.failed;
    err = f.end.err;
    return f;
}

// A file that the model needs beside its own: the one that `option` names, whatever its name is, else `beside`. An option whose file is not there is an error; a file that nobody has named may be missing where the
// model does without it (`path` is empty then).
bool companion(const config::EngineConfig& c, const char* option, const std::string& named, const std::string& beside, const char* what, bool needed, std::string& path, std::string& err) {
    const bool given = std::find(c.given.begin(), c.given.end(), option) != c.given.end();
    path = given ? named : beside;
    std::error_code none;
    if (std::filesystem::is_regular_file(path, none)) return true;
    if (given) err = std::string(option) + ": there is no file '" + path + "'.";
    else if (needed) err = std::string("the ") + what + " is missing: '" + path + "'. It belongs beside the model file; " + option + " names another place.";
    path.clear();
    return err.empty();
}

// --max-tokens, or until the model ends the reply or the context is full.
int most_new(const config::EngineConfig& c, int64_t context, size_t prompt) {
    return c.gen.max_tokens >= 0 ? c.gen.max_tokens : static_cast<int>(std::max<int64_t>(1, context - static_cast<int64_t>(prompt)));
}

}  // namespace

bool prepare(const config::EngineConfig& c, Program& p, std::string& err) {
    if (!media_policy_of(c, p.media, err)) return false;
    err.clear();
    if (!c.model.lora.empty()) err = std::string("--lora: adapters are for ") + kModelAlias + " only";
    if (c.draft.kind == config::DraftKind::Mtp) err = "--spec mtp: this model has no MTP head, its drafter is dflash2";
    if (!err.empty()) return false;
    if (c.mode == config::RunMode::Serve && !c.server.prompt_cache_disk_off && !prompt_cache_folder(c.server.prompt_cache_dir, err)) return false;
    cli::not_used(c.given, {"--ple", "--lora-cache-dir", "--draft-vocab-size", "--draft-max", "--batch-size", "--host-priority", "--ram", "--peer-vram", "--dynamic-ram", "--dynamic-vram", "--ple-cache-mb",
                            "--ple-io"}, kModelAlias);
    std::string tokenizer;
    if (!companion(c, "--tokenizer", c.paths.tokenizer, tokenizer_beside(c.paths.model), "tokenizer", true, tokenizer, err)) return false;
    if (c.mode == config::RunMode::Serve || c.mode == config::RunMode::Chat) {
        p.tok_coming = std::async(std::launch::async, [tokenizer, &p] {
            const bool ok = load_tokenizer(tokenizer, p.tok, p.tok_error);
            if (!ok) load_progress::give_up();
            return ok;
        });
    } else if (!load_tokenizer(tokenizer, p.tok, err)) {
        return false;
    }
    if (c.mode != config::RunMode::TokenizeOnly) {
        if (!companion(c, "--model-draft", c.paths.dflash, drafter_beside(c.paths.model), "draft model of --spec dflash2", c.draft.kind == config::DraftKind::DFlash2, p.drafter, err)) return false;
        if (c.draft.kind == config::DraftKind::None) p.drafter.clear();
    }

    p.chat.reasoning_effort = config::effort_name(c.chat.reasoning_effort);
    if (c.chat.enable_thinking != config::Thinking::Unset) p.chat.enable_thinking = c.chat.enable_thinking == config::Thinking::On;

    if (!sampling_of(c, p.sampling, err)) return false;
    if (!c.sampling_given.seed) p.sampling.seed = cli::new_seed();

    if (c.mode != config::RunMode::Generate && c.mode != config::RunMode::TokenizeOnly) return true;
    std::string text = c.prompt.text;
    if (c.prompt.raw) {
        p.prompt = chat_dialect().raw_prompt(p.tok, text);
    } else {
        std::vector<ChatMsg> msgs;
        if (!c.chat.system_prompt.empty()) msgs.push_back(message("system", c.chat.system_prompt));
        msgs.push_back(message("user", text));
        return chat_dialect().build_prompt(p.tok, msgs, nullptr, p.chat, p.prompt, err);
    }
    if (p.prompt.empty()) err = "the prompt is empty";
    return !p.prompt.empty();
}

bool words_there(Program& p, std::string& err) {
    if (!p.tok_coming.valid() || p.tok_coming.get()) return true;
    err = p.tok_error;
    return false;
}

Finished generate(EnginePort& port, int64_t context, const Program& p, const config::EngineConfig& c, std::string& err) {
    RawSink raw(p.tok);
    ReplySink reply(p.tok, p.chat);
    const Finished f = run(port, p.prompt, p.sampling, most_new(c, context, p.prompt.size()), c.prompt.raw ? static_cast<TokenSink&>(raw) : reply, 1, err);
    if (!c.prompt.raw) reply.reader->finish(f.end);
    (c.prompt.raw ? raw.view : reply.view).finish();
    return f;
}

void chat(EnginePort& port, int64_t context, const Program& p, const config::EngineConfig& c) {
    std::vector<ChatMsg> conv;
    const auto fresh = [&] {
        conv.clear();
        if (!c.chat.system_prompt.empty()) conv.push_back(message("system", c.chat.system_prompt));
    };
    fresh();
    uint64_t turn = 0;
    port.idle();                                              // while the person reads and types nothing works
    cli::chat(fresh, [&](const std::string& text) {
        const struct Rests { EnginePort& p; ~Rests() { p.idle(); } } rests{port};
        conv.push_back(message("user", text));
        std::vector<int32_t> ids;
        ReplySink reply(p.tok, p.chat);
        SamplingParams sampling = p.sampling;
        sampling.seed = c.sampling_given.seed ? p.sampling.seed + turn : cli::new_seed();
        ++turn;
        Finished f;
        std::string err;
        if (chat_dialect().build_prompt(p.tok, conv, nullptr, p.chat, ids, err)) f = run(port, ids, sampling, most_new(c, context, ids.size()), reply, turn, err);
        reply.view.finish();
        if (!f.ok) {
            cli::failed(err);
            conv.pop_back();
            return;
        }
        reply.reader->finish(f.end);
        reply.view.finish();
        const PortInfo i = port.info();
        cli::speed(f.end.prompt_tokens, f.end.cached_tokens, i.last_prefill_tps, f.end.completion_tokens, i.last_decode_tps);
        ChatMsg a = message("assistant", reply.said);
        a.has_reasoning = !reply.thought.empty();
        a.reasoning = reply.thought;
        conv.push_back(a);
    });
}

bool serve(EnginePort& port, const Program& p, const config::EngineConfig& c, const Served& engine, std::string& err) {
    console::detail("  sampling: temperature %g, top-p %g, top-k %d\n", static_cast<double>(p.sampling.temp), static_cast<double>(p.sampling.top_p), p.sampling.top_k);
    ServerOptions so = server_options(c, chat_dialect(), p.sampling);
    so.max_seq = engine.context;
    so.drafter = engine.drafter ? "DFlash2" : "";
    so.vision = engine.pictures;
    so.slots = port.slots();
    DocumentConfig d;
    d.pdfium_dir = c.server.pdfium_dir;
    d.policy = p.media;
    so.documents = std::make_shared<DocumentService>(d);
    console::detail("  %s\n", console::reason(so.documents->describe()));
    if (so.behind_server) {
        so.shutdown_request = [] { request_shutdown(); };     // POST /v1/shutdown
        so.reread = [](const std::vector<std::string>& words, ServerOptions& fresh, std::string& e) { return read_server_options(words, chat_dialect(), sampling_of, fresh, e); };
    }
    std::unique_ptr<PromptCache> cache;
    if (engine.set_cache) {
        if (!(cache = PromptCache::open(so, engine.cache, err))) return false;
        console::detail("  prompt cache: %s\n", console::reason(cache->line()));
        engine.set_cache(cache->backing());
        so.forget = [c = cache.get()](bool ram, bool drive, uint64_t& ram_bytes, uint64_t& drive_bytes) { c->forget(ram, drive, ram_bytes, drive_bytes); };
    }
    const bool ok = serve_port(port, p.tok, so, err);
    if (cache) {
        if (ok) cache->stop(engine.keep_all);
        engine.set_cache(nullptr);
    }
    shutdown_finished();
    return ok;
}

}  // namespace bfuzed::muse
