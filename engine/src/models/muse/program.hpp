#pragma once
// The ways to use Muse Glimmer from the command line, over any engine port: one prompt, a conversation on the console, the server. Everything that can be wrong without the model (options, tokenizer,
// sampling settings) is found before it is loaded: prepare() first, then the engine, then words_there(), then one of the three.
#include <functional>
#include <future>
#include <string>
#include <vector>

#include "config/engine_config.hpp"
#include "models/muse/dialect.hpp"
#include "serve/engine_port.hpp"
#include "serve/media_service.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/server_options.hpp"

namespace bfuzed::muse {
struct Program {
    BpeTokenizer tok;                        // for the server and a conversation it is read while the model is loaded: it is there behind words_there()
    std::future<bool> tok_coming;
    std::string tok_error;
    ChatOptions chat;                        // --reasoning-effort, --reasoning
    SamplingParams sampling;                 // the creators' settings, or --generation-config's, then the command line's
    MediaPolicy media;                       // where pictures and documents may come from
    std::string drafter;                     // the drafter's file: where --model-draft says, else the one beside the model file; empty: there is none, or it is not wanted (--spec none)
    std::vector<int32_t> prompt;             // --prompt in the chat template (with --system-prompt), or as it is (--raw)
};
bool prepare(const config::EngineConfig& c, Program& out, std::string& err);
// Waits for the tokenizer. False: it cannot be read, and the start of the engine was given up for it (load_progress::give_up).
bool words_there(Program& p, std::string& err);

struct Finished { JobEnd end; bool ok = false; };
// The reply to p.prompt on the console: the text of its messages (--raw: every token as it comes). `context`: the tokens a conversation may have.
Finished generate(EnginePort& port, int64_t context, const Program& p, const config::EngineConfig& c, std::string& err);
// A conversation on the console until `exit`; `/reset` starts a new one.
void chat(EnginePort& port, int64_t context, const Program& p, const config::EngineConfig& c);
// What the engine behind the port brings to the server.
struct Served {
    int context = 0;                         // the tokens a request may use
    bool drafter = false;                    // it has one
    std::shared_ptr<MediaService> pictures;  // null: pictures are refused
    // The prompt cache, for a port that can hand conversations over and take them back:
    std::function<void(PrefixBacking*)> set_cache;   // the port uses it from then on; null: no more
    std::function<void()> keep_all;                  // the server stops: the conversations that still hold a slot go to the cache
    PromptCacheUse cache;
};
// The server, until it is stopped.
bool serve(EnginePort& port, const Program& p, const config::EngineConfig& c, const Served& engine, std::string& err);

}  // namespace bfuzed::muse
