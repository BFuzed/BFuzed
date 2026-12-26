// What a reply is drawn with when neither the command line nor the request says anything, for each model family (declared in models/<family>/run.hpp). Apart from the programs of the families, because the server
// in front needs it, too, and that one holds nothing of CUDA.
#include "config/generation_defaults.hpp"
#include "models/muse/dialect.hpp"
#include "models/muse/run.hpp"
#include "models/qwen/run.hpp"

namespace bfuzed::qwen {
// (In the server a request's own fields win over both.)
bool sampling_of(const config::EngineConfig& c, SamplingParams& out, std::string& err) {
    config::GenerationDefaults file;
    bool found = false;
    if (!config::read_generation_defaults(c.paths.generation_config, file, found, err)) { err = "--generation-config: " + err; return false; }
    if (!found && c.paths.generation_config_given && c.paths.generation_config != "none") { err = "--generation-config: '" + c.paths.generation_config + "' is not there"; return false; }
    out = config::merge_generation_defaults(c.sampling, c.sampling_given, file);
    const bool reasons = c.chat.enable_thinking != config::Thinking::Off && c.chat.reasoning_effort != config::ReasoningEffort::Off;
    if (!reasons && !c.paths.generation_config_given) {       // for replies without reasoning the makers recommend other values
        const SamplingParams m = SamplingParams::non_thinking();
        if (!c.sampling_given.temp) out.temp = m.temp;
        if (!c.sampling_given.top_p) out.top_p = m.top_p;
        if (!c.sampling_given.top_k) out.top_k = m.top_k;
        if (!c.sampling_given.presence) out.presence_penalty = m.presence_penalty;
    }
    return true;
}

}  // namespace bfuzed::qwen

namespace bfuzed::muse {
bool sampling_of(const config::EngineConfig& c, SamplingParams& out, std::string& err) {
    const SamplingParams creators = chat_dialect().sampling(true);
    config::GenerationDefaults d;
    d.has_temp = d.has_top_p = d.has_top_k = true;
    d.temp = creators.temp;
    d.top_p = creators.top_p;
    d.top_k = creators.top_k;
    if (c.paths.generation_config_given) {
        bool found = false;
        if (!config::read_generation_defaults(c.paths.generation_config, d, found, err)) { err = "--generation-config: " + err; return false; }
        if (!found && c.paths.generation_config != "none") { err = "--generation-config: '" + c.paths.generation_config + "' is not there"; return false; }
    }
    out = config::merge_generation_defaults(c.sampling, c.sampling_given, d);
    return true;
}

}  // namespace bfuzed::muse
