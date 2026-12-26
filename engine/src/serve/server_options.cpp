#include "serve/server_options.hpp"

#include <filesystem>
#include <limits>
#include <random>

#include "product.hpp"

namespace bfuzed {
bool media_policy_of(const config::EngineConfig& c, MediaPolicy& out, std::string& err) {
    out.remote_only = c.server.image_remote_only;
    std::string why;
    for (const std::string& h : c.server.image_url_hosts)
        if (!policy_add_url_host(out, h, why)) { err = "--image-url-host: " + why; return false; }
    for (const std::string& d : c.server.image_dirs)
        if (!policy_add_dir(out, d, why)) { err = "--image-dir: " + why; return false; }
    return true;
}

ServerOptions server_options(const config::EngineConfig& c, const ChatDialect& lang, const SamplingParams& sampling) {
    const config::ServerConfig& s = c.server;
    ServerOptions so;
    so.dialect = &lang;
    so.host = s.host;
    so.port = s.port;
    so.api_key = s.api_key;
    so.cors_origins = s.cors_origins;
    so.queue_max = s.queue_max;
    so.metrics = s.metrics;
    so.prompt_cache_dir = s.prompt_cache_dir;
    so.prompt_cache_disk = s.prompt_cache_disk;
    so.prompt_cache_disk_off = s.prompt_cache_disk_off;
    so.prompt_cache_min_tokens = s.prompt_cache_min_tokens;
    so.prompt_cache_ram = s.prompt_cache_ram;
    so.prompt_cache_ram_off = s.prompt_cache_ram_off;
    so.prompt_cache_ram_min_tokens = s.prompt_cache_ram_min_tokens;
    so.effort = c.chat.enable_thinking == config::Thinking::Off ? "off" : config::effort_name(c.chat.reasoning_effort);
    so.reasoning_budget_tokens = s.reasoning_budget_tokens;
    so.answer_room = s.answer_room;
    so.embd_pooling = s.embd_pooling == "last" ? EmbedPooling::Last : EmbedPooling::Mean;
    so.default_max_tokens = std::max(0, c.gen.max_tokens);   // 0: a reply may run to the end of the context
    so.model_id = s.alias.empty() ? lang.model_name() : s.alias;
    if (s.behind_server) so.max_body = std::numeric_limits<size_t>::max();                                  // the server in front knows the limit
    else if (s.max_payload_mib > 0) so.max_body = static_cast<size_t>(s.max_payload_mib) << 20;
    so.behind_server = s.behind_server;
    so.owner = product_slug();
    so.version = kProductVersion;
    so.model_file = std::filesystem::path(c.paths.model).filename().string();
    so.kv = kv_forms_name(c.model.kv);
    so.default_sampling = sampling;
    if (const config::SamplingGiven& g = c.sampling_given; !c.paths.generation_config_given) so.makers = {!g.temp, !g.top_p, !g.top_k, !g.presence};
    so.client_sampling = s.client_sampling;
    so.system = c.chat.system_prompt;
    so.seed_given = c.sampling_given.seed;
    so.process_seed = c.sampling_given.seed ? c.sampling.seed : ((static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}());
    return so;
}

SamplingParams ServerOptions::sampling(bool reasons) const {
    SamplingParams s = default_sampling;
    const SamplingParams m = dialect->sampling(reasons);
    if (makers.temp) s.temp = m.temp;
    if (makers.top_p) s.top_p = m.top_p;
    if (makers.top_k) s.top_k = m.top_k;
    if (makers.presence) s.presence_penalty = m.presence_penalty;
    return s;
}

bool read_server_options(const std::vector<std::string>& words, const ChatDialect& lang, SamplingOf sampling_of, ServerOptions& out, std::string& err) {
    std::vector<const char*> args = {"bfuzed", "--serve"};
    for (const std::string& w : words) args.push_back(w.c_str());
    config::EngineConfig c;
    SamplingParams sampling;
    if (!config::parse_args(static_cast<int>(args.size()), args.data(), c, err) || !config::validate_shared(c, err) || !sampling_of(c, sampling, err)) return false;
    out = server_options(c, lang, sampling);
    return true;
}

}  // namespace bfuzed
