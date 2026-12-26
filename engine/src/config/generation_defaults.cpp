#include "config/generation_defaults.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "chat_format.hpp"

namespace bfuzed::config {
namespace {
bool number_of(const Json& j, double& v) {
    if (j.type != Json::Num) return false;
    char* end = nullptr;
    v = std::strtod(j.s.c_str(), &end);
    return end != j.s.c_str() && std::isfinite(v);
}

}  // namespace

bool parse_generation_defaults(const std::string& json_text, GenerationDefaults& out, std::string& err) {
    out = GenerationDefaults();
    Json root;
    std::string perr;
    if (!json_parse(json_text, root, perr) || root.type != Json::Obj) { err = perr.empty() ? "not a JSON object" : perr; return false; }
    double v = 0;
    if (const Json* t = root.get("temperature"); t && t->type != Json::Null) {
        if (!number_of(*t, v) || v < 0.0) { err = "temperature must be a number >= 0"; return false; }
        out.has_temp = true;
        out.temp = static_cast<float>(v);
    }
    if (const Json* p = root.get("top_p"); p && p->type != Json::Null) {
        if (!number_of(*p, v) || v <= 0.0 || v > 1.0) { err = "top_p must be a number in (0, 1]"; return false; }
        out.has_top_p = true;
        out.top_p = static_cast<float>(v);
    }
    if (const Json* k = root.get("top_k"); k && k->type != Json::Null) {
        if (!number_of(*k, v) || v != std::floor(v) || v < 0.0 || v > 1.0e9) { err = "top_k must be a whole number >= 0"; return false; }
        out.has_top_k = true;
        out.top_k = static_cast<int>(v);
    }
    if (const Json* d = root.get("do_sample"); d && d->type != Json::Null) {
        if (d->type != Json::Bool) { err = "do_sample must be true or false"; return false; }
        if (!d->b) { out.has_temp = true; out.temp = 0.0f; }   // Hugging Face: do_sample false is greedy decoding
    }
    return true;
}

bool read_generation_defaults(const std::string& path, GenerationDefaults& out, bool& loaded, std::string& err) {
    out = GenerationDefaults();
    loaded = false;
    if (path.empty() || path == "none") return true;
    std::ifstream f(path, std::ios::binary);
    if (!f) return true;   // an absent file is not an error: the caller keeps its built-in defaults and logs it
    std::ostringstream ss;
    ss << f.rdbuf();
    if (!parse_generation_defaults(ss.str(), out, err)) { err = "'" + path + "': " + err; return false; }
    loaded = true;
    return true;
}

SamplingParams merge_generation_defaults(const SamplingParams& flags, const SamplingGiven& given, const GenerationDefaults& file) {
    SamplingParams sp = flags;
    if (!given.temp && file.has_temp) sp.temp = file.temp;
    if (!given.top_p && file.has_top_p) sp.top_p = file.top_p;
    if (!given.top_k && file.has_top_k) sp.top_k = file.top_k;
    return sp;
}

}  // namespace bfuzed::config
