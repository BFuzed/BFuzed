// Engine configuration. See engine_config.hpp for the design (one place for env, one validation pass).
#include "config/engine_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/os.hpp"

#include "chat_format.hpp"
#include "config/option_table.hpp"
#include "logit_bias.hpp"
#include "model_file.hpp"
#include "model_sizes.hpp"
#include "product.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed::config {
namespace {
constexpr uint32_t kPleRowBytes = 256;   // PLE row size on disk (ple_direct.cpp granule rule)

// ---------------------------------------------------------------------------------------------------------------------
// Strict scalar parsing. Garbage is an error (atoi / stoi would silently accept "12abc" or "x" as 0).
// ---------------------------------------------------------------------------------------------------------------------
bool parse_ll(const std::string& s, long long lo, long long hi, long long& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0' || v < lo || v > hi) return false;
    out = v;
    return true;
}

bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool fast_mode(const std::string& s, FastMode& out) {
    if (s != "auto" && s != "on" && s != "off") return false;
    out = s == "auto" ? FastMode::Auto : s == "on" ? FastMode::On : FastMode::Off;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Default locations of the input files
// ---------------------------------------------------------------------------------------------------------------------
std::string exe_directory() {
    char exe[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return ".";
    const std::string d(exe, n);
    const size_t sl = d.find_last_of("\\/");
    return sl == std::string::npos ? std::string(".") : d.substr(0, sl);
}

std::string default_path(const std::string& rel) {
    namespace fs = std::filesystem;
    const fs::path dir = exe_directory();
    const fs::path first = dir / rel;
    const fs::path second = dir.parent_path() / rel;
    std::error_code ec;
    if (fs::exists(first, ec)) return fs::path(first).make_preferred().string();
    if (!dir.parent_path().empty() && fs::exists(second, ec)) return fs::path(second).make_preferred().string();
    return fs::path(first).make_preferred().string();
}

// ---------------------------------------------------------------------------------------------------------------------
// The Models folder (--models-dir, else next to the executable or in its parent directory) holds one folder for each model, and that holds
// everything the model needs, any number of its levels among it:
//   Models/Qwen4-35B-A3B-BFuzed/          *-BFuzed6.59.bfuzed ..   *-PLE.bfuzed   *-DFlash2.safetensors   tiktoken.model
//   Models/Muse-Glimmer-1.5-30B-BFuzed/   *-BFuzed8.19.bfuzed ..   *-DFlash2.bfuzed   tokenizer.json
// So a model that lies elsewhere needs one path, and models never share a file.
// ---------------------------------------------------------------------------------------------------------------------
namespace {
namespace fs = std::filesystem;

std::string lower_ascii(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool has_suffix(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_bfuzed_file_name(const std::string& name) { const std::string l = lower_ascii(name); return l.size() > 7 && has_suffix(l, ".bfuzed"); }
bool is_ple_file_name(const std::string& name) { const std::string l = lower_ascii(name); return l == "ple.bfuzed" || has_suffix(l, "-ple.bfuzed"); }
bool is_drafter_file_name(const std::string& name) { return has_suffix(lower_ascii(name), "-dflash2.bfuzed"); }                   // of a dense model
bool is_drafter_weights_name(const std::string& name) { return has_suffix(lower_ascii(name), "-dflash2.safetensors"); }           // of the MoE model

// The level in a model file name: "...-BFuzed6.59.bfuzed" and "model_bfuzed6.59.bfuzed" -> "6.59", "...-BFuzed16.bfuzed" and "model_d16.bfuzed" -> "16";
// "" when the name carries none.
std::string level_of_file(const std::string& file) {
    std::string stem = lower_ascii(file);
    if (has_suffix(stem, ".bfuzed")) stem.resize(stem.size() - 7);
    const size_t p = stem.rfind("bfuzed");
    if (p != std::string::npos) {
        const std::string rest = stem.substr(p + 6);
        if (!rest.empty() && std::isdigit(static_cast<unsigned char>(rest[0])) && rest.find_first_not_of("0123456789.") == std::string::npos) return rest;
    }
    if (stem == "d16" || has_suffix(stem, "_d16")) return "16";
    return "";
}

// Every model file under `root`: the .bfuzed files of the folder itself and of each folder in it, but for PLE tables and drafters, sorted by name.
std::vector<ModelFile> list_models(const fs::path& root) {
    std::vector<ModelFile> out;
    auto scan = [&out](const fs::path& dir) {
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            std::error_code ec2;
            if (is_bfuzed_file_name(name) && !is_ple_file_name(name) && !is_drafter_file_name(name) && it->is_regular_file(ec2))
                out.push_back({fs::path(it->path()).make_preferred().string(), name});
        }
    };
    scan(root);
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code ec2;
        if (it->is_directory(ec2)) scan(it->path());
    }
    std::sort(out.begin(), out.end(), [](const ModelFile& a, const ModelFile& b) {
        const std::string la = lower_ascii(a.name), lb = lower_ascii(b.name);
        return la != lb ? la < lb : a.path < b.path;
    });
    return out;
}

// `--model <name>` against a model file: its whole name (with or without ".bfuzed"), or its level ("6.59", "BFuzed6.59", "16", "BFuzed16", "d16").
bool model_name_matches(const std::string& name_in, const ModelFile& f) {
    std::string want = lower_ascii(name_in);
    if (has_suffix(want, ".bfuzed")) want.resize(want.size() - 7);
    std::string stem = lower_ascii(f.name);
    stem.resize(stem.size() - 7);
    if (want == stem) return true;
    const std::string level = level_of_file(f.name);
    if (level.empty()) return false;
    if (want.rfind("bfuzed", 0) == 0) want.erase(0, 6);
    else if (want.size() > 1 && want[0] == 'd' && want.find_first_not_of("0123456789", 1) == std::string::npos) want.erase(0, 1);
    return want == level;
}

// Chooses the model: --model as a path, --model as a name, or the only model under `root`. Anything else is recorded in `p` for
// check_input_files to report.
void choose_model(Paths& p, bool given, const std::string& root) {
    const std::vector<ModelFile> all = list_models(root);
    auto names = [](const std::vector<const ModelFile*>& v) { std::vector<std::string> r; for (const ModelFile* f : v) r.push_back(f->name); return r; };
    std::vector<const ModelFile*> everything;
    for (const ModelFile& f : all) everything.push_back(&f);
    if (given) {
        std::error_code ec;
        if (fs::exists(p.model, ec) || p.model.find_first_of("\\/:") != std::string::npos) return;   // a path (a missing one is reported as such)
        std::vector<const ModelFile*> hit;
        for (const ModelFile& f : all)
            if (model_name_matches(p.model, f)) hit.push_back(&f);
        if (hit.size() == 1) { p.model = hit[0]->path; return; }
        p.model_name_given = p.model;
        p.model_search_dir = root;
        p.model_ambiguous = hit.size() > 1;
        p.model_choices = names(hit.empty() ? everything : hit);
        if (hit.size() > 1) p.model = hit[0]->path;
        return;
    }
    p.model_search_dir = root;
    if (all.size() == 1) { p.model = all[0].path; p.model_search_dir.clear(); return; }
    if (all.size() > 1) {
        p.model_ambiguous = true;
        p.model_choices = names(everything);
        p.model = all[0].path;
        return;
    }
    p.model = (fs::path(root) / "model_d16.bfuzed").make_preferred().string();   // nothing there: the error names the folder
}

// The only file beside the model whose name `is` accepts; with none or several `name`, a file there, which the error message then asks for.
std::string beside(const std::string& model, bool (*is)(const std::string&), const char* name) {
    const fs::path dir = fs::path(model).parent_path();
    std::vector<fs::path> found;
    std::error_code ec;
    for (fs::directory_iterator it(dir.empty() ? fs::path(".") : dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code ec2;
        if (is(it->path().filename().string()) && it->is_regular_file(ec2)) found.push_back(it->path());
    }
    return (found.size() == 1 ? found[0] : dir / name).make_preferred().string();
}

}  // namespace

std::string model_choice_message(const Paths& p) {
    auto listing = [&p]() { std::string t; for (const std::string& n : p.model_choices) t += "  " + n + "\n"; return t; };
    if (p.model_ambiguous && p.model_name_given.empty())
        return "several models are in '" + p.model_search_dir + "':\n" + listing() +
               "Choose one with --model <name> (the file name or its level, for example --model 6.59) or --model <path>.";
    if (p.model_ambiguous)
        return "--model '" + p.model_name_given + "' matches several models:\n" + listing() + "Name one by its whole file name, or give its path.";
    if (!p.model_name_given.empty() && p.model_choices.empty())
        return "--model '" + p.model_name_given + "': no model file in '" + p.model_search_dir + "' (a path to a model file also works)";
    if (!p.model_name_given.empty())
        return "--model '" + p.model_name_given + "': no model of that name or level in '" + p.model_search_dir + "'; the models there are:\n" + listing() + "Choose one with --model <name>.";
    return "";
}

uint32_t file_arch(const std::string& path) {
    BFuzedHeader h = {};
    return read_model_header(path, h) && h.version == kFormatVersionArch ? h.arch : kArchQwen4Moe35b;
}

bool check_input_files(const EngineConfig& c, std::string& err) {
    auto there = [](const std::string& path) { std::error_code ec; return fs::is_regular_file(path, ec); };
    auto need = [&](const std::string& path, const char* what, const char* option) -> bool {
        if (there(path)) return true;
        err = std::string(what) + " not found: '" + path + "'\ntry: " + option + " <file>";
        return false;
    };
    if (file_arch(c.paths.model) != kArchQwen4Moe35b) return true;   // the file is there; what lies beside it is checked by the start of its own engine
    if (c.mode == RunMode::TokenizeOnly) return need(c.paths.tokenizer, "tokenizer", "--tokenizer");
    if (const std::string choice = model_choice_message(c.paths); !choice.empty()) { err = choice; return false; }
    if (!there(c.paths.model)) {
        if (!c.paths.model_search_dir.empty() && c.paths.model_name_given.empty())   // no --model and no model file in the folder
            err = "there is no model in '" + c.paths.model_search_dir + "'\ntry: bfuzed download qwen4-35b:6.59";
        else
            err = "there is no file '" + c.paths.model + "'\ntry: --model <name|path>";
        return false;
    }
    if (BFuzedHeader h = {}; !read_model_header(c.paths.model, h)) { err = "'" + c.paths.model + "' is not a BFuzed model file, or its download is not complete."; return false; }
    if (!need(c.paths.tokenizer, "tokenizer", "--tokenizer")) return false;
    if (!need(c.paths.ple, "PLE table", "--ple")) return false;
    if (c.draft.kind == DraftKind::DFlash2) {
        if (!need(c.paths.dflash, "DFlash2 drafter", "--model-draft")) return false;
        if (c.draft.draft_vocab_size > 0 && !there(c.paths.draft_vocab)) {
            err = "a file of this program is missing: '" + c.paths.draft_vocab + "'\ntry: unpack the archive again over this folder; models and settings stay";
            return false;
        }
    }
    return true;
}

bool drafter_files_present(const EngineConfig& c) {
    std::error_code ec;
    if (!fs::is_regular_file(c.paths.dflash, ec)) return false;
    if (c.draft.draft_vocab_size > 0 && !fs::is_regular_file(c.paths.draft_vocab, ec)) return false;
    return true;
}

SidecarChoice locate_sidecar(const std::string& model_path, const std::string& explicit_path, bool no_checksums) {
    SidecarChoice r;
    if (no_checksums) { r.off_by_flag = true; return r; }
    if (!explicit_path.empty()) { r.path = explicit_path; r.found = true; return r; }
    if (f16sum_inside(model_path)) { r.path = model_path; r.found = true; return r; }
    std::error_code ec;
    if (const fs::path p = f16sum_default_path(model_path); fs::is_regular_file(p, ec)) r.path = fs::path(p).make_preferred().string(), r.found = true;
    return r;
}

std::string checksums_line(const std::string& model_path, const SidecarChoice& choice) {
    if (choice.found) return "";
    const std::string file = fs::path(model_path).filename().string();
    return choice.off_by_flag ? "--no-checksums: the weights are not checked."
                              : "'" + file + "' carries no checksums: its weights are not checked.";
}

// ---------------------------------------------------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------------------------------------------------
std::string usage_text(const std::string& word) { return help_text(word); }

// ---------------------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------------------
// "off|token|open" in a sentence: "off, token or open".
std::string listed(std::string s) {
    if (const size_t last = s.rfind('|'); last != std::string::npos) s.replace(last, 1, " or ");
    for (size_t at = 0; (at = s.find('|', at)) != std::string::npos;) s.replace(at, 1, ", ");
    return s;
}

// Whether `s` is an option of --help: then it is not the value that the option before it lacks.
bool names_option(const std::string& s) {
    const Option* const o = option_named(s);
    return o && o->section;
}

// The flags of the list-scoped samplers that are plain float fields of SamplingParams (one branch of parse_args' chain, which the compiler
// cannot nest any deeper).
float SamplingParams::* sampler_float_field(const std::string& flag) {
    static const std::pair<const char*, float SamplingParams::*> kFields[] = {
        {"--top-a", &SamplingParams::top_a}, {"--tfs", &SamplingParams::tfs}, {"--typical", &SamplingParams::typical},
        {"--xtc-probability", &SamplingParams::xtc_probability}, {"--xtc-threshold", &SamplingParams::xtc_threshold},
        {"--dynatemp-min", &SamplingParams::dynatemp_min}, {"--dynatemp-max", &SamplingParams::dynatemp_max},
        {"--dynatemp-exponent", &SamplingParams::dynatemp_exponent}, {"--smoothing-factor", &SamplingParams::smoothing_factor},
        {"--smoothing-curve", &SamplingParams::smoothing_curve}};
    for (const auto& f : kFields)
        if (flag == f.first) return f.second;
    return nullptr;
}

// Their own word auto means something in the parser; that of all others, that nobody has said anything.
constexpr const char* kOwnAuto[] = {"gpu", "parallel", "prompt-cache-ram", "prompt-cache-disk", "spec", "answer-room"};

bool parse_args(int given, const char* const* given_argv, EngineConfig& c, std::string& err) {
    const std::vector<std::string> words = given > 1 ? usual_words(std::vector<std::string>(given_argv + 1, given_argv + given)) : std::vector<std::string>();
    std::vector<const char*> args = {given > 0 ? given_argv[0] : ""};
    for (const std::string& w : words) args.push_back(w.c_str());
    const int argc = static_cast<int>(args.size());
    const char* const* const argv = args.data();
    // Presets first, so explicit sampling flags override them regardless of order (as main.cpp did).
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--sampling") != 0) continue;
        if (!c.sampling.apply_preset(argv[i + 1])) {
            err = std::string("--sampling expects thinking, nonthinking or greedy, got '") + argv[i + 1] + "'";
            return false;
        }
        c.sampling_given.temp = c.sampling_given.top_p = c.sampling_given.top_k = c.sampling_given.presence = true;
    }

    std::string mode_flag;   // the first mode flag given; a second one is a conflict
    auto set_mode = [&](RunMode m, const char* flag) -> bool {
        if (!mode_flag.empty()) {
            err = mode_flag + " and " + flag + " exclude one another";
            return false;
        }
        mode_flag = flag;
        c.mode = m;
        return true;
    };

    bool given_model = false, given_ple = false, given_tokenizer = false, given_dflash = false, given_draft_vocab = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        c.given.push_back(a);
        std::string v;
        auto value = [&]() -> bool {
            if (i + 1 >= argc || names_option(argv[i + 1])) {
                const Option* const o = option_named(a);
                err = a + " needs a value" + (o && o->arg ? "\ntry: " + a + " " + o->arg : "");
                return false;
            }
            v = argv[++i];
            return true;
        };
        auto int_value = [&](long long lo, long long hi, long long& out) -> bool {
            if (!value()) return false;
            Json plain;                                       // 128K and 131,072 are the number they stand for, as in the interface
            const Option* const o = option_named(a);
            if (!parse_ll(o && value_from(*o, {v}, plain) && plain.type == Json::Num ? plain.s : v, lo, hi, out)) {
                err = a + " expects a whole number from " + std::to_string(lo) + " to " + std::to_string(hi) + ", got '" + v + "'";
                return false;
            }
            return true;
        };
        auto double_value = [&](double& out) -> bool {
            if (!value()) return false;
            if (!parse_double(v, out)) { err = a + " expects a number, got '" + v + "'"; return false; }
            return true;
        };
        auto on_off = [&](bool& out) -> bool {
            if (!value()) return false;
            if (v == "on") out = true;
            else if (v == "off") out = false;
            else { err = a + " expects on or off, got '" + v + "'"; return false; }
            return true;
        };
        const long long kIntMin = -2147483647LL, kIntMax = 2147483647LL;
        long long n = 0;
        double d = 0.0;
        const Option* const known = option_named(a);
        const std::string next = i + 1 < argc ? argv[i + 1] : "";
        // auto for what has none of its own: as if nobody had said anything
        if (known && known->arg && known->arg[0] != '[' && known->setting() && next == "auto" && !known->by_server && std::string_view(known->arg).find("auto") == std::string_view::npos &&
            std::none_of(std::begin(kOwnAuto), std::end(kOwnAuto), [&](const char* k) { return std::string_view(known->key) == k; })) {
            ++i;
            if (a == "--ctx-size") c.model.max_seq_len = ModelConfig().max_seq_len, c.model.max_seq_given = false;
            continue;
        }
        if (known && known->kind == Kind::Switch && known->yes && !*known->yes && !known->arg && (next == "on" || next == "off")) {           // an option that is said alone, with its word behind it
            ++i;
            if (next == "off") {
                if (a == "--verbose") c.log.verbose = false;
                else if (a == "--metrics") c.server.metrics = false;
                else if (a == "--image-remote-only") c.server.image_remote_only = false;
                continue;
            }
        }
        const bool a_word = a == "--port" && i + 1 < argc && !std::isdigit(static_cast<unsigned char>(argv[i + 1][0]));        // (which ones it takes is said below)
        if (const Option* const o = option_named(a); o && !a_word && i + 1 < argc && !names_option(argv[i + 1]))              // what a number may be stands in the table
            if (std::string bounds; !number_fits(*o, argv[i + 1], bounds)) { err = a + " expects " + (a == "--port" ? "1 to 65535, default or auto" : bounds) + ", got '" + argv[i + 1] + "'"; return false; }

        if (a == "--log-file") {                              // (before the chain below: MSVC limits how deep an else-if chain nests)
            c.log.record = true;                              // a path may follow
            if (i + 1 < argc && argv[i + 1][0] != '-' && argv[i + 1][0] != '\0') c.log.file = argv[++i];
            continue;
        }
        if (a == "--logs-dir") { if (!value()) return false; c.log.folder = v; continue; }
        if (a == "--ui") { if (!on_off(c.server.web)) return false; continue; }
        if (a == "--home") { if (!value()) return false; c.server.home = v; continue; }
        if (a == "--open") { if (c.mode != RunMode::Serve && !set_mode(RunMode::Serve, "--open")) return false; c.server.open = true; continue; }
        if (a == "--owner") { if (!int_value(1, 0xFFFFFFFFll, n)) return false; c.server.owner = n; continue; }
        if (a == "--fast-prefill") {
            if (!value()) return false;
            if (!fast_mode(v, c.prefill.fast)) { err = "--fast-prefill expects auto, on or off, got '" + v + "'"; return false; }
            continue;
        }
        if (a == "--fast-decode") {
            if (!value()) return false;
            if (!fast_mode(v, c.model.fast_decode)) { err = "--fast-decode expects auto, on or off, got '" + v + "'"; return false; }
            continue;
        }
        if (a == "--image-remote-only") { c.server.image_remote_only = true; continue; }
        if (a == "--log-level") {
            if (!value()) return false;
            if (v != "error" && v != "warning" && v != "info" && v != "debug") { err = a + " expects error, warning, info or debug, got '" + v + "'"; return false; }
            c.log.level = v;
            if (v == "debug") c.log.verbose = true;
            continue;
        }
        if (const Option* const o = option_named(a); o && of_the_server(*o)) {
            Json kept;
            std::string why;
            if (!value()) return false;
            if (!value_from(*o, {v}, kept) || (kept.type != Json::Null && !take_value(*o, Both, Json(kept), kept, why))) {
                err = a + " expects " + (o->kind == Kind::Switch || o->kind == Kind::Choice ? listed(o->arg) : why.empty() ? std::string(o->arg) : why.substr(0, why.size() - (why.back() == '.'))) + ", got '" + v + "'";
                return false;
            }
            continue;
        }
        if (a == "--help") { c.show_help = true, c.help_word = next; return true; }
        if (a == "--help-json") { c.show_help = c.show_help_json = true; return true; }
        if (a == "--version") { c.show_version = true; return true; }
        if (a == "--model") { if (!value()) return false; c.paths.model = v; given_model = true; }
        else if (a == "--models-dir") { if (!value()) return false; c.paths.models_dir = v; }
        else if (a == "--ple") { if (!value()) return false; c.paths.ple = v; given_ple = true; }
        else if (a == "--tokenizer") { if (!value()) return false; c.paths.tokenizer = v; given_tokenizer = true; }
        else if (a == "--prompt") { if (!value()) return false; c.prompt.text = v; c.prompt.given = true; }
        else if (a == "--prompt-file") {
            if (!value()) return false;
            std::ifstream pf(v, std::ios::binary);
            if (!pf) { err = "--prompt-file: cannot open '" + v + "'"; return false; }
            std::stringstream ss; ss << pf.rdbuf();
            c.prompt.text = ss.str();
            c.prompt.given = true;
        }
        else if (a == "--tokenize-only") { if (!set_mode(RunMode::TokenizeOnly, "--tokenize-only")) return false; }
        else if (a == "--system-prompt") { if (!value()) return false; c.chat.system_prompt = v; }
        else if (a == "--system-prompt-file") {
            if (!value()) return false;
            std::ifstream f(v, std::ios::binary);
            std::stringstream text;
            if (!f || !(text << f.rdbuf())) { err = "--system-prompt-file: cannot read '" + v + "'"; return false; }
            c.chat.system_prompt = text.str();
        }
        else if (a == "--reasoning-effort") {
            if (!value()) return false;
            if (v == "xhigh") c.chat.reasoning_effort = ReasoningEffort::Xhigh;
            else if (v == "high") c.chat.reasoning_effort = ReasoningEffort::High;
            else if (v == "low") c.chat.reasoning_effort = ReasoningEffort::Low;
            else if (v == "off") c.chat.reasoning_effort = ReasoningEffort::Off;
            else if (v == "medium") c.chat.reasoning_effort = ReasoningEffort::Medium;
            else { err = "--reasoning-effort expects off, low, high or xhigh, got '" + v + "'"; return false; }
        }
        else if (a == "--reasoning") {
            if (!value()) return false;
            if (v == "off") c.chat.enable_thinking = Thinking::Off;
            else if (v == "on") c.chat.enable_thinking = Thinking::On;
            else if (v == "auto") c.chat.enable_thinking = Thinking::Unset;
            else { err = "--reasoning expects on, off or auto, got '" + v + "'"; return false; }
        }
        else if (a == "--raw") c.prompt.raw = true;
        else if (a == "--verbose") c.log.verbose = true;
        else if (a == "--max-tokens") { if (!int_value(0, kIntMax, n)) return false; c.gen.max_tokens = static_cast<int>(n); }
        else if (a == "--vram") { if (!value()) return false; std::string perr; if (!parse_mem_spec(v, c.experts.vram, perr)) { err = "--vram: " + perr; return false; } }
        else if (a == "--peer-vram") { if (!value()) return false; std::string perr; if (!parse_mem_spec(v, c.experts.peer_vram, perr)) { err = "--peer-vram: " + perr; return false; } }
        else if (a == "--ram") { if (!value()) return false; std::string perr; if (!parse_mem_spec(v, c.experts.ram, perr)) { err = "--ram: " + perr; return false; } }
        else if (a == "--ram-reserve") { if (!value()) return false; std::string perr; if (!parse_mem_spec(v, c.experts.ram_reserve, perr)) { err = "--ram-reserve: " + perr; return false; } }
        else if (a == "--dynamic-ram" || a == "--dynamic-vram") {                     // on, unless the next word says otherwise
            const std::string next = i + 1 < argc ? argv[i + 1] : "";
            const bool said = next == "on" || next == "off", on = !said || next == "on";
            if (said) ++i;
            if (a == "--dynamic-ram") c.experts.dynamic_ram = on, c.experts.dynamic_ram_given = true;
            else c.experts.dynamic_vram = on;
        }
        else if (a == "--gpu") { if (!value()) return false; c.experts.gpu = v; }
        else if (a == "--ctx-size") { if (!int_value(1, 1 << 20, n)) return false; c.model.max_seq_len = static_cast<int>(n); c.model.max_seq_given = true; }
        else if (a == "--lora") { if (!value()) return false; c.model.lora.push_back(v); }
        else if (a == "--lora-cache-dir") { if (!value()) return false; c.model.lora_cache_dir = v; }
        else if (a == "--batch-size") { if (!int_value(1024, 1 << 20, n)) return false; c.prefill.chunk = static_cast<int>(n); }
        else if (a == "--host-priority") {
            if (!value()) return false;
            if (v == "off") c.host.priority = HostPriority::Off;
            else if (v == "normal") c.host.priority = HostPriority::Normal;
            else if (v == "high") c.host.priority = HostPriority::High;
            else { err = "--host-priority expects off, normal or high, got '" + v + "'"; return false; }
        }
        else if (a == "--scrub") { if (!on_off(c.scrub.enabled)) return false; }
        else if (a == "--ple-cache-mb") {
            if (!double_value(d)) return false;
            if (d < 0.0 || d > 16777216.0) { err = "--ple-cache-mb expects MB from 0 to 16777216, got '" + v + "'"; return false; }
            c.ple.cache_rows = static_cast<size_t>(d * 4096.0);   // 1 MiB = 4096 rows of 256 B
        }
        else if (a == "--ple-io") {
            if (!value()) return false;
            if (v == "mmap") c.ple.io = PleIoMode::Mmap;
            else if (v == "direct") c.ple.io = PleIoMode::Direct;
            else if (v == "auto") c.ple.io = PleIoMode::Auto;
            else { err = "--ple-io expects auto, direct or mmap, got '" + v + "'"; return false; }
        }
        else if (a == "--kv") {
            if (!value()) return false;
            if (!parse_kv_forms(v, c.model.kv)) { err = "--kv expects fp16, bfuzed16, bfuzed16/8, int8, bfuzed8/4, nvfp4, int4 or <keys>/<values>, got '" + v + "'"; return false; }
        }
        else if (a == "--sampling") { if (!value()) return false; }   // applied in the preset pass above
        else if (a == "--temp") { if (!double_value(d)) return false; c.sampling.temp = static_cast<float>(d); c.sampling_given.temp = true; }
        else if (a == "--top-p") { if (!double_value(d)) return false; c.sampling.top_p = static_cast<float>(d); c.sampling_given.top_p = true; }
        else if (a == "--top-k") { if (!int_value(kIntMin, kIntMax, n)) return false; c.sampling.top_k = static_cast<int>(n); c.sampling_given.top_k = true; }
        else if (a == "--min-p") { if (!double_value(d)) return false; c.sampling.min_p = static_cast<float>(d); }
        else if (a == "--presence-penalty") { if (!double_value(d)) return false; c.sampling.presence_penalty = static_cast<float>(d); c.sampling_given.presence = true; }
        else if (a == "--frequency-penalty") { if (!double_value(d)) return false; c.sampling.frequency_penalty = static_cast<float>(d); }
        else if (a == "--logit-bias") {
            if (!value()) return false;
            LogitBiasList bias;
            if (!parse_logit_bias_text(v, kVocabSize, bias, err)) { err = "--logit-bias: " + err; return false; }
            c.sampling.logit_bias = std::make_shared<const LogitBiasList>(std::move(bias));
        }
        else if (a == "--repeat-penalty") { if (!double_value(d)) return false; c.sampling.repetition_penalty = static_cast<float>(d); }
        else if (float SamplingParams::* field = sampler_float_field(a)) { if (!double_value(d)) return false; c.sampling.*field = static_cast<float>(d); }
        else if (a == "--repeat-last-n") { if (!int_value(0, kPenaltyWindowMax, n)) return false; c.sampling.penalty_last_n = static_cast<int>(n); }
        else if (a == "--seed") {
            if (!value()) return false;
            uint64_t s = 0;
            if (!parse_u64(v, s)) { err = "--seed expects a whole number, got '" + v + "'"; return false; }
            c.sampling.seed = s;
            c.sampling_given.seed = true;
        }
        else if (a == "--spec") {
            if (!value()) return false;
            if (v == "auto") c.draft.kind = DraftKind::Auto;
            else if (v == "none") c.draft.kind = DraftKind::None;
            else if (v == "mtp") c.draft.kind = DraftKind::Mtp;
            else if (v == "dflash2") c.draft.kind = DraftKind::DFlash2;
            else { err = "--spec expects auto, dflash2, mtp or none, got '" + v + "'"; return false; }
        }
        else if (a == "--generation-config") { if (!value()) return false; c.paths.generation_config = v; c.paths.generation_config_given = true; }
        else if (a == "--draft-vocab-size") { if (!int_value(0, kIntMax, n)) return false; c.draft.draft_vocab_size = static_cast<int>(n); }
        else if (a == "--model-draft") {
            if (!value()) return false;
            std::error_code ec;
            c.paths.dflash = fs::is_directory(v, ec) ? (fs::path(v) / "model.safetensors").make_preferred().string() : v;
            given_dflash = true;
        }
        else if (a == "--suffix-draft") { if (!int_value(0, 64, n)) return false; c.draft.suffix_draft = static_cast<int>(n); }
        else if (a == "--draft-max") { if (!int_value(1, 7, n)) return false; c.draft.k_max = static_cast<int>(n); }
        else if (a == "--chat") { if (!set_mode(RunMode::Chat, "--chat")) return false; }
        else if (a == "--serve") { if (!c.server.open && !set_mode(RunMode::Serve, "--serve")) return false; }
        else if (a == "--config") { if (!value()) return false; c.config_path = v; }
        else if (a == "--alias") { if (!value()) return false; if (v.empty()) { err = "--alias: empty name"; return false; } c.server.alias = v; }
        else if (a == "--max-payload-mib") { if (!int_value(1, 65536, n)) return false; c.server.max_payload_mib = static_cast<int>(n); }
        else if (a == "--behind-server") { c.server.behind_server = true; c.server.port = 0; }                                                // any free one: the engine tells the server
        else if (a == "--host") { if (!value()) return false; c.server.host = v; }
        else if (a == "--parallel") {
            if (!value()) return false;
            if (v == "auto") c.server.parallel = 0;
            else { char* end = nullptr; const long x = std::strtol(v.c_str(), &end, 10); if (v.empty() || *end != '\0' || x < 1 || x > kMostParallel) { err = "--parallel expects 1 to 8 (Muse Glimmer 1 to 64) or auto, got '" + v + "'"; return false; } c.server.parallel = static_cast<int>(x); }
        }
        else if (a == "--port") {
            std::string word = i + 1 < argc ? argv[i + 1] : "";
            for (char& x : word) x = static_cast<char>(std::tolower(static_cast<unsigned char>(x)));
            if (word == "auto") ++i, c.server.port_auto = true;
            else if (word == "default") ++i, c.server.port = ServerConfig().port, c.server.port_given = true;
            else if (!word.empty() && word[0] != '-' && !std::isdigit(static_cast<unsigned char>(word[0]))) { err = "--port expects 1 to 65535, default or auto, got '" + std::string(argv[i + 1]) + "'"; return false; }
            else if (!int_value(1, 65535, n)) return false;
            else c.server.port = static_cast<int>(n), c.server.port_given = true;
        }
        else if (a == "--api-key") { if (!value()) return false; c.server.api_key = v; }
        else if (a == "--api-key-file") {
            if (!value()) return false;
            std::ifstream f(v);
            std::string line;
            if (!f || !std::getline(f, line)) { err = "--api-key-file: cannot read '" + v + "'"; return false; }
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            if (line.empty()) { err = "--api-key-file: the first line of '" + v + "' is empty"; return false; }
            c.server.api_key = line;
        }
        else if (a == "--cors-origins") { if (!value()) return false; c.server.cors_origins.push_back(v); }
        else if (a == "--queue-max") { if (!int_value(1, 4096, n)) return false; c.server.queue_max = static_cast<int>(n); }
        else if (a == "--metrics") { c.server.metrics = true; }
        else if (a == "--client-sampling") {
            if (!value()) return false;
            if (v != "use" && v != "ignore") { err = "--client-sampling expects use or ignore, got '" + v + "'"; return false; }
            c.server.client_sampling = v == "use";
        }
        else if (a == "--reasoning-budget") { if (!int_value(0, kIntMax, n)) return false; c.server.reasoning_budget_tokens = static_cast<int>(n); }                            // (-1, no limit, is 0 in the table)
        else if (a == "--answer-room") { if (!value()) return false; if (!parse_answer_room(v, c.server.answer_room, err)) return false; }
        else if (a == "--vision") { if (!value()) return false; c.server.vision = v; }
        else if (a == "--video-max-tokens") { if (!int_value(256, 65536, n)) return false; c.server.video_max_tokens = static_cast<int>(n); }
        else if (a == "--image-url-host") { if (!value()) return false; c.server.image_url_hosts.push_back(v); }
        else if (a == "--image-dir") { if (!value()) return false; c.server.image_dirs.push_back(v); }
        else if (a == "--ffmpeg-dir") { if (!value()) return false; c.server.ffmpeg_dir = v; }
        else if (a == "--pdfium-dir") { if (!value()) return false; c.server.pdfium_dir = v; }
        else if (a == "--prompt-cache-dir") { if (!value()) return false; c.server.prompt_cache_dir = v; }
        else if (a == "--prompt-cache-disk") {
            if (!value()) return false;
            std::string low = v;
            for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            c.server.prompt_cache_disk = MemSpec{};
            c.server.prompt_cache_disk_off = false;
            if (low == "0" || low == "off") c.server.prompt_cache_disk_off = true;
            else if (low != "auto") { std::string perr; if (!parse_mem_spec(v, c.server.prompt_cache_disk, perr)) { err = "--prompt-cache-disk: " + perr + " (or auto, or 0 for off)"; return false; } }
        }
        else if (a == "--prompt-cache-ram") {
            if (!value()) return false;
            std::string low = v;
            for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            c.server.prompt_cache_ram = MemSpec{};
            c.server.prompt_cache_ram_off = false;
            if (low == "0" || low == "off") c.server.prompt_cache_ram_off = true;
            else if (low != "auto") { std::string perr; if (!parse_mem_spec(v, c.server.prompt_cache_ram, perr)) { err = "--prompt-cache-ram: " + perr + " (or auto, or 0 for off)"; return false; } }
        }
        else if (a == "--prompt-cache-ram-min-tokens") { if (!int_value(512, 1 << 24, n)) return false; c.server.prompt_cache_ram_min_tokens = static_cast<int>(n); }
        else if (a == "--pooling") {
            if (!value()) return false;
            if (v != "last" && v != "mean") { err = "--pooling expects last or mean, got '" + v + "'"; return false; }
            c.server.embd_pooling = v;
        }
        else if (a == "--prompt-cache-min-tokens") { if (!int_value(512, 1 << 24, n)) return false; c.server.prompt_cache_min_tokens = static_cast<int>(n); }
        else if (a == "--no-checksums") { c.paths.no_checksums = true; }
        else {
            const std::string name = a.substr(0, a.find('=')), meant = nearest_option(a);
            const bool option = !name.empty() && name[0] == '-' && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") == std::string::npos;
            err = (option ? "unknown option " + name : "unknown " + std::string(a.compare(0, 1, "-") == 0 ? "option" : "word") + " '" + a + "'") + "\ntry: " + (meant.empty() ? "bfuzed --help all" : meant);
            return false;
        }
    }

    if (mode_flag.empty() && !c.prompt.given) c.mode = RunMode::Chat;   // nothing was asked: a chat

    // Input files the command line did not name
    if (c.paths.models_dir.empty()) c.paths.models_dir = default_path("Models");
    choose_model(c.paths, given_model, c.paths.models_dir);
    if (!given_ple) c.paths.ple = beside(c.paths.model, is_ple_file_name, "Qwen4-35B-A3B-BFuzed-PLE.bfuzed");
    if (!given_tokenizer) c.paths.tokenizer = (fs::path(c.paths.model).parent_path() / "tiktoken.model").make_preferred().string();
    if (!given_dflash) c.paths.dflash = beside(c.paths.model, is_drafter_weights_name, "Qwen4-35B-A3B-DFlash2.safetensors");
    if (!given_draft_vocab) c.paths.draft_vocab = default_path("data/draft_vocab_32k.i32");
    if (!c.paths.generation_config_given) c.paths.generation_config = default_path("data/generation_config.json");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Validation and derivation
// ---------------------------------------------------------------------------------------------------------------------
namespace {
bool validate_server(const EngineConfig& c, std::string& err) {
    auto fail = [&](const std::string& m) { err = m; return false; };
    if (c.paths.tokenizer.empty()) return fail("--tokenizer: empty path");
    if (c.mode != RunMode::TokenizeOnly && c.paths.model.empty()) return fail("--model: empty path");   // (no model found: check_input_files names the folder)
    if (c.mode == RunMode::Serve && c.server.host.empty()) return fail("--host: empty address");
    if (c.server.port < (c.server.behind_server ? 0 : 1) || c.server.port > 65535) return fail("--port expects 1 to 65535, default or auto");
    if (!c.config_path.empty() && c.mode != RunMode::Serve) return fail("--config is for the server\ntry: bfuzed serve --config <file>");
    if (c.server.parallel < 0 || c.server.parallel > kMostParallel) return fail("--parallel expects 1 to 8 (Muse Glimmer 1 to 64) or auto");
    {
        const std::string& m = c.server.vision;
        const bool gpu_index = !m.empty() && m.find_first_not_of("0123456789") == std::string::npos;
        if (m != "off" && m != "dynamic" && m != "cpu" && !gpu_index) return fail("--vision expects off, dynamic, cpu or a GPU number, got '" + m + "'");
        if (m != "off" && c.mode != RunMode::Serve) return fail("--vision is for the server\ntry: bfuzed serve --vision " + m);
    }
    return true;
}

bool validate_generation(const EngineConfig& c, std::string& err) {
    auto fail = [&](const std::string& m) { err = m; return false; };
    // prompt and generation

    // sampling (sampler.hpp: temp <= 0 is greedy; repetition penalty divides, so it must be > 0)
    const SamplingParams& sp = c.sampling;
    if (!(sp.temp >= 0.0f) || !std::isfinite(sp.temp)) return fail("--temp must be >= 0");
    if (!std::isfinite(sp.top_p)) return fail("--top-p must be a finite number");
    if (!(sp.min_p >= 0.0f && sp.min_p <= 1.0f)) return fail("--min-p must be in [0, 1]");
    if (!std::isfinite(sp.presence_penalty)) return fail("--presence-penalty must be finite");
    if (!std::isfinite(sp.frequency_penalty)) return fail("--frequency-penalty must be finite");
    if (!(sp.repetition_penalty > 0.0f) || !std::isfinite(sp.repetition_penalty)) return fail("--repeat-penalty must be > 0");
    if (!(sp.top_a >= 0.0f && sp.top_a <= 1.0f)) return fail("--top-a must be in [0, 1]");
    if (!(sp.tfs >= 0.0f && sp.tfs <= 1.0f)) return fail("--tfs must be in [0, 1]");
    if (!(sp.typical >= 0.0f && sp.typical <= 1.0f)) return fail("--typical must be in [0, 1]");
    if (!(sp.xtc_probability >= 0.0f && sp.xtc_probability <= 1.0f)) return fail("--xtc-probability must be in [0, 1]");
    if (!(sp.xtc_threshold >= 0.0f && sp.xtc_threshold <= 0.5f)) return fail("--xtc-threshold must be in [0, 0.5]");
    if (!(sp.dynatemp_min >= 0.0f && sp.dynatemp_max >= 0.0f && std::isfinite(sp.dynatemp_min) && std::isfinite(sp.dynatemp_max)))
        return fail("--dynatemp-min and --dynatemp-max must be >= 0");
    if (sp.dynatemp_min > sp.dynatemp_max) return fail("--dynatemp-min is above --dynatemp-max");
    if (!(sp.dynatemp_exponent >= 0.0f) || !std::isfinite(sp.dynatemp_exponent)) return fail("--dynatemp-exponent must be >= 0");
    if (!(sp.smoothing_factor >= 0.0f) || !std::isfinite(sp.smoothing_factor)) return fail("--smoothing-factor must be >= 0");
    if (!std::isfinite(sp.smoothing_curve)) return fail("--smoothing-curve must be a finite number");
    if (sp.list_scoped() && (sp.top_k < 1 || sp.top_k > kListMax))
        return fail("--top-a, --tfs, --typical, --xtc-probability, --dynatemp-min / --dynatemp-max and --smoothing-factor work on the top-k list: they need --top-k 1.." +
                    std::to_string(kListMax));
    return true;
}

bool validate_and_derive(EngineConfig& c, std::string& err) {
    auto fail = [&](const std::string& m) { err = m; return false; };
    if (!validate_server(c, err)) return false;
    if (c.server.parallel > 8) return fail("--parallel expects auto or 1..8, got '" + std::to_string(c.server.parallel) + "'");

    // engine shape
    if (c.model.max_seq_len < 1 || c.model.max_seq_len > (1 << 20)) return fail("--ctx-size must be 1..1048576");
    if (c.prefill.chunk < 1) return fail("--batch-size must be >= 1");
    if (c.model.kv.k != c.model.kv.v && (c.model.kv.k == KvForm::Fp16 || c.model.kv.v == KvForm::Fp16))
        return fail("--kv " + kv_forms_name(c.model.kv) + ": with this model fp16 goes with fp16 only (keys and values are multiplied as FP16 words there, as BF16 words with every other form)");
    c.derived.scrub_enabled = c.scrub.enabled;

    if (!validate_generation(c, err)) return false;

    const DraftConfig& dr = c.draft;
    if (dr.kind == DraftKind::DFlash2 && c.paths.dflash.empty()) return fail("--spec dflash2 needs the drafter's file: --model-draft");

    // chat template controls: the same rules the template enforces (conflicts and bad effort values) are checked here
    ChatOptions co;
    co.enable_thinking = (c.chat.enable_thinking == Thinking::Unset) ? -1 : (c.chat.enable_thinking == Thinking::On ? 1 : 0);
    if (c.chat.reasoning_effort == ReasoningEffort::Medium) c.chat.reasoning_effort = ReasoningEffort::High;                    // it has no medium: its High is the usual one
    co.reasoning_effort = effort_name(c.chat.reasoning_effort);
    co.preserve_thinking = c.chat.preserve_thinking;
    std::string effective;
    std::string chat_err;
    if (!normalize_thinking(co, effective, chat_err)) return fail("chat: " + chat_err);

    c.derived.spec_k_max = dr.k_max;
    return true;
}

}  // namespace

const char* effort_name(ReasoningEffort e) {
    static const char* const names[] = {"", "off", "low", "high", "xhigh", "medium"};
    return names[static_cast<int>(e)];
}

bool validate_shared(const EngineConfig& c, std::string& err) {
    if (c.model.max_seq_len < 1 || c.model.max_seq_len > (1 << 20)) { err = "--ctx-size must be 1..1048576"; return false; }
    return validate_server(c, err) && validate_generation(c, err);
}

bool finalize_and_validate(EngineConfig& cfg, std::string& err) {
    cfg.derived = Derived();
    return validate_and_derive(cfg, err);
}

}  // namespace bfuzed::config
