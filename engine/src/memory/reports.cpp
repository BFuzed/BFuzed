// What a start would take (memory/reports.hpp). The model family answers for one set of words (memory/forecast.hpp); what lies between those answers is searched for here.
#include "memory/reports.hpp"

#include "bfuzed_format.hpp"
#include "cache/direct_file.hpp"
#include "config/engine_config.hpp"
#include "memory/forecast.hpp"
#include "model_file.hpp"
#include "models/muse/plan.hpp"
#include "models/qwen/plan.hpp"
#include "product.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>

namespace bfuzed {
namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int64_t kLongest = 1 << 20, kContextStep = 1024;

int wrong(const std::string& why) {
    std::printf("%s\n", JsonObject()("error", why).str().c_str());
    return 2;
}

std::string gigabytes(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f GB", static_cast<double>(bytes) / kGiB);
    return b;
}

using Words = config::EngineConfig;
using Change = std::function<void(Words&, int64_t)>;

// The largest n in (lo, hi] in steps of `step` with which it is right; `lo` is.
int64_t largest(int64_t lo, int64_t hi, int64_t step, const std::function<bool(int64_t)>& right) {
    if (right(hi)) return hi;
    int64_t a = lo / step, b = hi / step;                     // a: right, b: not
    while (b - a > 1) (right((a + b) / 2 * step) ? a : b) = (a + b) / 2;
    return std::max(lo, a * step);
}

void set_context(Words& c, int64_t n) { c.model.max_seq_len = static_cast<int>(n), c.model.max_seq_given = true; }
void set_limit(MemSpec& m, int64_t mib) { m.given = true, m.percent = false, m.value = static_cast<double>(mib) / 1024.0; }

class Report {
public:
    Report(Forecaster& f, const Words& c) : f_(f), c_(c), now_(f.with(c)) {}

    JsonObject json(bool muse, uint32_t level) {
        const bool cards = !now_.card.empty();
        JsonObject o;
        o("model", JsonObject()("family", muse ? "muse-glimmer-30b" : "qwen4-35b")("level", level_name(level))("lossless", level == kLevelLossless)("weights", f_.weights));
        const char* const by = now_.fits || !cards ? nullptr : blame();
        o("fits", now_.fits)("why", text_or_null(now_.fits ? "" : why(by)));
        if (now_.fits || now_.of == Forecast::Short::None) o("short", nullptr);
        else o("short", JsonObject()("of", now_.of == Forecast::Short::Vram ? "vram" : "ram")("bytes", now_.short_bytes ? std::optional<uint64_t>(now_.short_bytes) : std::nullopt)("by", by));
        if (!cards) return o;
        o("context", now_.context)("auto", autos());
        o("longest", longest());
        JsonObject types;
        for (const char* const name : {"fp16", "bfuzed16", "fp16/int8", "bfuzed16/8", "int8", "bfuzed8/4", "nvfp4", "int4"})
            if (KvForms kv; parse_kv_forms(name, kv)) types(name, f_.token_bytes(kv));
        o("conversation", JsonObject()("token", f_.token_bytes(c_.model.kv))("fixed", now_.conversation_fixed)("full", now_.conversation_full)("types", types));
        JsonArray list;
        uint64_t on_cards = 0;
        for (const Forecast::Card& c : now_.card) {
            on_cards += c.weights;
            list(JsonObject()("index", c.index)("name", c.name)("total", c.total)("free", c.free)("weights", c.weights)("conversations", c.conversations)("buffers", c.buffers)("left", c.left));
        }
        const uint64_t taken = now_.ram_weights + now_.ram_engine, elsewhere = now_.ram_weights + now_.disk_weights;
        o("cards", list)("ram", JsonObject()("free", now_.ram_free)("weights", now_.ram_weights)("engine", now_.ram_engine)("left", now_.ram_free > taken ? now_.ram_free - taken : 0))("disk", JsonObject()("weights", now_.disk_weights));
        o("in_vram", on_cards + elsewhere ? static_cast<double>(on_cards) / static_cast<double>(on_cards + elsewhere) : 0.0);
        const auto range = [](const Limits& l) { return l.most ? JsonObject()("least", l.least)("most", l.most) : JsonObject()("least", nullptr)("most", nullptr); };
        o("vram", range(vram()))("ram_limit", muse ? Raw{"null"} : Raw{range(limits([](Words& c, int64_t mib) { set_limit(c.experts.ram, mib); }, now_.ram_free)).str()});
        o("draft", JsonObject()("will", now_.spec != "none")("why", text_or_null(now_.no_draft)));
        o("vision", JsonObject()("vram", now_.vision_vram)("ram", now_.vision_ram)("for_a_picture", now_.vision_picture));
        return o;
    }

    struct Limits { uint64_t least = 0, most = 0; };          // most 0: nothing helps
    Limits vram() const { return now_.card.empty() ? Limits{} : limits([](Words& c, int64_t mib) { set_limit(c.experts.vram, mib); }, now_.card[0].total); }

private:
    Forecast with(const Change& change, int64_t n) const {
        Words c = c_;
        change(c, n);
        return f_.with(c);
    }

    bool start(const Change& change, int64_t n) const {
        Words c = c_;
        change(c, n);
        return f_.fits(c);
    }

    // What Auto comes to; without what somebody has chosen.
    JsonObject autos() const {
        Words c = c_;
        const auto given = [&](const char* name) { return std::find(c_.given.begin(), c_.given.end(), name) != c_.given.end(); };
        const bool chosen = given("--ctx-size") || given("--parallel") || given("--spec") || given("--fast-prefill") || given("--fast-decode");
        c.model.max_seq_given = false;
        c.server.parallel = 0;
        c.draft.kind = config::DraftKind::Auto;
        c.prefill.fast = c.model.fast_decode = config::FastMode::Auto;
        const Forecast f = chosen ? f_.with(c) : now_;
        return JsonObject()("max-seq", f.context)("parallel", f.parallel)("spec", f.spec)("fast-prefill", f.fast_prefill)("fast-decode", f.fast_decode);
    }

    // The longest context that starts, and the longest one with which every weight stays on the card, whatever else was asked for.
    JsonObject longest() const {
        const auto fits = [&](int64_t n) { return start(set_context, n); };
        const auto whole = [&](int64_t n) { const Forecast f = with(set_context, n); return f.fits && f.whole; };
        JsonObject o;
        const int64_t least = now_.fits ? std::max<int64_t>(now_.context / kContextStep * kContextStep, kContextStep) : fits(kContextStep) ? kContextStep : 0;
        o("fits", least ? std::optional<int64_t>(largest(least, kLongest, kContextStep, fits)) : std::nullopt);
        const int64_t in_vram = !least ? 0 : now_.whole ? least : whole(kContextStep) ? kContextStep : 0;
        o("in_vram", in_vram ? std::optional<int64_t>(largest(in_vram, kLongest, kContextStep, whole)) : std::nullopt);
        return o;
    }

    // What a limit of memory may say with these words, in steps of a quarter of a GB.
    Limits limits(const Change& set, uint64_t all) const {
        constexpr int64_t kStep = 256;
        const int64_t top = static_cast<int64_t>(all >> 20) / kStep * kStep;
        const auto fits = [&](int64_t mib) { return start(set, mib); };
        int64_t inside = 0;                                   // one that fits: they lie side by side, too little below them and more than there is above
        for (int64_t part = 2; !inside && part <= 16; part *= 2)
            for (int64_t k = part - 1; !inside && k > 0; k -= part == 2 ? 1 : 2)
                if (const int64_t mib = top * k / part / kStep * kStep; mib > 0 && fits(mib)) inside = mib;
        if (!inside) return {};
        int64_t a = 0, b = inside / kStep;                    // a: too little, b: enough
        while (b - a > 1) (fits((a + b) / 2 * kStep) ? b : a) = (a + b) / 2;
        const int64_t most = largest(inside, top, kStep, fits);
        return {static_cast<uint64_t>(b * kStep) << 20, static_cast<uint64_t>(most) << 20};
    }

    // The option without which it would fit, the likeliest one first; null: none of them, it is the model itself.
    const char* blame() const {
        struct Try { const char* name; bool given; Change without; };
        const bool draft = c_.draft.kind == config::DraftKind::DFlash2 || c_.draft.kind == config::DraftKind::Mtp;
        const Try vram{"vram", c_.experts.vram.given, [](Words& c, int64_t) { c.experts.vram = {}; }}, ram{"ram", c_.experts.ram.given, [](Words& c, int64_t) { c.experts.ram = {}; }};
        const bool card = now_.of == Forecast::Short::Vram;
        for (const Try& t : {card ? vram : ram, Try{"ram-reserve", c_.experts.ram_reserve.given, [](Words& c, int64_t) { c.experts.ram_reserve = {}; }},
                             Try{"spec", draft, [](Words& c, int64_t) { c.draft.kind = config::DraftKind::None; }},
                             Try{"max-seq", c_.model.max_seq_given, [](Words& c, int64_t) { c.model.max_seq_given = false, c.model.max_seq_len = Words{}.model.max_seq_len; }}, card ? ram : vram,
                             Try{"kv", true, [](Words& c, int64_t) { c.model.kv = {KvForm::Int4, KvForm::Int4}; }}, Try{"gpu", !c_.experts.gpu.empty() && c_.experts.gpu != "auto", [](Words& c, int64_t) { c.experts.gpu.clear(); }}})
            if (t.given && start(t.without, 0)) return t.name;
        return nullptr;
    }

    std::string why(const char* by) const {
        const bool vram = now_.of == Forecast::Short::Vram;
        if (now_.of == Forecast::Short::None || now_.card.empty()) return now_.why;
        const std::string what = vram ? "VRAM" : "RAM", much = now_.short_bytes ? gigabytes(now_.short_bytes) + " more " + what : "more " + what, there = now_.locked ? " than the system lets one program use" : " than there is";
        const std::string_view option = by ? by : "";
        const uint64_t free = vram ? now_.card[0].free : now_.ram_free, set = mem_spec_bytes(vram ? c_.experts.vram : c_.experts.ram, vram ? now_.card[0].total : now_.ram_free);
        if (option == (vram ? "vram" : "ram")) {
            const std::string limit = "The " + what + " limit of " + gigabytes(set);
            return limit + (set > free ? " is more than what is free (" + gigabytes(free) + ")." : " is too small: this model needs " + much + ".");
        }
        if (option == "vram" || option == "ram") return "With this " + std::string(vram ? "RAM" : "VRAM") + " limit the model needs " + much + there + ".";
        if (option == "spec") return std::string(c_.draft.kind == config::DraftKind::Mtp ? "The MTP head" : "The draft model") + " needs " + much + there + " beside this model.";
        if (option == "ram-reserve") return "The RAM that is to stay free leaves too little for this model: it needs " + much + ".";
        if (option == "max-seq") return "A context length of " + console::grouped(c_.model.max_seq_len) + " tokens needs " + much + there + ".";
        if (option == "gpu") return "This model needs " + much + " than the chosen card has.";
        return "This model needs " + much + there + (vram ? " on the " + now_.card[0].name : "") + ".";
    }

    Forecaster& f_;
    const Words c_;
    const Forecast now_;
};

std::unique_ptr<Forecaster> forecaster_of(const Words& c, uint32_t instead_of, std::string& err) {
    set_cached_reads(c.paths.model);                          // a read around the system's cache would drop what a load has left of the file there, and wait for that
    const PlanFacts facts = plan_facts(-1, instead_of);
    return config::file_arch(c.paths.model) == kArchMuseGlimmer30b ? muse::forecaster(c, facts, err) : qwen::forecaster(c, facts, err);
}

}  // namespace

bool vram_limits(const config::EngineConfig& c, uint64_t& least, uint64_t& most) {
    std::string none;
    const std::unique_ptr<Forecaster> f = forecaster_of(c, 0, none);
    if (!f) return false;
    const Report::Limits l = Report(*f, c).vram();
    least = l.least, most = l.most;
    return most != 0;
}

int report_plan(const std::vector<std::string>& words) {
    std::vector<const char*> argv = {"bfuzed-engine"};
    uint32_t instead_of = 0;
    bool serve = false;
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i] == "--instead-of" && i + 1 < words.size()) { instead_of = static_cast<uint32_t>(std::strtoul(words[++i].c_str(), nullptr, 10)); continue; }
        serve = serve || words[i] == "--serve" || words[i] == "--chat" || words[i] == "--prompt" || words[i] == "--prompt-file";
        argv.push_back(words[i].c_str());
    }
    if (!serve) argv.push_back("--serve");
    Words c;
    std::string err;
    if (!config::parse_args(static_cast<int>(argv.size()), argv.data(), c, err)) return wrong(err);
    if (const std::string choice = config::model_choice_message(c.paths); !choice.empty()) return wrong(choice);
    if (std::error_code none; !std::filesystem::is_regular_file(c.paths.model, none)) return wrong("there is no model file '" + c.paths.model + "'");
    const bool muse = config::file_arch(c.paths.model) == kArchMuseGlimmer30b;
    if (!(muse ? config::validate_shared(c, err) : config::finalize_and_validate(c, err))) return wrong(err);
    uint32_t level = kLevelLossless;
    read_model_level(c.paths.model, level);
    const std::unique_ptr<Forecaster> f = forecaster_of(c, instead_of, err);
    if (!f) return wrong(err);
    std::printf("%s\n", Report(*f, c).json(muse, level).str().c_str());
    return 0;
}

}  // namespace bfuzed
