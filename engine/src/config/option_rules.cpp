#include "config/option_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "kv/kv_form.hpp"
#include "util/json_out.hpp"

namespace bfuzed::config {
namespace {
constexpr double kWindowsNeeds = 1.25;                        // GB of VRAM: with less free Windows moves memory between VRAM and RAM (memory/card_free.hpp)

std::string gb(double v) {                                    // "31.8 GB"
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f GB", v);
    return b;
}

std::string call_key(const char* text, const std::string& body) { return JsonObject()("what", "call")("text", text)("path", "/v1/settings")("body", Raw{body}).str(); }
std::string go_key(const char* text, const char* to) { return JsonObject()("what", "go")("text", text)("to", to).str(); }
std::string use_auto(const char* key) { return "[" + call_key("Use Auto", JsonObject()("reset", JsonArray()(key)).str()) + "]"; }

std::string gpu_name(size_t i, const Facts& x) {              // two of a kind are told apart by their numbers
    if (i >= x.gpus.size()) return "GPU " + std::to_string(i);
    int same = 0;
    for (const Facts::Gpu& g : x.gpus) same += g.name == x.gpus[i].name;
    return x.gpus[i].name + (same > 1 ? " (" + std::to_string(i) + ")" : "");
}

class Judge {
public:
    Judge(Family f, const Values& v, const Facts& facts) : f_(f), v_(v), x_(facts) {}

    std::map<std::string, Judged> all() {
        for (const Option& o : options())
            if (o.has(f_) && o.setting()) {
                Judged& j = r_[o.key];
                j.standard = standard_value(o, f_);
                if (o.standard_text.of(f_)) j.standard_text = o.standard_text.of(f_);
                if (const auto told = x_.autos.find(o.key); told != x_.autos.end()) j.standard = told->second, j.standard_text.clear();
            }
        cards();                                              // the order counts where Auto of one depends on another one
        memory();
        prompt_cache();
        sampling();
        reply();
        context();
        speed();
        vision();
        loading();
        program();
        studio();
        for (auto& [key, j] : r_) std::stable_sort(j.says.begin(), j.says.end(), [](const Say& a, const Say& b) { return a.kind < b.kind; });
        return std::move(r_);
    }

private:
    // ---- values ----
    const Json& set(const char* key) const { static const Json none; const auto it = v_.find(key); return it == v_.end() ? none : it->second; }
    bool is_set(const char* key) const { return set(key).type != Json::Null; }
    const Json& now(const char* key) { const Json& v = set(key); return v.type != Json::Null ? v : r_[key].standard; }      // set, or what Auto is
    double num(const char* key, double otherwise = 0) { const Json& v = now(key); return v.type == Json::Num ? std::strtod(v.s.c_str(), nullptr) : otherwise; }
    std::string str(const char* key) { const Json& v = now(key); return v.type == Json::Str || v.type == Json::Num ? v.s : ""; }
    bool on(const char* key) { return now(key).type == Json::Bool && now(key).b; }
    // GB of a size that is a number or a share of `whole`; negative: Auto, or nobody knows how much the whole is
    double size(const char* key, double whole) const {
        const Json& v = set(key);
        if (v.type == Json::Num) return std::strtod(v.s.c_str(), nullptr);
        if (v.type == Json::Str && !v.s.empty() && v.s.back() == '%' && whole > 0) return std::atof(v.s.c_str()) / 100 * whole;
        return -1;
    }

    // ---- sayings ----
    void say(const char* key, Say::Kind kind, std::string text, std::string keys = {}) { if (const auto it = r_.find(key); it != r_.end()) it->second.says.push_back({kind, std::move(text), std::move(keys)}); }
    void mute(std::initializer_list<const char*> keys, const std::string& text) { for (const char* k : keys) if (const auto it = r_.find(k); it != r_.end() && !it->second.first(Say::Mute)) say(k, Say::Mute, text); }
    void standard(const char* key, Json value, std::string text = {}, std::string why = {}) {
        const auto it = r_.find(key);
        if (it == r_.end()) return;
        it->second.standard_why = std::move(why);
        if (x_.autos.count(key)) return;                      // the engine knows better
        it->second.standard = std::move(value);
        it->second.standard_text = std::move(text);
    }

    // ---- generation ----
    bool reasons() { return !(f_ == Qwen && str("reasoning-effort") == "off"); }

    void sampling() {
        const bool from_file = is_set("generation-config") && set("generation-config").s != "none", nothing = is_set("generation-config") && !from_file;
        const Recommended of = recommended(f_, reasons(), set("generation-config"));
        if (from_file) {                                      // what the file says is known to whoever reads it
            for (const char* k : {"temp", "top-p", "top-k"}) r_[k].standard_text = "as the file says", r_[k].standard = Json();
        } else {
            const std::string why = nothing ? "because no recommended values are used" : of.why;
            standard("temp", json_of(of.temp), "", why);
            standard("top-p", json_of(of.top_p), "", nothing ? "" : of.why);
            standard("top-k", json_of(static_cast<double>(of.top_k)));
        }
        standard("presence-penalty", json_of(of.presence), "", of.presence != 0 ? of.why : "");

        const double low = num("dynatemp-min"), high = num("dynatemp-max");
        const bool dynamic = low != high, temp_known = now("temp").type == Json::Num;
        const auto share = [&](const char* k) { const double x = num(k); return x > 0 && x < 1; };
        const bool lists = num("top-a") > 0 || share("tfs") || share("typical") || num("xtc-probability") > 0 || dynamic || num("smoothing-factor") > 0;
        const std::initializer_list<const char*> choosing = {"top-p", "top-k", "min-p", "typical", "tfs", "top-a", "xtc-probability", "xtc-threshold", "dynatemp-min", "dynatemp-max", "dynatemp-exponent", "smoothing-factor", "smoothing-curve", "seed"};
        if (temp_known && num("temp") == 0) {
            mute(choosing, "No effect at temperature 0.");
        } else {
            const auto but = [&](const char* own, const std::string& text) {
                if (std::string_view(own) != "min-p") mute({"min-p", "typical"}, text);              // (typical-p comes first and may take the likeliest token away)
                for (const char* k : choosing) if (std::string_view(k) != own && std::string_view(k) != "min-p" && std::string_view(k) != "typical") mute({k}, text);
                mute({"temp"}, text);
            };
            if (num("top-k") == 1) but("top-k", "No effect with top-k 1.");
            if (num("min-p") >= 1) but("min-p", "No effect with min-p 1.");
            if (dynamic) mute({"temp"}, "Dynamic temperature takes its place.");
        }
        if (lists) {
            r_["top-k"].low = 1, r_["top-k"].high = 64;
            const double k = num("top-k");
            if (k < 1 || k > 64) say("top-k", Say::Lock, "1 to 64 while one of \"More samplers\" is on.");
        }
        if (num("penalty-last-n", -1) == 0) mute({"presence-penalty", "frequency-penalty", "repetition-penalty"}, "No effect with a penalty range of 0.");
        if (num("presence-penalty") == 0 && num("frequency-penalty") == 0 && num("repetition-penalty", 1) == 1) mute({"penalty-last-n"}, "No effect without a penalty.");
        if (num("xtc-probability") == 0) mute({"xtc-threshold"}, "No effect while XTC probability is 0.");
        if (num("smoothing-factor") == 0) mute({"smoothing-curve"}, "No effect while the smoothing factor is 0.");
        if (!dynamic) mute({"dynatemp-exponent"}, "No effect while dynamic temperature is off.");
        if (low > high) say("dynatemp-min", Say::Lock, "Not above the upper end."), say("dynatemp-max", Say::Lock, "Not below the lower end.");
        if (str("client-sampling") == "ignore")
            say("temp", Say::Fact, "For all requests: sampling sent by clients is ignored.", "[" + go_key("Change", "#api/client-sampling") + "]");
        if (is_set("logit-bias")) say("logit-bias", Say::Fact, std::string("Token ids of ") + family_name(f_) + ".");
    }

    // How many tokens of a reply of at most `max` tokens are kept for the answer (serve/thinking_budget.cpp).
    double reserve(double max) {
        if (is_set("answer-room")) return std::min(num("answer-room"), std::max(0.0, max - 1));
        return max < 32 ? 0 : std::min(std::max(512.0, std::floor(max / 4)), std::floor(max / 2));
    }

    void reply() {
        const double max = num("max-tokens"), context = num("max-seq"), budget = num("reasoning-budget-tokens");
        if (!reasons()) mute({"reasoning-budget-tokens", "answer-room"}, "No effect while reasoning is off.");
        else if (max > 0 && is_set("answer-room") && num("answer-room") >= max) say("answer-room", Say::Fact, "Leaves no room for reasoning: the whole reply is reserved.");
        else if (max > 0 && budget > 0 && budget > max - reserve(max)) mute({"reasoning-budget-tokens"}, "No effect: the answer reserve ends reasoning earlier.");
        if (max > 0 && context > 0 && max >= context) mute({"max-tokens"}, "No effect: the context is full before.");
    }

    // ---- context ----
    void context() {
        standard("max-seq", Json(), f_ == Muse ? "what fits, at least 32K" : "up to 128K");
        const double tokens = num("max-seq"), each = kv_bytes_per_token(f_, str("kv")) / 1073741824.0;
        if (is_set("max-seq") && tokens < 8192) say("max-seq", Say::Harm, "Many clients send longer prompts than this, and such requests are refused.");
        if (tokens > 0 && each > 0) say("max-seq", Say::Fact, "When full: " + gb(tokens * each) + " of VRAM for each request.");
        if (f_ == Muse) standard("parallel", Json(), x_.level == 16 ? "as many as fit; one with a part in RAM" : "64, or as many as fit");
        if (x_.trouble) {
            const Facts::Trouble& t = *x_.trouble;
            const Option* const o = option(t.key);
            if (o && o->setting())
                say(o->key, t.model ? Say::Fact : Say::Failed, t.text, t.model ? "" : t.works.type == Json::Null ? use_auto(o->key) :
                    "[" + call_key(("Use " + value_text(*o, f_, t.works)).c_str(), JsonObject()("set", Raw{JsonObject()(o->key, t.works).str()}).str()) + "]");
        }
    }

    // ---- speed ----
    bool drafts() { const std::string s = is_set("spec") ? set("spec").s : "dflash2"; return s == "mtp" || (s == "dflash2" && x_.draft_model.value_or(true)); }

    void speed() {
        const std::string missing = "The DFlash2 draft model is not downloaded.";
        if (x_.draft_model.value_or(false)) standard("spec", json_of(std::string("dflash2")));
        if (x_.draft_model && !*x_.draft_model) {
            const std::string get = "[" + go_key(x_.draft_size.empty() ? "Download" : ("Download " + x_.draft_size).c_str(), "#models") + "]";
            r_["spec"].off["dflash2"] = missing;
            standard("spec", json_of(std::string("none")), "Off", "because the draft model is not downloaded");
            if (!is_set("spec") || set("spec").s == "dflash2") say("spec", Say::Lock, missing, get);
        }
        if (!drafts()) mute({"suffix-draft", "draft-max", "draft-vocab-size"}, "No effect without speculative decoding.");
        if (is_set("prefill") && num("max-seq") > 0 && num("prefill") > num("max-seq")) mute({"prefill"}, "No effect above the context length.");
        if (f_ != Muse) return;
        char bits[32];
        std::snprintf(bits, sizeof(bits), "%.4g", x_.level);
        const bool known = x_.level > 0, small = known && x_.level < 5;
        const int cards = gpus_chosen(set("gpu"), x_);
        bool old = x_.gpus_known && cards > 0;                // every GPU in use is of the RTX 30 series
        for (int i = 0; i < cards && old; ++i) old = x_.gpus[static_cast<size_t>(std::min<size_t>(i, x_.gpus.size() - 1))].series == 30;
        standard("fast-prefill", json_of(std::string(small ? "on" : "off")), !known ? "on below 5 bits" : small ? "on" : "off, this level has " + std::string(bits) + " bits");
        standard("fast-decode", json_of(std::string(small && old ? "on" : "off")), !known ? "on below 5 bits with RTX 30" : small && !old ? "off, it helps on RTX 30" : small ? "on" : "off, this level has " + std::string(bits) + " bits");
        if (x_.level == 16) {
            standard("fast-prefill", json_of(std::string("off"))), standard("fast-decode", json_of(std::string("off")));
            mute({"fast-prefill", "fast-decode"}, "No effect with BFuzed16, which always computes exactly.");
        }
    }

    // ---- vision and documents ----
    void vision() {
        const bool on_now = on("vision");
        if (!on_now) mute({"vision-by", "video-max-tokens"}, "No effect while Vision is off.");
        else if (x_.ffmpeg && x_.ffmpeg->empty()) mute({"video-max-tokens"}, "No effect without FFmpeg.");
        if (f_ == Qwen) {
            Judged& by = r_["vision-by"];
            const bool two = x_.gpus.size() > 1;
            if (x_.gpus_known && !two) by.off["second"] = "There is no second GPU.";
            else if (x_.gpus_known && gpus_chosen(set("gpu"), x_) < 2) by.off["second"] = "GPUs is set to one GPU.";
            if (str("vision-by") == "second" && by.off.count("second")) say("vision-by", Say::Failed, by.off["second"] + " The main one is used.", use_auto("vision-by"));
        }
        const std::string choose = "[" + JsonObject()("what", "folder")("text", "Choose folder").str() + "]";
        if (x_.pdfium) {
            Judged& j = r_["pdfium-dir"];
            j.good = *x_.pdfium, j.state = "PDF, Word, Excel, PowerPoint and text work.";
            if (!*x_.pdfium) say("pdfium-dir", Say::Failed, "PDF: PDFium is missing. Word, Excel, PowerPoint and text work.", choose);
        }
        if (x_.ffmpeg) {
            Judged& j = r_["ffmpeg-dir"];
            j.good = !x_.ffmpeg->empty(), j.state = "FFmpeg " + *x_.ffmpeg + " found.";
            if (x_.ffmpeg->empty()) say("ffmpeg-dir", on_now ? Say::Fact : Say::Mute, "FFmpeg is missing, video is refused.", choose);
        }
        if (f_ != Qwen) return;
        if (!is_set("lora")) mute({"lora-cache-dir"}, "Not used without an adapter.");
        else if (x_.adapters.empty() && x_.level > 0 && x_.level != 16) say("lora", Say::Fact, "Most adapters need BFuzed16: the smaller levels keep the tensors they change compressed.");
        if (is_set("lora") && x_.lora_copy && !x_.lora_copy->there) {
            const Facts::MergedCopy& c = *x_.lora_copy;
            char size[32];
            std::snprintf(size, sizeof(size), "%.1f GB", c.bytes / 1e9);                                 // (files are counted in 10^9)
            const std::string on = c.drive.empty() ? "" : " on " + c.drive;
            if (c.free >= 0 && c.free < c.bytes + 1e9) {
                char free[32];
                std::snprintf(free, sizeof(free), "%.1f GB", c.free / 1e9);
                say("lora", Say::Lock, "These adapters need a merged copy of the model, " + std::string(size) + on + ", and " + free + " are free there.", "[" + go_key("Choose another folder", "#settings/lora-cache-dir") + "]");
            } else {
                say("lora", Say::Fact, "The first load with this set writes a merged copy of the model, " + std::string(size) + on + ", and takes minutes.");
            }
        }
    }

    // ---- GPUs and memory ----
    void cards() {
        const Json& chosen = set("gpu");
        Judged& j = r_["gpu"];
        const size_t n = x_.gpus.size();
        for (size_t i = 0; i < n; ++i) j.choices.push_back({std::to_string(i), gpu_name(i, x_), gb(x_.gpus[i].total) + " VRAM", x_.gpus[i].series ? "" : "Not of the RTX 30, 40 or 50 series."});
        for (size_t i = 0; i < n; ++i)
            for (size_t k = 0; k < n; ++k)
                if (i != k && x_.gpus[i].series && x_.gpus[k].series) j.choices.push_back({std::to_string(i) + "," + std::to_string(k), n == 2 ? "Both, " + gpu_name(i, x_) + " first" : gpu_name(i, x_) + ", then " + gpu_name(k, x_), "", ""});
        if (!x_.gpus_known) return;
        j.standard_text = x_.gpus.empty() ? "none was found" : x_.gpus.size() == 1 ? x_.gpus[0].name : "the fastest one, both when it helps";
        if (chosen.type == Json::Str) {
            bool gone = false;
            for (size_t at = 0; at < chosen.s.size();) {
                gone |= static_cast<size_t>(std::atoi(chosen.s.c_str() + at)) >= x_.gpus.size();
                const size_t comma = chosen.s.find(',', at);
                at = comma == std::string::npos ? chosen.s.size() : comma + 1;
            }
            if (gone) say("gpu", Say::Failed, x_.gpus.size() == 1 && chosen.s.find(',') != std::string::npos ? "The second GPU is not here any more. The other one is used." : "This GPU is not here any more. Auto is used.", use_auto("gpu"));
        }
    }

    const Facts::Gpu* main_gpu() {
        if (x_.gpus.empty()) return nullptr;
        const Json& g = set("gpu");
        const size_t i = g.type == Json::Str ? static_cast<size_t>(std::atoi(g.s.c_str())) : 0;
        return &x_.gpus[i < x_.gpus.size() ? i : 0];
    }

    void vram_limit(const char* key, const Facts::Gpu* g, double keeps) {
        if (!g || r_.find(key) == r_.end()) return;
        r_[key].low = 1;
        r_[key].high = std::floor(g->total * 10) / 10;
        standard(key, json_of(std::max(0.0, std::floor((g->free - keeps) * 10) / 10)));
        const double limit = size(key, g->total);
        if (limit < 0) return;
        const double left = g->free - limit;
        if (limit > g->total) say(key, Say::Lock, "This GPU has " + gb(g->total) + ".");
        else if (left < kWindowsNeeds)
            say(key, Say::Harm, left <= 0 ? "More than the " + gb(std::max(0.0, g->free)) + " that are free now: loading will say so." :
                x_.windows ? "Leaves " + gb(left) + " of VRAM. Windows then moves memory all the time, and everything on this GPU can become up to ten times slower." :
                             "Leaves " + gb(left) + " of VRAM. Another program that needs more then fails, and so may this one.");
    }

    void memory() {
        vram_limit("vram", main_gpu(), f_ == Muse ? kWindowsNeeds : 1.5);
        if (f_ == Qwen) {
            Judged& second = r_["peer-vram"];
            second.absent = x_.gpus_known && x_.gpus.size() < 2;
            if (gpus_chosen(set("gpu"), x_) < 2) mute({"peer-vram"}, "No effect with one GPU.");
            if (x_.gpus.size() > 1) {
                const Facts::Gpu* const main = main_gpu();
                vram_limit("peer-vram", main == &x_.gpus[0] ? &x_.gpus[1] : &x_.gpus[0], 0.6);
            }
        } else {
            standard("dynamic-vram", json_of(true));
            say("dynamic-vram", Say::Lock, "This model always does it.");
        }
        if (x_.ram_total > 0) {
            standard("ram-reserve", json_of(std::round(std::clamp(x_.ram_total * 0.05, 1.5, 8.0) * 10) / 10));
            const double keep = size("ram-reserve", x_.ram_total), limit = size("ram", x_.ram_total);
            r_["ram-reserve"].high = std::floor(x_.ram_total);
            if (keep >= x_.ram_total) say("ram-reserve", Say::Lock, "This computer has " + gb(x_.ram_total) + ".");
            else if (keep >= 0 && keep < 1.5) say("ram-reserve", Say::Harm, "Leaves " + gb(keep) + " of RAM for everything else. The whole computer can stall when it runs short.");
            if (f_ == Qwen) {
                r_["ram"].high = std::floor(x_.ram_total);
                if (limit > x_.ram_total) say("ram", Say::Lock, "This computer has " + gb(x_.ram_total) + ".");
            }
        }
        if (f_ == Qwen) {
            standard("dynamic-ram", json_of(!is_set("ram")), "", is_set("ram") ? "because a RAM limit is set" : "");
            if (is_set("ram")) say("ram", Say::Fact, on("dynamic-ram") ? "The prompt cache comes on top of it." : "Dynamic RAM is off with it. The prompt cache comes on top of it.");
            if (x_.ram_total > 0) r_["ple-cache-mb"].high = std::min(65536.0, std::floor(x_.ram_total) * 1024);
            if (x_.ram_total > 0 && num("ple-cache-mb") / 1024 >= x_.ram_total) say("ple-cache-mb", Say::Lock, "This computer has " + gb(x_.ram_total) + " of RAM.");
        }
        if (!on("no-checksums")) {                            // (the key is that of the option; the setting is "Verify weights when loading")
            say("no-checksums", Say::Harm, "A damaged file or a memory error then gives wrong output without a sign.");
            mute({"scrub"}, "No effect while weights are not verified when loading.");
        } else if (x_.checksums && !*x_.checksums) {
            mute({"scrub", "no-checksums"}, "No effect: this model file carries no checksums.");
        } else if (!on("scrub")) {
            say("scrub", Say::Harm, "A memory error then gives wrong output without a sign.");
        }
    }

    void prompt_cache() {
        if (x_.ram_total > 0) {
            standard("prompt-cache-ram", json_of(std::floor(std::min(8.0, x_.ram_total / 10) * 10) / 10));
            r_["prompt-cache-ram"].high = std::floor(x_.ram_total);
        }
        if (x_.cache_disk_free >= 0) {
            const double room = x_.cache_disk_free + std::max(0.0, x_.cache_disk_used), limit = size("prompt-cache-disk", room);
            standard("prompt-cache-disk", json_of(std::floor(std::min(5.0, room / 20) * 10) / 10));
            if (limit > 0 && room - limit < 5) say("prompt-cache-disk", Say::Harm, "Leaves " + gb(std::max(0.0, room - limit)) + (x_.cache_disk.empty() ? " on its disk." : " on " + x_.cache_disk + "."));
        }
        if (x_.cache_disk_used >= 0.05) say("prompt-cache-disk", Say::Fact, gb(x_.cache_disk_used) + " in use.", "[" + JsonObject()("what", "call")("text", "Clear")("path", "/v1/prompt_cache/clear")("body", Raw{"{\"drive\":true}"}).str() + "]");
        const auto off = [&](const char* key) { const Json& v = set(key); return v.type == Json::Num && std::strtod(v.s.c_str(), nullptr) == 0; };
        const double context = num("max-seq");
        if (off("prompt-cache-ram")) mute({"prompt-cache-ram-min-tokens"}, "No effect while the prompt cache in RAM is off.");
        else if (context > 0 && num("prompt-cache-ram-min-tokens") >= context) mute({"prompt-cache-ram"}, "Keeps nothing: its shortest conversation is longer than the context.");
        if (off("prompt-cache-disk")) mute({"prompt-cache-min-tokens", "prompt-cache-dir"}, "No effect while the prompt cache on disk is off.");
        else if (context > 0 && num("prompt-cache-min-tokens") >= context) mute({"prompt-cache-disk"}, "Keeps nothing: its shortest conversation is longer than the context.");
    }

    // ---- the rest ----
    void loading() {
        for (const char* const key : {"load-at-start", "autostart-load"}) {
            const auto it = r_.find(key);
            if (it == r_.end() || !x_.levels_known) continue;
            for (const Facts::Level& l : x_.levels) it->second.choices.push_back({l.id, l.title, "", l.off});
            std::string is = asked_level(str(key)).level;
            if (is == "nothing" || is == "last") continue;
            if (const std::string id = x_.level_id ? x_.level_id(is) : std::string(); !id.empty()) is = id;                              // a name from the command line
            const auto level = std::find_if(x_.levels.begin(), x_.levels.end(), [&](const Facts::Level& l) { return l.id == is; });
            if (level == x_.levels.end()) say(key, Say::Failed, "This model is not on this computer. Nothing is loaded at the start.", use_auto(key));
            else if (!level->off.empty()) say(key, Say::Failed, level->off + " Nothing is loaded at the start.");
        }
        if (!on("load-on-request")) {
            mute({"requests-change-model", "longest-wait"}, "No effect while Load on request is off.");
            if (num("unload-after") > 0) say("unload-after", Say::Fact, "Requests are then refused until you load a model.");
        }
    }

    void program() {
        if (num("max-payload-mib") >= 1024) say("max-payload-mib", Say::Harm, "A request is held in RAM as a whole: a client could fill it.");
        if (is_set("embd-pooling") && set("embd-pooling").s != option("embd-pooling")->standard.of(f_)) say("embd-pooling", Say::Harm, "Vectors of the two kinds do not go together. After a change a collection has to be computed anew.");
        if (is_set("image-dir")) say("image-dir", Say::Harm, "Whoever reaches this server can have every image, video and document in them read out.");
        if (const Json& hosts = set("image-url-host"); std::any_of(hosts.a.begin(), hosts.a.end(), [](const Json& h) { return h.s == "*"; }))
            say("image-url-host", Say::Harm, "Whoever reaches this server can make it load any address, also of your own network.");
        if (!on("awake-replies") && !on("awake-downloads")) mute({"awake-battery"}, "No effect: nothing keeps the computer awake.");
        r_["awake-battery"].absent = x_.battery && !*x_.battery;
        for (const auto& [key, folder] : x_.folders)
            if (const auto it = r_.find(key); it != r_.end()) it->second.standard_text = folder;
    }

    void studio() {
        for (const Option& o : options())
            if (o.scope == Scope::Studio && o.has(f_)) r_[o.key].absent = !x_.studio;
        if (!on("autostart")) mute({"autostart-show", "autostart-load"}, "No effect while Start with Windows is off.");
        if (str("on-game") == "nothing") mute({"game-reload", "game-downloads"}, "No effect while games do nothing.");
        if (!is_set("shortcut")) mute({"shortcut-sound", "notify-shortcut"}, "No effect without a shortcut.");
    }

    const Family f_;
    const Values& v_;
    const Facts& x_;
    std::map<std::string, Judged> r_;
};

}  // namespace

std::map<std::string, Judged> judge(Family f, const Values& v, const Facts& facts) { return Judge(f, v, facts).all(); }

Recommended recommended(Family f, bool reasons, const Json& generation_config) {
    Recommended r;
    if (f == Muse) r.top_k = 64;
    if (generation_config.type == Json::Str && generation_config.s == "none") r.temp = 0;
    else if (f == Qwen && !reasons) r.temp = 0.7, r.top_p = 0.8, r.presence = 1.5, r.why = "because reasoning is off";       // the makers' two sets for this model
    return r;
}

double kv_bytes_per_token(Family f, const std::string& kv) {
    KvForms t;
    if (!parse_kv_forms(kv, t)) return 0;
    const int unit = kv_unit_bytes(t.k) + kv_unit_bytes(t.v);
    // Qwen 4 35B: ten layers keep two units of keys and of values for a token, and 128 bytes to find them again; Muse Glimmer: thirteen layers one of each, their sides rounded up to 16 bytes together
    return f == Qwen ? 10.0 * (2 * unit + 128) : 13.0 * (2 * kv_half_bytes(t.k) + 2 * kv_half_bytes(t.v)) + (13 * (kv_side_bytes(t.k) + kv_side_bytes(t.v)) + 15) / 16 * 16;
}

std::string value_text(const Option& o, Family f, const Json& v, const Facts& facts) {
    if (v.type == Json::Str && std::string_view(o.key) == "gpu") {
        const size_t comma = v.s.find(',');
        const auto name = [&](const std::string& n) { return gpu_name(static_cast<size_t>(std::atoi(n.c_str())), facts); };
        return comma == std::string::npos ? name(v.s) : name(v.s.substr(0, comma)) + " and " + name(v.s.substr(comma + 1));
    }
    if (v.type == Json::Str && o.kind == Kind::Level) {
        AskedLevel asked = asked_level(v.s);
        if (const std::string id = facts.level_id ? facts.level_id(asked.level) : std::string(); !id.empty()) asked.level = id;
        std::string title = value_text(o, f, json_of(asked.level));
        for (const Facts::Level& l : facts.levels) if (l.id == asked.level) title = l.title;
        return title + (asked.preset.empty() ? "" : " with " + asked.preset);
    }
    return value_text(o, f, v);
}

bool auto_value(const std::string& key, Family f, const Json& told, Json& value) {
    const Option* const o = option(key);
    if (!o || !o->has(f) || told.type == Json::Null) return false;
    std::string none;
    const bool word = told.type == Json::Bool && o->kind != Kind::Switch;
    return take_value(*o, f, word ? json_of(std::string(told.b ? "on" : "off")) : told, value, none) && value.type != Json::Null;
}

int gpus_chosen(const Json& gpu, const Facts& facts) {
    if (gpu.type == Json::Str) return gpu.s.find(',') != std::string::npos ? 2 : 1;
    return facts.gpus_known ? static_cast<int>(std::min<size_t>(2, facts.gpus.size())) : 1;
}

}  // namespace bfuzed::config
