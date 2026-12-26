#include "server/settings_module.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <utility>

#include "memory/memory_now.hpp"
#include "platform/helper.hpp"
#include "product.hpp"
#include "server/model_names.hpp"
#include "server/settings_facts.hpp"
#include "util/console.hpp"
#include "util/folders.hpp"

namespace bfuzed {
using config::Facts;
using config::Family;
using config::UserSettings;

namespace {
constexpr double kGB = 1073741824.0;
constexpr double kFresh = 3.0, kDiskFresh = 30.0, kPlanFresh = 20.0;                               // seconds: what was found out is not asked for again so soon

Family family_of_level(const std::string& level) { return config::family_of(std::string_view(level).substr(0, level.find('/'))); }

// "qwen4-35b/BFuzed6.59": 6.59
double bits_of(const std::string& level) {
    const size_t at = level.find_first_of("0123456789", level.find('/') == std::string::npos ? level.size() : level.find('/'));
    return at == std::string::npos ? 0 : std::strtod(level.c_str() + at, nullptr);
}

// Which setting asks for too much, and the nearest value that works.
Facts::Trouble trouble_of(const StartPlan& p) {
    Facts::Trouble t{p.by.empty() ? p.of == "ram" ? "ram-reserve" : "vram" : p.by, p.why, {}, p.by.empty()};
    if (p.by == "max-seq" && p.longest >= 1024) {
        double works = std::floor(p.longest / 1024) * 1024;
        for (double step = 1048576; step >= 8192; step /= 2)
            if (step <= p.longest) { works = step; break; }
        t.works = config::json_of(works);
    } else if (p.by == "vram" && p.vram_least > 0) {
        t.works = config::json_of(std::ceil(p.vram_least / kGB * 10) / 10);
    } else if (p.by == "ram" && p.ram_most > 0) {
        t.works = config::json_of(std::floor(p.ram_most / kGB * 10) / 10);
    }
    return t;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// A backup
// ---------------------------------------------------------------------------------------------------------------------

class SettingsModule::Part : public BackupPart {
public:
    enum class Of { Settings, Presets, Studio };
    Part(UserSettings& s, Of of) : s_(s), of_(of) {}
    std::string key() const override { return of_ == Of::Settings ? "settings" : of_ == Of::Presets ? "presets" : "studio"; }
    std::string title() const override { return of_ == Of::Settings ? "Settings" : of_ == Of::Presets ? "Presets" : "BFuzed Studio"; }
    int version() const override { return 1; }
    Json give() const override { return of_ == Of::Presets ? s_.give_presets() : s_.give(of_ == Of::Studio); }
    Fit fit(const Json& data, int) const override {
        Fit f;
        std::vector<UserSettings::Difference> all;
        if (!(of_ == Of::Presets ? s_.preset_differences(data, all, f.notes, f.err) : s_.differences(of_ == Of::Studio, data, all, f.notes, f.err))) return f;
        for (UserSettings::Difference& d : all) f.changes.push_back({std::move(d.what), std::move(d.now), std::move(d.then)});
        std::error_code ec;
        for (const auto& [what, path] : s_.paths_in(data))
            if (!std::filesystem::exists(reinterpret_cast<const char8_t*>(path.c_str()), ec)) f.missing.push_back({what, path});
        return f;
    }
    bool take(const Json& data, int, std::string& err) override { return of_ == Of::Presets ? s_.take_presets(data, err) : s_.take(of_ == Of::Studio, data, err); }

private:
    UserSettings& s_;
    const Of of_;
};

std::vector<BackupPart*> SettingsModule::backup() {
    std::vector<BackupPart*> all;
    for (const auto& p : parts_) all.push_back(p.get());
    return all;
}

// ---------------------------------------------------------------------------------------------------------------------
// Beginning and end
// ---------------------------------------------------------------------------------------------------------------------

SettingsModule::SettingsModule(Board& board, Timers& timers, Notes& notes, Options opt) : board_(board), timers_(timers), notes_(notes), opt_(std::move(opt)), plans_(opt_.engine) {
    UserSettings::Around around;
    around.facts = [this](Family f) { return facts(f); };
    around.load_seconds = [this](Family f) {
        std::string level;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            level = running_;
        }
        if (level.empty() && last) level = last();
        return load_seconds && family_of_level(level) == f ? load_seconds(level) : 0.0;
    };
    around.now = wall_now;
    around.changed = [this](bool live) { changed(live); };
    around.last = [this] { return last ? family_of_level(last()) : config::Qwen; };
    around.level_id = [this](const std::string& name) { return level_id ? level_id(name) : std::string(); };
    values_ = std::make_unique<UserSettings>(opt_.folder, std::move(around));
    values_->open(said_);
    values_->words_of_this_run(UserSettings::From::File, config::Both, opt_.file.shared, said_);
    for (const auto& [f, words] : opt_.file.models) values_->words_of_this_run(UserSettings::From::File, f, words, said_);
    values_->words_of_this_run(UserSettings::From::Line, config::Both, opt_.words, said_);
    // presets first: the settings name one of them
    for (const Part::Of of : {Part::Of::Presets, Part::Of::Settings, Part::Of::Studio}) parts_.push_back(std::make_unique<Part>(*values_, of));
    board_.on_wanted("settings", [this](const std::string&, bool wanted) { if (wanted) touched(); });
}

SettingsModule::~SettingsModule() { stop(); }

void SettingsModule::start() {
    int n = 0;
    for (const std::string& text : said_) {
        console::detail("%s\n", console::reason(text));
        Note note;
        note.rank = Note::Rank::News;
        note.kind = "settings";
        note.text = text;
        note.keys = {{Note::Key::Go, "Settings", "#settings", {}}};
        note.can_hide = true;
        notes_.put("settings:" + std::to_string(++n), note);
    }
    console::set_verbose(values_->on("verbose"));
    // a preset that belongs to the model of the start
    const config::AskedLevel asked = config::asked_level(values_->text("load-at-start"));
    if (!asked.preset.empty() && values_->has_preset(asked.preset)) {
        Json body;
        body.type = Json::Obj;
        body.o = {{"name", config::json_of(asked.preset)}, {"model", config::json_of(asked.level)}};
        std::string answer;
        UserSettings::Refused no;
        if (!values_->preset_call("apply", body, answer, no)) console::warn("The preset %s could not be used: %s\n", asked.preset.c_str(), console::reason(no.message));
    }
    put();
}

void SettingsModule::stop() {
    const std::lock_guard<std::mutex> lock(mu_);
    over_ = true;
    timers_.cancel(later_), timers_.cancel(again_);
}

// ---------------------------------------------------------------------------------------------------------------------
// What the rules have to know
// ---------------------------------------------------------------------------------------------------------------------

Facts SettingsModule::facts(Family f) const {
    Facts x;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const double now = rule_now();
        if (now - looked_ > kFresh) {
            looked_ = now;
            Facts& c = of_computer_;
            if (const auto given = cards ? cards() : std::nullopt) c.gpus = *given, c.gpus_known = true;
            else c.gpus.clear(), c.gpus_known = false;
            c.ram_total = static_cast<double>(host_total_now()) / kGB;
            c.ram_free = static_cast<double>(host_available_now()) / kGB;
            c.studio = opt_.studio;
#ifndef _WIN32
            c.windows = false;
#endif
            c.folders = {{"prompt-cache-dir", folders::user_data("cache/prompts")}, {"lora-cache-dir", folders::user_data("cache/lora")}, {"logs-dir", folders::user_data("logs")}};
        }
        x = of_computer_;
    }
    x.levels_known = static_cast<bool>(levels);
    if (levels) for (const Level& l : levels()) x.levels.push_back({l.id, l.title(), l.ready ? "" : l.problem});
    x.level = bits_of(level_for(f));
    if (draft_model) x.draft_model = draft_model(config::family_id(f));
    if (has_battery) x.battery = has_battery();
    x.level_id = level_id;

    // what is found in folders that can be chosen
    const std::string ffmpeg = values_->chosen("ffmpeg-dir", f), pdfium = values_->chosen("pdfium-dir", f), cache = values_->chosen("prompt-cache-dir", f);
    const std::lock_guard<std::mutex> lock(mu_);
    const double now = rule_now();
    Found& c = found_[f];
    if (now - c.at > kDiskFresh || c.ffmpeg_dir != ffmpeg || c.pdfium_dir != pdfium || c.cache_dir != cache) {
        c.at = now, c.ffmpeg_dir = ffmpeg, c.pdfium_dir = pdfium, c.cache_dir = cache;
        c.ffmpeg = ffmpeg_release(ffmpeg);
        c.pdfium = pdfium_there(pdfium);
        c.disk = disk_room(cache.empty() ? x.folders["prompt-cache-dir"] : cache);
    }
    x.ffmpeg = c.ffmpeg, x.pdfium = c.pdfium;
    x.cache_disk = c.disk.drive, x.cache_disk_free = c.disk.free, x.cache_disk_used = c.disk.used;
    if (f == config::Qwen) {
        for (const auto& [path, why] : adapters_.wrong) x.adapters[path] = why;
        x.lora_copy = adapters_.copy, x.lora_unused = adapters_.unused;
    }

    // what the engine has said of a start as the settings are
    if (const auto p = planned_.find(f); p != planned_.end() && p->second.plan.known) {
        const StartPlan& plan = p->second.plan;
        for (const auto& [key, v] : plan.autos.o)             // a value that was given is not Auto
            if (Json known; config::values_given(p->second.words, config::option(key) ? config::option(key)->flag() : "--" + key).empty() && config::auto_value(key, f, v, known)) x.autos[key] = known;
        if (!plan.fits && !plan.why.empty()) x.trouble = trouble_of(plan);
    }
    return x;
}

// ---------------------------------------------------------------------------------------------------------------------
// The topics
// ---------------------------------------------------------------------------------------------------------------------

void SettingsModule::put() {
    const std::lock_guard<std::mutex> lock(put_mu_);
    const Family shown = values_->shown();
    for (const Family f : {config::Qwen, config::Muse}) {
        const std::string text = values_->topic(f);
        board_.put(std::string("settings:") + config::family_id(f), text);
        if (f == shown) board_.put("settings", text);
    }
}

void SettingsModule::touched() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        looked_ = -1e9;
        for (auto& [f, c] : found_) c.at = -1e9;
        if (over_ || later_) return;
        later_ = timers_.after(0.05, [this] {                 // several things come at once: one picture for all of them
            {
                const std::lock_guard<std::mutex> l(mu_);
                later_ = 0;
                if (over_) return;
            }
            put();
            plan();
        });
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------------------------------------------------

SettingsModule::Words SettingsModule::words_of(const std::string& level) const {
    Words w;
    const Family f = family_of_level(level);
    if (f == config::Both) return w;
    if (const auto no = values_->obstacle(f)) w.err = no->text, w.keys = no->keys;
    w.words = values_->engine_words(f);
    // whatever it keeps lies with everything else of the user, not beside the program, which an update replaces
    const auto usual = [&](const char* flag, const char* folder) { if (config::values_given(w.words, flag).empty()) w.words.insert(w.words.end(), {flag, folders::user_data(folder)}); };
    usual("--prompt-cache-dir", "cache/prompts"), usual("--logs-dir", "logs");
    if (!config::values_given(w.words, "--lora").empty()) usual("--lora-cache-dir", "cache/lora");
    w.preset = values_->preset(f);
    w.modified = values_->modified(f);
    return w;
}

void SettingsModule::add_to(const std::string& level, Levels::Start& s) const {
    const Words w = words_of(level);
    s.words.insert(s.words.end(), w.words.begin(), w.words.end());
    s.preset = w.preset, s.modified = w.modified;
    if (s.err.empty()) s.err = w.err;
}

std::string SettingsModule::running() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return running_;
}

std::string SettingsModule::level_for(Family f) const {
    if (const std::string r = running(); family_of_level(r) == f) return r;
    if (last)
        if (const std::string l = last(); family_of_level(l) == f) return l;
    if (levels)
        for (const Level& l : levels())                       // the one loaded last stands first
            if (l.ready && config::family_of(std::string_view(l.family)) == f) return l.id;
    return {};
}

void SettingsModule::engine_starts(const std::string& level) {
    const Family f = family_of_level(level);
    if (f == config::Both) return;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (running_ == level) return;                        // said again
        running_ = level, ready_ = false;
    }
    std::vector<std::string> words = values_->engine_words(f);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        started_ = std::move(words), now_.reset();
    }
    values_->engine_starts(f);
    touched();
}

void SettingsModule::engine_says(const Json& report) {
    const Json* const loaded = report.get("loaded");
    if (!loaded) return;
    Json autos;
    if (const Json* told = loaded->get("auto"); told && told->type == Json::Obj) autos = *told;
    autos.type = Json::Obj;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [option, name] : {std::pair("max-seq", "context"), std::pair("parallel", "parallel")})                // what it runs with, where nobody has named it
            if (const Json* v = loaded->get(name); v && v->type == Json::Num && !autos.get(option) && config::values_given(started_, std::string("--") + option).empty()) autos.o.emplace_back(option, *v);
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        ready_ = true;
    }
    values_->engine_ready(autos);
    tell_engine();                                            // what was changed while it was loading
    touched();
}

void SettingsModule::engine_ended() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (running_.empty()) return;                         // said again
        running_.clear(), ready_ = false;
    }
    values_->engine_ended();
    touched();
}

void SettingsModule::tell_engine() {
    const std::lock_guard<std::mutex> one(tell_mu_);          // two changes at once: the words of the second are made after those of the first are there
    Family f = config::Both;
    std::string level;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (ready_) f = family_of_level(running_), level = running_;
    }
    if (f == config::Both || !engine) return;
    std::vector<std::string> words = values_->engine_words(f);
    if (name_it) name_it(level, words);
    if (!engine("/v1/settings", JsonObject()("words", words).str())) console::detail("The engine did not take over the changed settings.\n");
}

Keeper::Rules SettingsModule::rules() const {
    Keeper::Rules r;
    std::string start = config::asked_level(values_->text("load-at-start")).level;
    if (start != "nothing" && start != "last" && level_id)
        if (const std::string id = level_id(start); !id.empty()) start = id;
    r.at_start = start == "nothing" ? "" : start;
    r.load_on_request = values_->on("load-on-request");
    r.may_change = values_->on("requests-change-model");
    const double after = values_->number("unload-after", config::Qwen, 3600);
    if (after == 0) r.unload_after.reset();
    else r.unload_after = after <= 10 ? 0.0 : after;
    r.longest_wait = values_->number("longest-wait", config::Qwen, 600);
    return r;
}

bool SettingsModule::set(const std::string& key, const Json& value) {
    Json body, set;
    body.type = set.type = Json::Obj;
    set.o = {{key, value}};
    body.o = {{"set", set}};
    std::string json;
    UserSettings::Refused no;
    return values_->change(body, json, no);
}

void SettingsModule::changed(bool live) {
    console::set_verbose(values_->on("verbose"));
    forget_plans();
    if (live) tell_engine();
    for (const auto& f : hearers_) f();
    put();
    plan();
}

// ---------------------------------------------------------------------------------------------------------------------
// What a start would take
// ---------------------------------------------------------------------------------------------------------------------

void SettingsModule::plan() {
    if (opt_.engine.empty() || !files || !(board_.wanted("settings") || !values_->waiting().empty())) return;            // nobody looks
    plans_.later([this] { look_at_plan(); });
}

// Somebody had a reason to ask (a card that is free by now), and got what was known: when that is no longer young it is asked once more.
void SettingsModule::plan_again(double seconds) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_ || again_) return;
    again_ = timers_.after(seconds + 0.1, [this] {
        {
            const std::lock_guard<std::mutex> l(mu_);
            again_ = 0;
            if (over_) return;
        }
        plan();
    });
}

void SettingsModule::forget_plans() {
    for (const Family f : {config::Qwen, config::Muse}) {
        const std::vector<std::string> words = values_->engine_words(f);
        const std::lock_guard<std::mutex> lock(mu_);
        if (const auto p = planned_.find(f); p != planned_.end() && p->second.words != words) planned_.erase(p);
    }
}

void SettingsModule::look_at_plan() {
    const Family f = values_->shown();
    const std::string level = level_for(f);
    if (level.empty()) return;
    const std::vector<std::string> base = files(level), words = values_->engine_words(f);
    if (base.empty()) return;
    const auto all = [&](const std::vector<std::string>& w) { std::vector<std::string> s = base; s.insert(s.end(), w.begin(), w.end()); return s; };
    const long long pid = engine_pid ? engine_pid() : 0;
    Planned p{words, {}, rule_now()};
    std::optional<StartPlan> now;
    std::vector<std::string> started;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const Planned& was = planned_[f];
        if (was.plan.known && was.words == words && p.at - was.at < kPlanFresh) p = was;
        now = now_, started = started_;
    }
    if (!p.plan.known) p.plan = plans_.ask(all(words), pid);
    else plan_again(p.at + kPlanFresh - rule_now());
    if (f == config::Qwen) look_at_adapters(base, words);
    const bool waits = !values_->waiting().empty();
    if (waits && !now) now = started == words ? p.plan : plans_.ask(all(started), pid);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        planned_[f] = p;
        if (waits && started == started_) now_ = now;
    }
    const auto of = [](const StartPlan& s) { return config::Plan{s.vram, s.ram, s.text(), s.fits ? "" : s.why, s.by, {}}; };
    values_->planned(waits && p.plan.known ? std::optional(of(p.plan)) : std::nullopt, waits && now && now->known ? std::optional(of(*now)) : std::nullopt);
    put();
}

// ---------------------------------------------------------------------------------------------------------------------
// The calls
// ---------------------------------------------------------------------------------------------------------------------

void SettingsModule::answer(Asked& a, bool ok, const std::string& json, const UserSettings::Refused& no) {
    if (ok) a.reply(json);
    else a.refuse(no.status, no.code, no.message, no.key);
}

std::vector<Route> SettingsModule::routes() {
    std::vector<Route> r = {
        {"GET", "/v1/settings", Right::Manage, [this](Asked& a) { get(a); }},
        {"POST", "/v1/settings", Right::Manage, [this](Asked& a) { change(a); }},
        {"GET", "/v1/command", Right::Manage, [this](Asked& a) { command(a); }},
        {"POST", "/v1/lora/copies/delete", Right::Manage, [this](Asked& a) { delete_copies(a); }},
        {"POST", "/v1/pins", Right::Manage, [this](Asked& a) {
            std::string json;
            UserSettings::Refused no;
            const bool ok = values_->pin(a.body, json, no);
            answer(a, ok, json, no);
        }},
        {"GET", "/v1/presets/export", Right::Manage, [this](Asked& a) {
            const std::string name = a.param("name");
            std::string text, file;
            if (!values_->preset_text(name, text)) return a.refuse(404, "preset_not_found", "There is no preset '" + name + "'.", "name");
            for (const char c : name) file += static_cast<unsigned char>(c) < 128 && std::isalnum(static_cast<unsigned char>(c)) ? c : '-';
            a.send(200, "application/json", text, "Content-Disposition: attachment; filename=\"BFuzed-preset-" + file + ".json\"\r\n");
        }},
    };
    for (const char* what : {"save", "apply", "revert", "rename", "copy", "delete", "import"})
        r.push_back({"POST", std::string("/v1/presets/") + what, Right::Manage, [this, what](Asked& a) { preset(a, what); }});
    return r;
}

std::string SettingsModule::model_of(const std::string& name) const {
    if (name.empty() || family_of_level(name) != config::Both) return name;
    if (const std::string id = id_of ? id_of(name) : std::string(); !id.empty()) return id;
    for (const Family f : {config::Qwen, config::Muse})       // "muse1.5-30b", also while none of its levels is here
        if (names::plain(name) == names::plain(names::of_model(config::family_id(f), ""))) return config::family_id(f);
    return name;
}

void SettingsModule::name_by_id(Json& body) const {
    for (auto& [key, v] : body.o)
        if (key == "model" && v.is_str()) v.s = model_of(v.s);
}

void SettingsModule::get(Asked& a) {
    const std::string model = model_of(a.param("model"));
    const Family f = model.empty() ? values_->shown() : family_of_level(model);
    if (f == config::Both) return a.refuse(404, "model_not_found", "There is no model '" + model + "'.", "model");
    a.reply(values_->topic(f));
}

void SettingsModule::change(Asked& a) {
    std::string json;
    UserSettings::Refused no;
    std::vector<std::string> words;
    name_by_id(a.body);
    const bool ok = values_->change(a.body, json, no, &words);
    if (ok && !words.empty() && !opt_.engine.empty() && files) {                     // a try: with what it would take
        const std::string model = a.text("model"), level = model.find('/') != std::string::npos ? model : level_for(model.empty() ? values_->shown() : family_of_level(model));
        std::vector<std::string> all = level.empty() ? std::vector<std::string>() : files(level);
        if (!all.empty()) {
            all.insert(all.end(), words.begin(), words.end());
            const StartPlan p = plans_.ask(all, engine_pid ? engine_pid() : 0);
            if (p.known) json.insert(json.size() - 1, ",\"plan\":" + JsonObject()("vram", p.vram, 0)("ram", p.ram, 0)("text", text_or_null(p.fits ? p.text() : p.why))("fits", p.fits).str());
        }
    }
    answer(a, ok, json, no);
}

void SettingsModule::preset(Asked& a, const std::string& what) {
    std::string json;
    UserSettings::Refused no;
    name_by_id(a.body);
    const bool ok = values_->preset_call(what, a.body, json, no);
    answer(a, ok, json, no);
}

void SettingsModule::command(Asked& a) {
    std::string shell = a.param("shell");
    const std::string all = a.param("all"), model = model_of(a.param("model"));
    if (shell.empty()) shell = "sh";
    if (shell != "powershell" && shell != "cmd" && shell != "sh") return a.refuse(400, "invalid_value", "powershell, cmd or sh.", "shell");
    const Family f = model.empty() ? values_->shown() : family_of_level(model);
    if (f == config::Both) return a.refuse(404, "model_not_found", "There is no model '" + model + "'.", "model");
    std::string name;
    const std::string level = level_for(f);
    if (levels) for (const Level& l : levels()) if (l.id == level) name = l.title();
    a.reply(JsonObject()("text", values_->command(f, shell, all == "1" || all == "true", name, not_settings())));
}

std::vector<std::string> SettingsModule::not_settings() const {
    static constexpr const char* kThese[] = {"port", "host", "home", "models-dir", "cors-origin", "manage", "api-key-local", "web", "ple", "tokenizer", "dflash-path"};
    std::vector<std::string> w;
    for (const char* key : kThese)
        if (const config::Option* o = config::option(key))
            if (std::vector<std::string> all = config::values_given(opt_.words, o->flag()); true) {
                if (all.empty()) all = config::values_given(opt_.file.shared, o->flag());
                for (const std::string& v : all) w.insert(w.end(), {o->flag(), v});
            }
    return w;
}

std::string SettingsModule::copies_folder() const {
    const std::string own = values_->chosen("lora-cache-dir", config::Qwen);
    return own.empty() ? folders::user_data("cache/lora") : own;
}

namespace {
// The merged copies in this folder, by the names that the engine gives them: "<model>.lora-<16 letters>.bfuzed".
std::vector<std::filesystem::path> copies_in(const std::string& folder) {
    std::vector<std::filesystem::path> all;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(reinterpret_cast<const char8_t*>(folder.c_str()), ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        const size_t at = name.rfind(".lora-");
        std::error_code one;
        if (at == std::string::npos || name.size() < at + 29 || name.compare(at + 22, 7, ".bfuzed") != 0 || name.find_first_not_of("0123456789abcdef", at + 6) != at + 22) continue;
        if ((name.size() == at + 29 || name.compare(at + 29, std::string::npos, ".tmp") == 0) && it->is_regular_file(one)) all.push_back(it->path());                 // .tmp: one that a stopped start has left
    }
    return all;
}

}  // namespace

void SettingsModule::look_at_adapters(const std::vector<std::string>& files, const std::vector<std::string>& words) {
    const std::vector<std::string> model = config::values_given(files, "--model"), specs = config::values_given(words, "--lora");
    const std::string folder = copies_folder();
    std::string of = folder + (model.empty() ? "" : model[0]);
    for (const std::string& s : specs) of += "\n" + s;
    Adapters now;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        now = adapters_;
    }
    if (now.of != of) {
        now = Adapters();
        now.of = of;
        if (!specs.empty() && !model.empty()) {
            std::vector<std::string> ask = {"--check-lora", "--model", model[0], "--lora-cache-dir", folder};
            for (const std::string& s : specs) ask.insert(ask.end(), {"--lora", s});
            Json said;
            std::string none;
            if (const std::optional<std::string> text = ask_helper(opt_.engine, ask, 60.0); text && json_parse(text->substr(0, text->find_first_of("\r\n")), said, none) && said.get("adapters")) {
                for (const Json& one : said.get("adapters")->a) {
                    const Json *path = one.get("path"), *why = one.get("why");
                    if (path) now.wrong[path->s] = why && why->type == Json::Str ? why->s : "";
                }
                if (const Json* copy = said.get("copy"); copy && copy->type == Json::Obj) {
                    config::Facts::MergedCopy c;
                    c.bytes = std::strtod(copy->get("bytes")->s.c_str(), nullptr), c.there = copy->get("there")->b;
                    const DiskRoom room = disk_room(folder);
                    c.free = room.free < 0 ? -1 : room.free * kGB, c.drive = room.drive;
                    now.copy = c, now.copy_file = copy->get("path")->s;
                }
            }
        }
    }
    now.unused = 0;
    std::error_code ec;
    for (const std::filesystem::path& p : copies_in(folder))
        if (!in_use(p) && !std::filesystem::equivalent(p, reinterpret_cast<const char8_t*>(now.copy_file.c_str()), ec)) now.unused += static_cast<double>(std::filesystem::file_size(p, ec));
    const std::lock_guard<std::mutex> lock(mu_);
    adapters_ = std::move(now);
}

bool SettingsModule::in_use(const std::filesystem::path& copy) const {
    if (running().empty()) return false;
    const std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    return !config::values_given(started_, "--lora").empty() && std::filesystem::last_write_time(copy, ec) > std::filesystem::file_time_type::clock::now() - std::chrono::hours(1);
}

void SettingsModule::delete_copies(Asked& a) {
    std::string keep;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        keep = adapters_.copy_file;
    }
    double bytes = 0;
    int files = 0;
    for (const std::filesystem::path& p : copies_in(copies_folder())) {
        std::error_code ec, gone;
        if (in_use(p) || std::filesystem::equivalent(p, reinterpret_cast<const char8_t*>(keep.c_str()), ec)) continue;
        const double size = static_cast<double>(std::filesystem::file_size(p, ec));
        if (!std::filesystem::remove(p, gone)) continue;                                                 // (one that is open stays)
        bytes += size, ++files;
        for (const char* beside : {".f16sum", ".f16sum.ok"}) std::filesystem::remove(std::filesystem::path(p) += beside, gone);
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        adapters_.unused = std::max(0.0, adapters_.unused - bytes);
    }
    put();
    a.reply(JsonObject()("bytes", bytes, 0)("files", files));
}

LoadHelp SettingsModule::help(const std::string& level, const std::string& message) const {
    LoadTrouble t;
    t.message = message, t.id = level, t.level = level.substr(std::min(level.size(), level.find('/') + 1));
    const Family f = family_of_level(level);
    for (const char* key : {"max-seq", "kv", "parallel", "vram", "ram", "ram-reserve"})
        if (const config::Option* o = config::option(key); f != config::Both && o->has(f) && !values_->by(f, key).empty()) t.custom.push_back(key);
    if (holder) t.holder = holder();
    double best = 0;
    if (levels)
        for (const Level& l : levels())
            if (const double bits = bits_of(l.id); l.ready && family_of_level(l.id) == f && bits < bits_of(level) && bits > best) best = bits, t.smaller = l.id, t.smaller_name = l.level;
    return load_help(t);
}

bool SettingsModule::with_load(Asked& a, const std::string& level) {
    const std::string name = a.text("preset");
    const Json* const set = a.body.get("set");
    const auto body = [&](const char* key, const Json& v) {
        Json j;
        j.type = Json::Obj;
        j.o = {{"model", config::json_of(model_of(level))}, {key, v}};
        return j;
    };
    std::string json;
    UserSettings::Refused no;
    if (!name.empty() && !values_->preset_call("apply", body("name", config::json_of(name)), json, no)) return a.refuse(no.status, no.code, no.message, no.key), false;
    if (set && !values_->change(body("set", *set), json, no)) return a.refuse(no.status, no.code, no.message, no.key), false;
    return true;
}

}  // namespace bfuzed
