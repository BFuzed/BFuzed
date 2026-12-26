#include "config/user_settings.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <set>

#include "config/config_file.hpp"
#include "util/folders.hpp"
#include "util/json_out.hpp"
#include "util/user_folder.hpp"
#include "util/whole_file.hpp"

namespace bfuzed::config {
namespace fs = std::filesystem;

namespace {
// a value at the beginning of a sentence: "from 3 tokens" there is "From 3 tokens"
std::string begins(std::string s) {
    if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 'a' + 'A');
    return s;
}

constexpr int kVersion = 2;                                   // of settings.json (1: bfuzed_settings.json beside the program)
constexpr const char* kSettings = "settings.json";
constexpr const char* kPresets = "presets.json";
constexpr const char* kStudio = "studio.json";

const char* section_of(Scope s) { return s == Scope::Computer ? "computer" : s == Scope::Program ? "program" : "studio"; }

bool same(const Json& a, const Json& b) { return a.type == b.type && (a.type == Json::Null || json_dumps(a) == json_dumps(b)); }

Json object() { Json j; j.type = Json::Obj; return j; }

void put(Json& to, const std::string& key, Json value) {
    if (to.type != Json::Obj) to = object();
    for (auto& [k, v] : to.o)
        if (k == key) { v = std::move(value); return; }
    to.o.emplace_back(key, std::move(value));
}

Json as_json(const Values& v) {
    Json j = object();
    for (const auto& [key, value] : v) j.o.emplace_back(key, value);
    return j;
}

// "Top-k" in the middle of a sentence: "top-k"; "XTC probability" and "KV cache type" stay.
std::string inside(std::string title) {
    if (title.size() > 1 && std::islower(static_cast<unsigned char>(title[1]))) title[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(title[0])));
    return title;
}

const char* kLists[] = {"typical", "tfs", "top-a", "xtc-probability", "dynatemp-min", "dynatemp-max", "smoothing-factor"};

}  // namespace

std::vector<std::pair<std::string, std::vector<std::string>>> split_options(const std::vector<std::string>& words) {
    std::vector<std::pair<std::string, std::vector<std::string>>> r;
    for (const std::string& w : words) {
        if (r.empty() || option_named(w)) r.push_back({w, {}});
        else r.back().second.push_back(w);
    }
    return r;
}

UserSettings::UserSettings(std::string folder, Around around) : folder_(std::move(folder)), around_(std::move(around)) {
    kept_.rest = kept_.rest_studio = object();
}

// ---------------------------------------------------------------------------------------------------------------------
// Which value counts
// ---------------------------------------------------------------------------------------------------------------------

const Values& UserSettings::own(const Kept& k, const Option& o, Family f) const {
    static const Values none;
    if (o.scope != Scope::Model) return k.shared;
    const auto it = k.models.find(f);
    return it == k.models.end() ? none : it->second.own;
}
Values& UserSettings::own(Kept& k, const Option& o, Family f) const { return o.scope != Scope::Model ? k.shared : k.models[f].own; }

UserSettings::Held UserSettings::held(const Kept& k, const Option& o, Family f) const {
    const Values& mine = own(k, o, f);
    const auto it = mine.find(o.key);
    const bool by_hand = it != mine.end(), now = by_hand && k.changed.count({o.scope == Scope::Model ? f : Both, o.key});
    const auto hand = [&] { return Held{it->second, it->second.type == Json::Null ? nullptr : "you"}; };
    if (now) return hand();
    for (const From from : {From::Line, From::File})
        if (const auto run = run_.find(from); run != run_.end())
            if (const auto of = run->second.find(f); of != run->second.end())
                if (const auto v = of->second.find(o.key); v != of->second.end()) return {v->second, from == From::Line ? "command_line" : "file"};
    if (by_hand) return hand();
    if (const auto m = k.models.find(f); m != k.models.end() && !m->second.preset.empty())
        if (const auto p = k.presets.find(m->second.preset); p != k.presets.end())
            if (Json v; means(p->second, o, f, v)) return {v, "preset"};
    return {};
}

Values UserSettings::in_force(const Kept& k, Family f) const {
    Values v;
    for (const Option& o : options())
        if (o.setting() && o.has(f))
            if (Held h = held(k, o, f); h.value.type != Json::Null) v[o.key] = std::move(h.value);
    return v;
}

Json UserSettings::value(const std::string& key, Family f) const {
    const Option* const o = option(key);
    if (!o || !o->setting() || !o->has(f)) return {};
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    const Values v = in_force(kept_, f);
    if (const auto it = v.find(key); it != v.end()) return it->second;
    return judge(f, v, facts)[key].standard;
}
double UserSettings::number(const std::string& key, Family f, double otherwise) const { const Json v = value(key, f); return v.type == Json::Num ? std::strtod(v.s.c_str(), nullptr) : otherwise; }
std::string UserSettings::text(const std::string& key, Family f) const { const Json v = value(key, f); return v.type == Json::Str || v.type == Json::Num ? v.s : ""; }
bool UserSettings::on(const std::string& key, Family f) const { const Json v = value(key, f); return v.type == Json::Bool && v.b; }

Facts UserSettings::facts(Family f) const {
    Facts x = around_.facts ? around_.facts(f) : Facts();
    const std::lock_guard<std::mutex> lock(mu_);
    if (running_ && running_->ready && running_->f == f)
        for (const auto& [key, v] : running_->autos.o)
            if (Json known; auto_value(key, f, v, known)) x.autos[key] = known;
    return x;
}

std::string UserSettings::by(Family f, const std::string& key) const {
    const Option* const o = option(key);
    const std::lock_guard<std::mutex> lock(mu_);
    const Held h = o && o->has(f) ? held(running_ && running_->f == f ? running_->live : kept_, *o, f) : Held();
    return h.from ? h.from : "";
}

std::string UserSettings::chosen(const std::string& key, Family f) const {
    const Option* const o = option(key);
    if (!o || !o->has(f)) return {};
    const std::lock_guard<std::mutex> lock(mu_);
    const Held h = held(kept_, *o, f);
    return h.value.type == Json::Str ? h.value.s : "";
}

std::string UserSettings::preset(Family f) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = kept_.models.find(f);
    return it == kept_.models.end() ? "" : it->second.preset;
}
bool UserSettings::modified(Family f) const {
    const std::lock_guard<std::mutex> lock(mu_);
    return modified(kept_, f);
}
std::vector<std::string> UserSettings::preset_names() const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> all;
    for (const auto& [name, p] : kept_.presets) all.push_back(name);
    return all;
}

bool UserSettings::has_preset(const std::string& name) const {
    const std::lock_guard<std::mutex> lock(mu_);
    return preset_named(name) != nullptr;
}

std::string UserSettings::studio_values() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return json_dumps(section_json(kept_, Scope::Studio, nullptr));
}

Family UserSettings::shown() const {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (running_) return running_->f;
        if (last_ != Both) return last_;
    }
    const Family f = around_.last ? around_.last() : Qwen;
    return f == Both ? Qwen : f;
}

// ---------------------------------------------------------------------------------------------------------------------
// The words of the command line and of a configuration file
// ---------------------------------------------------------------------------------------------------------------------

void UserSettings::words_of_this_run(From from, Family f, const std::vector<std::string>& words, std::vector<std::string>& notes) {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto given = split_options(words);
    for (const Family m : {Qwen, Muse}) {
        if (!(f & m)) continue;
        Values& to = run_[from][m];
        Values set;                                           // --sampling: a set of values that single options win over
        const auto left_out = [&](const std::string& what) {
            const std::string note = what + ": only with " + family_name(m == Qwen ? Muse : Qwen) + ". " + family_name(m) + " starts without it.";
            if (std::find(notes.begin(), notes.end(), note) == notes.end()) notes.push_back(note);
        };
        for (const auto& [flag, values] : given) {
            const Option* o = option_named(flag);
            if (!o) continue;
            const std::string key = o->key, word = values.empty() ? "" : values[0];
            if (key == "sampling") {
                const bool plain = word == "greedy", thinking = word == "thinking";
                set["temp"] = json_of(plain ? 0.0 : thinking ? 1.0 : 0.7);
                if (!plain) set["top-p"] = json_of(thinking ? 0.95 : 0.8), set["top-k"] = json_of(20.0);
                if (!plain && !thinking) set["presence-penalty"] = json_of(1.5);
                continue;
            }
            if (key == "enable-thinking") {
                if (word == "off") to["reasoning-effort"] = json_of(std::string("off"));
                continue;
            }
            if (key == "log-level") to["verbose"] = json_of(word == "debug");                       // (what is shown less is left out by the console)
            if (!o->setting()) continue;
            if (!o->has(m)) {                                 // Qwen's options with Muse only say nothing: --ple stands on the same line for both
                continue;
            }
            Json v;
            if (key == "vision") {                            // one option, two settings
                to["vision"] = json_of(word != "off");
                if (word == "off" || word == "dynamic") continue;
                if (m == Muse) { to.erase("vision"); left_out("--vision " + word); continue; }
                to["vision-by"] = json_of(std::string(word == "cpu" ? "cpu" : word == "0" ? "gpu" : "second"));
                continue;
            }
            if (key == "reasoning-effort" && m == Qwen && word == "medium") { to[key] = json_of(std::string("high")); continue; }          // it has no medium: its High is the makers' usual one
            if (key == "spec" && m == Muse && word == "mtp") { left_out("--spec mtp"); continue; }
            if (!value_from(*o, values, v)) continue;         // (the parser has refused what is none)
            if (key == "parallel" && m == Qwen && v.type == Json::Num && std::strtod(v.s.c_str(), nullptr) > 8) v = json_of(8.0);
            if (key == "kv") {
                Json kept;
                std::string err;
                if (!take_value(*o, m, v, kept, err)) { left_out("--kv " + word); continue; }
                v = kept;
            }
            if (o->kind == Kind::Lines || o->kind == Kind::Files) {                                                                    // repeatable
                Json& all = to[key];
                if (all.type != Json::Arr) all = v;
                else all.a.push_back(v.a[0]);
                continue;
            }
            to[key] = v;                                      // Null: Auto was asked for, whatever the preset says
        }
        for (auto& [key, v] : set)
            if (!to.count(key)) to[key] = v;
    }
}

std::vector<std::string> UserSettings::words(const Kept& k, Family f, bool all, const Facts& facts) const {
    const Values v = in_force(k, f);
    return words_of_values(f, v, judge(f, v, facts), all);
}

std::vector<std::string> words_of_values(Family f, const Values& v, const std::map<std::string, Judged>& judged, bool all) {
    std::vector<std::string> w;
    const auto of = [&](const char* key) { const auto it = v.find(key); return it != v.end() ? it->second : all ? judged.at(key).standard : Json(); };
    for (const Option& o : options()) {
        const std::string_view key = o.key;
        if (!o.setting() || !o.section || o.by_server || !o.has(f) || o.scope > Scope::Program) continue;
        Json value = of(o.key);
        if (value.type == Json::Null) continue;
        if (key == "gpu" && judged.at(o.key).first(Say::Failed)) continue;                           // a card that is gone: Auto for this run
        if (key == "dynamic-vram" && f == Muse) continue;
        std::vector<std::string> one = words_for(o, value);
        if (key == "vision" && value.b && f == Qwen) {
            const Json by = of("vision-by");
            if (by.type == Json::Str && by.s == "cpu") one = {"--vision", "cpu"};
            else if (by.type == Json::Str && by.s == "second" && !judged.at("vision-by").off.count("second")) one = {"--vision", "1"};
        }
        w.insert(w.end(), one.begin(), one.end());
    }
    return w;
}

std::vector<std::string> UserSettings::engine_words(Family f) const {
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    return words(kept_, f, false, facts);
}

const std::string* UserSettings::preset_named(const std::string& name) const {
    static const std::string automatic = "Auto";
    const auto letters = [](const std::string& s) {
        std::string only;
        for (const char c : s)
            if (c != ' ' && c != '-' && c != '_') only += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return only;
    };
    if (const auto p = kept_.presets.find(name); p != kept_.presets.end()) return &p->first;
    for (const auto& [called, p] : kept_.presets)
        if (letters(called) == letters(name)) return &called;
    return letters(name) == letters(automatic) ? &automatic : nullptr;
}

UserSettings::Kept UserSettings::with_preset(Family f, const std::string& preset) const {
    Kept k = kept_;
    Model& m = k.models[f];
    Values own;
    for (const Option& o : options())
        if (o.setting() && o.scope == Scope::Model && o.has(f) && o.reload) own[o.key] = held(kept_, o, f).value;
    m.own = own;
    m.preset = preset == "Auto" ? "" : preset;
    for (const auto& [key, v] : own) k.changed.insert({f, key});
    return k;
}

bool UserSettings::words_with(Family f, const std::string& preset, std::vector<std::string>& to) const {
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    const std::string* const name = preset_named(preset);
    if (name) to = words(with_preset(f, *name), f, false, facts);
    return name != nullptr;
}

std::string UserSettings::by_with(Family f, const std::string& preset, const std::string& key, std::string& name) const {
    const Option* const o = option(key);
    const std::lock_guard<std::mutex> lock(mu_);
    const std::string* const p = preset_named(preset);
    if (!p || !o || !o->has(f)) return {};
    name = *p;
    const Held h = held(o->reload ? kept_ : with_preset(f, *p), *o, f);
    return h.from ? h.from : "";
}

std::optional<UserSettings::Obstacle> UserSettings::obstacle(Family f) const {
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    const Values v = in_force(kept_, f);
    const std::map<std::string, Judged> judged = judge(f, v, facts);
    for (const Option& o : options())
        if (const auto j = judged.find(o.key); j != judged.end() && o.reload && v.count(o.key))
            if (const Say* s = j->second.first(Say::Lock); s && std::string_view(o.key) != "dynamic-vram") return Obstacle{o.key, std::string(o.full ? o.full : o.title) + ": " + s->text, s->keys};
    return std::nullopt;
}

// ---------------------------------------------------------------------------------------------------------------------
// The engine that runs
// ---------------------------------------------------------------------------------------------------------------------

void UserSettings::engine_starts(Family f) {
    const std::lock_guard<std::mutex> lock(mu_);
    Running r;
    r.f = f;
    r.before = r.live = kept_;
    for (const Option& o : options())
        if (o.setting() && o.reload && o.has(f)) r.values[o.key] = json_dumps(held(kept_, o, f).value);
    running_ = std::move(r);
    last_ = f;
    plan_with_.reset(), plan_now_.reset();
}

void UserSettings::engine_ready(const Json& autos) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (running_) running_->autos = autos, running_->ready = true;
}

void UserSettings::engine_ended() {
    const std::lock_guard<std::mutex> lock(mu_);
    running_.reset();
    plan_with_.reset(), plan_now_.reset();
}

std::vector<std::string> UserSettings::waiting_in(const Kept& k) const {
    std::vector<std::string> r;
    if (!running_) return r;
    for (const Option& o : options())
        if (o.setting() && o.reload && o.has(running_->f))
            if (const auto was = running_->values.find(o.key); was != running_->values.end() && was->second != json_dumps(held(k, o, running_->f).value)) r.push_back(o.key);
    return r;
}

std::vector<std::string> UserSettings::waiting() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return waiting_in(kept_);
}

void UserSettings::planned(std::optional<Plan> with, std::optional<Plan> now) {
    const std::lock_guard<std::mutex> lock(mu_);
    plan_with_ = std::move(with), plan_now_ = std::move(now);
}

// ---------------------------------------------------------------------------------------------------------------------
// Changes
// ---------------------------------------------------------------------------------------------------------------------

bool UserSettings::set(Edit& e, const std::string& key, const Json& given, Refused& no) const {
    const Option* const o = option(key);
    no.key = key;
    if (!o || !o->setting()) { no.message = "There is no setting '" + key + "'."; return false; }
    if (!o->has(e.f)) { no.message = std::string(o->title) + ": only with " + family_name(o->families == Qwen ? Qwen : Muse) + "."; return false; }
    if (key == "vision" && given.type == Json::Str && (given.s == "dynamic" || given.s == "cpu"))                                      // as on the command line
        return set(e, "vision", json_of(true), no) && (e.f != Qwen || set(e, "vision-by", json_of(std::string(given.s == "cpu" ? "cpu" : "gpu")), no));
    Json v;
    std::string err;
    const Values in = in_force(e.kept, e.f);
    const auto was = in.find(key);
    Json whole;
    if (o->kind == Kind::Programs && given.type == Json::Obj) {                      // only those that are named are changed; the same path in other letters is the same program
        whole = was != in.end() ? was->second : object();
        const auto small = [](std::string s) { for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; };
        for (const auto& [path, what] : given.o) {
            const auto at = std::find_if(whole.o.begin(), whole.o.end(), [&, id = small(path)](const auto& x) { return small(x.first) == id; });
            if (at != whole.o.end()) at->second = what;
            else whole.o.emplace_back(path, what);
        }
    }
    bool ok = take_value(*o, e.f, whole.type == Json::Obj ? whole : given, v, err);
    if (ok && o->kind == Kind::Size && v.type != Json::Null) {                       // what this computer has
        const Judged j = judge(e.f, in, e.facts)[key];
        const bool share = v.type == Json::Str;
        const double x = std::strtod(v.s.c_str(), nullptr) * (share && j.high ? *j.high / 100 : 1);
        if (j.high && x > *j.high) ok = false, err = "At most " + value_text(*o, e.f, json_of(*j.high)) + ".";
        else if (j.low && x < *j.low && (!share || j.high) && !(x == 0 && o->zero)) ok = false, err = "At least " + value_text(*o, e.f, json_of(*j.low)) + ".";
    }
    if (!ok) {
        Json active = was != in.end() ? was->second : judge(e.f, in, e.facts)[key].standard;
        no.message = err + (active.type == Json::Null ? " Auto stays active." : " " + begins(value_text(*o, e.f, active, e.facts)) + " stays active.");
        return false;
    }
    e.touched.push_back(key);
    if (v.type == Json::Null) { reset(e, *o); return true; }
    if (o->kind == Kind::Level && v.s != "nothing" && v.s != "last" && around_.level_id) {                 // any of its names was good enough; one that is not here is kept as it is, and the row says so
        const AskedLevel asked = asked_level(v.s);
        if (const std::string id = around_.level_id(asked.level); !id.empty()) v = json_of(id + (asked.preset.empty() ? "" : ":" + asked.preset));
    }
    own(e.kept, *o, e.f)[key] = std::move(v);
    e.kept.changed.insert({o->scope == Scope::Model ? e.f : Both, key});
    return true;
}

void UserSettings::reset(Edit& e, const Option& o) const {
    Values& mine = own(e.kept, o, e.f);
    mine.erase(o.key);
    e.kept.changed.erase({o.scope == Scope::Model ? e.f : Both, o.key});
    if (held(e.kept, o, e.f).from) {                          // a preset or the command line would come forth: Auto by hand
        mine[o.key] = Json();
        e.kept.changed.insert({o.scope == Scope::Model ? e.f : Both, o.key});
    }
    if (!e.named(o.key)) e.touched.push_back(o.key);
}

bool UserSettings::settle(Edit& e, Refused& no) const {
    const auto number = [](const Values& v, const std::map<std::string, Judged>& j, const char* key) {
        const auto it = v.find(key);
        const Json& x = it != v.end() ? it->second : j.at(key).standard;
        return x.type == Json::Num ? std::strtod(x.s.c_str(), nullptr) : 0.0;
    };
    const auto also = [&](const char* key, double v) { own(e.kept, *option(key), e.f)[key] = json_of(v), e.kept.changed.insert({e.f, key}); };
    const Values before = in_force(kept_, e.f);
    Values v = in_force(e.kept, e.f);
    std::map<std::string, Judged> judged = judge(e.f, v, e.facts);

    // the two ends of the dynamic temperature: the one that was not named follows
    if (const double low = number(v, judged, "dynatemp-min"), high = number(v, judged, "dynatemp-max"); low > high) {
        if (e.named("dynatemp-min") == e.named("dynatemp-max")) { no = {400, "invalid_value", "dynatemp-min", "Not above the upper end."}; return false; }
        const bool up = e.named("dynatemp-min");
        const char* const other = up ? "dynatemp-max" : "dynatemp-min";
        also(other, up ? low : high);
        e.along.push_back({other, std::string(option(other)->title) + ": " + value_text(*option(other), e.f, json_of(up ? low : high)) + ", because it cannot be " + (up ? "below the lower end." : "above the upper end.")});
        judged = judge(e.f, v = in_force(e.kept, e.f), e.facts);
    }
    // a sampler that works on the list of top-k
    const bool known = v.count("top-k") || judged["top-k"].standard.type == Json::Num;                    // (what a file of the user recommends is not known here)
    if (const double k = number(v, judged, "top-k"); known && judged["top-k"].low && (k < 1 || k > 64)) {
        const char* by = nullptr;
        for (const char* s : kLists) if (!by && e.named(s)) by = s;
        if (!by || e.named("top-k")) {
            no = {400, "invalid_value", "top-k", "1 to 64 while one of \"More samplers\" is on. " + value_text(*option("top-k"), e.f, json_of(number(before, judge(e.f, before, e.facts), "top-k"))) + " stays active."};
            return false;
        }
        also("top-k", 64);
        const std::string name = by == std::string_view("xtc-probability") ? "XTC" : std::string_view(by).substr(0, 8) == "dynatemp" ? "dynamic temperature" : inside(option(by)->title);
        e.along.push_back({"top-k", "Top-k: 64 instead of " + value_text(*option("top-k"), e.f, json_of(k)) + ", because " + name + " needs 1 to 64."});
        judged = judge(e.f, v = in_force(e.kept, e.f), e.facts);
    }
    if (e.f == Qwen && e.named("ram") && v.count("ram") && !v.count("dynamic-ram") && !before.count("ram"))
        e.along.push_back({"dynamic-ram", "Dynamic RAM: off, because a RAM limit is set."});

    for (const std::string& key : e.touched) {
        const auto it = v.find(key);
        const Judged& j = judged[key];
        if (it == v.end()) continue;
        const Say* s = j.first(Say::Lock);
        std::string why = s ? s->text : key == "gpu" && j.first(Say::Failed) ? "There is no such GPU in this computer." : "";
        if (it->second.type == Json::Str)
            if (const auto off = j.off.find(it->second.s); off != j.off.end()) why = off->second;
        if (why.empty()) continue;
        no.key = key;
        no.message = why;
        return false;
    }
    return true;
}

bool UserSettings::finish(Edit& e, bool only_try, bool& live, std::string& answer, Refused& no, const std::string& more) {
    if (!settle(e, no)) return false;
    JsonArray changed, along, reload;
    live = false;
    const std::vector<std::string> waits_now = waiting_in(kept_), waits_then = waiting_in(e.kept);
    std::set<std::string> along_keys;
    for (const auto& [key, text] : e.along) along(JsonObject()("key", key)("text", text)), along_keys.insert(key);
    for (const Option& o : options()) {
        if (!o.setting() || !o.has(e.f)) continue;
        const Held a = held(kept_, o, e.f), b = held(e.kept, o, e.f);
        const bool differs = !same(a.value, b.value);
        if (differs || along_keys.count(o.key)) changed(o.key);
        live |= differs && !o.reload;
    }
    for (const std::string& key : waits_then)
        if (std::find(waits_now.begin(), waits_now.end(), key) == waits_now.end() || e.named(key)) reload(key);
    // the way back: exactly what is different now in what is kept
    JsonObject undo;
    {
        const auto back = [](const Values& was, const Values& is, const std::set<std::pair<Family, std::string>>& by_hand, Family f) {
            Json own = object(), absent, quiet;
            absent.type = quiet.type = Json::Arr;
            std::set<std::string> keys;
            for (const auto& [k, v] : was) keys.insert(k);
            for (const auto& [k, v] : is) keys.insert(k);
            for (const std::string& k : keys) {
                const auto a = was.find(k), b = is.find(k);
                if (a != was.end() && b != is.end() && same(a->second, b->second)) continue;
                if (a == was.end()) absent.a.push_back(json_of(k));
                else own.o.emplace_back(k, a->second);
                if (!by_hand.count({f, k})) quiet.a.push_back(json_of(k));
            }
            Json j = object();
            j.o = {{"own", own}, {"absent", absent}, {"quiet", quiet}};
            return j;
        };
        Json u = object();
        const Model none, &was = kept_.models.count(e.f) ? kept_.models.at(e.f) : none, &is = e.kept.models.count(e.f) ? e.kept.models.at(e.f) : none;
        u.o.emplace_back("model", back(was.own, is.own, kept_.changed, e.f));
        u.o.emplace_back("shared", back(kept_.shared, e.kept.shared, kept_.changed, Both));
        if (was.preset != is.preset) u.o.emplace_back("preset", json_of(was.preset));
        undo("model", family_id(e.f))("undo", u);
    }
    JsonObject all;
    all("changed", changed)("along", along)("reload", reload)("undo", undo);
    if (!only_try) {
        std::string err;
        if (!save(e.kept, err)) { no = {500, "cannot_save", "", err}; return false; }
        kept_ = std::move(e.kept);
        if (running_) {                                       // what counts at once counts from now on for what a request ran with
            const Kept before = std::move(running_->live);
            running_->live = kept_;
            for (const std::string& key : waiting_in(kept_)) {
                const Option& o = *option(key);
                const Values& mine = own(before, o, running_->f);
                if (const auto it = mine.find(key); it != mine.end()) own(running_->live, o, running_->f)[key] = it->second;
                else own(running_->live, o, running_->f).erase(key);
            }
        }
        if (waits_now != waits_then) plan_with_.reset();
    }
    std::string text = all.str();
    if (!more.empty()) text.insert(text.size() - 1, "," + more);
    answer = text;
    return true;
}

bool UserSettings::change(const Json& body, std::string& answer, Refused& no, std::vector<std::string>* would_be) {
    const Json *model = body.get("model"), *values = body.get("set"), *resets = body.get("reset"), *discard = body.get("discard"), *undo = body.get("undo"), *only = body.get("try");
    Edit e;
    e.f = model && model->type == Json::Str ? family_of(std::string_view(model->s.substr(0, model->s.find('/')))) : shown();
    if (e.f == Both) { no = {404, "model_not_found", "model", "There is no model '" + (model ? model->s : "") + "'."}; return false; }
    if ((values && values->type != Json::Obj) || (resets && resets->type != Json::Arr)) { no.message = "\"set\" is an object of settings and their values, \"reset\" a list of settings."; return false; }
    const bool only_try = only && only->type == Json::Bool && only->b;
    bool live = false;
    e.facts = facts(e.f);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        e.kept = kept_;
        if (undo && undo->type == Json::Obj) {
            const auto back = [&](const Json* from, Values& to, Family f) {
                if (!from) return;
                if (const Json* own = from->get("own")) for (const auto& [k, v] : own->o) if (option(k)) to[k] = v, e.kept.changed.insert({f, k}), e.touched.push_back(k);
                if (const Json* absent = from->get("absent")) for (const Json& k : absent->a) to.erase(k.s), e.touched.push_back(k.s);
                if (const Json* quiet = from->get("quiet")) for (const Json& k : quiet->a) e.kept.changed.erase({f, k.s});
            };
            back(undo->get("model"), e.kept.models[e.f].own, e.f);
            back(undo->get("shared"), e.kept.shared, Both);
            if (const Json* p = undo->get("preset")) e.kept.models[e.f].preset = kept_.presets.count(p->s) ? p->s : "";
            e.touched.clear();                                // it was like that before: nothing of it is held against the rules again
        }
        if (discard && discard->type == Json::Bool && discard->b && running_) {
            e.f = running_->f;
            for (const std::string& key : waiting_in(kept_)) {
                const Option& o = *option(key);
                const Family of = o.scope == Scope::Model ? e.f : Both;
                Values& mine = own(e.kept, o, e.f);
                const Values& was = own(running_->before, o, e.f);
                if (const auto it = was.find(key); it != was.end()) mine[key] = it->second;
                else mine.erase(key);
                if (running_->before.changed.count({of, key})) e.kept.changed.insert({of, key});
                else e.kept.changed.erase({of, key});
                Json then;
                std::string none;
                if (json_dumps(held(e.kept, o, e.f).value) != running_->values[key] && json_parse(running_->values[key], then, none)) mine[key] = then, e.kept.changed.insert({of, key});         // another preset meanwhile
            }
        }
        if (resets)
            for (const Json& key : resets->a) {
                const Option* const o = option(key.s);
                if (!o || !o->setting() || !o->has(e.f)) { no.key = key.s, no.message = "There is no setting '" + key.s + "' for this model."; return false; }
                reset(e, *o);
            }
        if (values)
            for (const auto& [key, v] : values->o)
                if (!set(e, key, v, no)) return false;
        if (!finish(e, only_try, live, answer, no)) return false;
        if (only_try && would_be) *would_be = words(e.kept, e.f, false, e.facts);
    }
    if (!only_try && around_.changed) around_.changed(live);
    return true;
}

bool UserSettings::pin(const Json& body, std::string& answer, Refused& no) {
    const Json* const list = body.get("set");
    if (!list || list->type != Json::Arr) { no.message = "\"set\" is the list of the settings on the Dashboard."; return false; }
    std::vector<std::string> pins;
    for (const Json& key : list->a) {
        const Option* const o = option(key.s);
        if (!o || !o->setting() || !o->subject) { no.key = key.s, no.message = "There is no setting '" + key.s + "'."; return false; }
        if (std::find(pins.begin(), pins.end(), key.s) == pins.end()) pins.push_back(key.s);
    }
    if (pins.size() > 4) { no.message = "At most four settings stand on the Dashboard."; return false; }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Kept k = kept_;
        const Json was = json_of_pins(kept_.pins);
        k.pins = pins;
        std::string err;
        if (!save(k, err)) { no = {500, "cannot_save", "", err}; return false; }
        kept_ = std::move(k);
        answer = JsonObject()("pins", pins)("undo", JsonObject()("set", was)).str();
    }
    if (around_.changed) around_.changed(false);
    return true;
}

bool UserSettings::modified(const Kept& k, Family f) const {
    const auto m = k.models.find(f);
    if (m == k.models.end()) return false;
    const auto p = k.presets.find(m->second.preset);
    const Values none, &of = p != k.presets.end() ? p->second.values : none;
    for (const auto& [key, v] : m->second.own) {
        const auto it = of.find(key);
        if (!same(v, it == of.end() ? Json() : it->second)) return true;
    }
    for (const auto& [key, v] : of)                           // a preset that holds settings of the computer, too
        if (const Option* o = option(key); o && o->scope != Scope::Model)
            if (const auto it = k.shared.find(key); it != k.shared.end() && !same(it->second, v)) return true;
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// What is kept
// ---------------------------------------------------------------------------------------------------------------------

Json UserSettings::json_of_pins(const std::vector<std::string>& pins) {
    Json j;
    j.type = Json::Arr;
    for (const std::string& p : pins) j.a.push_back(json_of(p));
    return j;
}

Json UserSettings::section_json(const Kept& k, Scope s, const Json* rest) {
    Json values = rest && rest->type == Json::Obj ? *rest : object();
    for (const auto& [key, v] : k.shared)
        if (const Option* o = option(key); o && o->scope == s) put(values, key, v);
    return values;
}

Json UserSettings::studio_json(const Kept& k) {
    Json j = k.rest_studio.type == Json::Obj ? k.rest_studio : object();
    put(j, "format", json_of(1.0));
    put(j, "values", section_json(k, Scope::Studio, j.get("values")));
    return j;
}

Json UserSettings::settings_json(const Kept& k) {
    Json j = k.rest.type == Json::Obj ? k.rest : object();    // what a newer version has written stays
    put(j, "version", json_of(static_cast<double>(kVersion)));
    Json models = j.get("models") ? *j.get("models") : object();
    for (const auto& [f, m] : k.models) {
        Json one = models.get(family_id(f)) ? *models.get(family_id(f)) : object();
        put(one, "preset", m.preset.empty() ? Json() : json_of(m.preset));
        Json values = one.get("values") ? *one.get("values") : object();
        for (const auto& [key, v] : m.own) put(values, key, v);
        put(one, "values", values);
        put(models, family_id(f), one);
    }
    put(j, "models", models);
    for (const Scope s : {Scope::Computer, Scope::Program}) put(j, section_of(s), section_json(k, s, j.get(section_of(s))));
    put(j, "pins", json_of_pins(k.pins));
    return j;
}

void UserSettings::read_studio(const Json& j, Kept& k) {
    k.rest_studio = object();
    for (const auto& [name, part] : j.o) {
        if (name != "values" || part.type != Json::Obj) {
            if (name != "format") k.rest_studio.o.emplace_back(name, part);
            continue;
        }
        Json rest = object();
        for (const auto& [key, v] : part.o) {
            const Option* const o = option(key);
            Json kept;
            std::string none;
            if (o && o->scope == Scope::Studio && take_value(*o, Qwen, v, kept, none)) k.shared[key] = kept;
            else rest.o.emplace_back(key, v);
        }
        if (!rest.o.empty()) k.rest_studio.o.emplace_back(name, rest);
    }
}

bool UserSettings::read_settings(const Json& j, Kept& k, std::string& err) {
    if (j.type != Json::Obj) { err = "It holds no settings."; return false; }
    k.models.clear();
    k.shared.clear();
    k.changed.clear();
    k.rest = object();
    // what this version knows and can read goes into its place, everything else is kept as it is
    const auto take = [](const Json& from, Values& to, Family f, auto belongs) {
        Json rest = object();
        for (const auto& [key, v] : from.o) {
            const Option* const o = option(key);
            Json kept;
            std::string none;
            if (o && o->setting() && belongs(*o) && take_value(*o, f, v, kept, none)) to[key] = kept;
            else rest.o.emplace_back(key, v);
        }
        return rest;
    };
    for (const auto& [name, part] : j.o) {
        if (name == "models" && part.type == Json::Obj) {
            Json rest = object();
            for (const auto& [id, m] : part.o) {
                const Family f = family_of(std::string_view(id));
                const Json* const values = m.get("values");
                if (f == Both || !values || values->type != Json::Obj) { rest.o.emplace_back(id, m); continue; }
                const Json left = take(*values, k.models[f].own, f, [f](const Option& o) { return o.scope == Scope::Model && o.has(f); });
                if (const Json* p = m.get("preset"); p && p->type == Json::Str) k.models[f].preset = p->s;
                Json one = object();
                for (const auto& [key, v] : m.o) if (key != "values" && key != "preset") one.o.emplace_back(key, v);
                if (!left.o.empty()) one.o.emplace_back("values", left);
                if (!one.o.empty()) rest.o.emplace_back(id, one);
            }
            if (!rest.o.empty()) k.rest.o.emplace_back(name, rest);
        } else if ((name == "computer" || name == "program" || name == "studio") && part.type == Json::Obj) {
            const Json left = take(part, k.shared, Qwen, [&](const Option& o) { return o.scope != Scope::Model && name == section_of(o.scope); });
            if (!left.o.empty()) k.rest.o.emplace_back(name, left);
        } else if (name == "pins" && part.type == Json::Arr) {
            k.pins.clear();
            for (const Json& p : part.a) if (option(p.s) && k.pins.size() < 4) k.pins.push_back(p.s);
        } else if (name != "version") {
            k.rest.o.emplace_back(name, part);
        }
    }
    return true;
}

bool UserSettings::save(const Kept& k, std::string& err, bool all) const {
    if (folder_.empty()) return true;                         // (nothing is kept: a test)
    const auto written = [&](const char* name, Json (*made)(const Kept&)) {
        const std::string text = json_dumps(made(k)) + "\n";
        return (!all && text == json_dumps(made(kept_)) + "\n") || write_whole((fs::path(folder_) / name).make_preferred().string(), text, err);
    };
    return written(kPresets, presets_json) && written(kSettings, settings_json) && written(kStudio, studio_json);
}

void UserSettings::open(std::vector<std::string>& notes) {
    const std::lock_guard<std::mutex> lock(mu_);
    std::string note, err;
    const auto file = [&](const char* name) { return (fs::path(folder_) / name).make_preferred().string(); };
    const auto there = [&](const char* name) { std::error_code ec; return fs::exists(file(name), ec) || fs::exists(file(name) + ".old", ec); };
    const auto read = [&](const char* name, const char* what) {
        const Json j = read_own_json(file(name), note);
        if (!note.empty()) notes.push_back(std::string(what) + " could not be read. " + (j.type == Json::Obj ? "Those before the last change are used" : "Everything of it is as on the first day") + "; the damaged file is kept as " + name + ".bad.");
        note.clear();
        return j;
    };
    bool fresh = false;
    if (!there(kSettings)) {
        fresh = take_old_file(kept_, note);
        if (!note.empty()) notes.push_back(note), note.clear();
    } else if (const Json j = read(kSettings, "Your settings"); j.type == Json::Obj) {
        read_settings(j, kept_, err);
    }
    if (there(kStudio))
        if (const Json j = read(kStudio, "The settings of BFuzed Studio"); j.type == Json::Obj) read_studio(j, kept_);
    if (!there(kPresets)) {
        first_presets(kept_);
        fresh = true;
    } else if (const Json j = read(kPresets, "Your presets"); j.type == Json::Obj) {
        read_presets(j, kept_, err);
    }
    if (fresh) save(kept_, err, true);
    for (auto& [f, m] : kept_.models)
        if (!kept_.presets.count(m.preset)) m.preset.clear();
}

// bfuzed_settings.json of the version before: {"all": {...}, "models": {"<file>": {...}}}, beside the program or in the user's own folder. It is read once and stays where it is.
bool UserSettings::take_old_file(Kept& k, std::string& note) const {
    std::string text, err;
    const std::string name = "bfuzed_settings.json";
    if (read_whole((fs::path(folders::root()) / name).string(), text, err) != FileRead::Yes && read_whole((fs::path(user_folder(UserFolder::Settings)) / name).string(), text, err) != FileRead::Yes) return false;
    Json j;
    if (!json_parse(text, j, err) || j.type != Json::Obj) return false;
    int taken = 0;
    const auto take = [&](const Json* from, Family f) {
        if (!from || from->type != Json::Obj) return;
        for (const auto& [key, v] : from->o) {
            const Option* const o = option(key);
            Json kept;
            std::string none;
            if (key == "vision" && v.type == Json::Str) {     // it was one setting for what are two now
                k.models[f].own["vision"] = json_of(v.s != "off");
                if (v.s == "cpu" && f == Qwen) k.models[f].own["vision-by"] = json_of(std::string("cpu"));
                ++taken;
                continue;
            }
            if (!o || !o->setting() || !o->has(f) || !take_value(*o, f, v, kept, none) || kept.type == Json::Null) continue;
            own(k, *o, f)[key] = kept;
            ++taken;
        }
    };
    take(j.get("all"), Qwen);
    if (const Json* models = j.get("models"); models && models->type == Json::Obj)
        for (const auto& [id, values] : models->o) take(&values, id.find("Muse") != std::string::npos || id.find("muse") != std::string::npos ? Muse : Qwen);
    if (taken) note = "Your settings of the version before were taken over.";
    return taken > 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// A backup
// ---------------------------------------------------------------------------------------------------------------------

namespace {
constexpr const char* kStudioPart = "studio";
}

Json UserSettings::give(bool studio) const {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!studio) return settings_json(kept_);
    const Json values = section_json(kept_, Scope::Studio, kept_.rest_studio.get("values"));
    Json j;
    if (!values.o.empty()) j = object(), j.o.emplace_back(kStudioPart, values);
    return j;
}

bool UserSettings::take(bool studio, const Json& data, std::string& err) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Kept fresh;                                           // as on the first day
        fresh.rest = object();
        if (data.type != Json::Null && !read_settings(data, fresh, err)) return false;
        Kept k = kept_;
        const auto of_studio = [](const std::string& key) { const Option* o = option(key); return o && o->scope == Scope::Studio; };
        std::erase_if(k.shared, [&](const auto& x) { return of_studio(x.first) == studio; });
        for (const auto& [key, v] : fresh.shared) if (of_studio(key) == studio) k.shared[key] = v;
        if (!studio) {
            k.models = fresh.models;
            for (auto& [f, m] : k.models) if (!k.presets.count(m.preset)) m.preset.clear();
            k.pins = fresh.pins;
        }
        k.changed.clear();                                    // as if the user had set all of it by hand, now
        for (const auto& [key, v] : k.shared) k.changed.insert({Both, key});
        for (const auto& [f, m] : k.models) for (const auto& [key, v] : m.own) k.changed.insert({f, key});
        if (!save(k, err)) return false;
        kept_ = std::move(k);
    }
    if (around_.changed) around_.changed(true);
    return true;
}

bool UserSettings::differences(bool studio, const Json& data, std::vector<Difference>& all, std::vector<std::string>& notes, std::string& err) const {
    Kept then;
    then.rest = object();
    if (data.type != Json::Null && !read_settings(data, then, err)) return false;
    const Facts q = facts(Qwen);
    const std::lock_guard<std::mutex> lock(mu_);
    const auto text = [](const Option& o, Family f, const Values& v) { const auto it = v.find(o.key); return it == v.end() ? std::string("Auto") : value_text(o, f, it->second); };
    int unknown = 0;
    const auto count = [&](const Json& j) { unknown += static_cast<int>(j.o.size()); };
    for (const auto& [name, part] : then.rest.o)
        if (name == "models") { for (const auto& [id, m] : part.o) if (const Json* v = m.get("values")) count(*v); }
        else if ((name == "studio") == studio) count(part);
    for (const Option& o : options()) {
        if (!o.setting() || (o.scope == Scope::Studio) != studio) continue;
        for (const Family f : {Qwen, Muse}) {
            if (!o.has(f) || (o.scope != Scope::Model && f != Qwen && o.has(Qwen))) continue;
            const std::string a = text(o, f, own(kept_, o, f)), b = text(o, f, own(static_cast<const Kept&>(then), o, f));
            if (a != b) all.push_back({std::string(o.full ? o.full : o.title) + (o.scope == Scope::Model ? std::string(", ") + family_name(f) : ""), a, b});
        }
    }
    if (const auto g = then.shared.find("gpu"); g != then.shared.end() && q.gpus_known && !studio) {
        const std::map<std::string, Judged> j = judge(Qwen, then.shared, q);
        if (j.at("gpu").first(Say::Failed)) notes.push_back("GPUs: one of them is not here. Auto is used.");
    }
    if (unknown) notes.push_back(std::to_string(unknown) + (unknown == 1 ? " setting is" : " settings are") + " not known here and left out.");
    return true;
}

std::vector<std::pair<std::string, std::string>> UserSettings::paths_in(const Json& data) const {
    std::vector<std::pair<std::string, std::string>> all;
    const std::function<void(const Json&)> look = [&](const Json& j) {
        for (const auto& [key, v] : j.o) {
            const Option* const o = option(key);
            const bool path = o && (o->kind == Kind::Folder || o->kind == Kind::State || (o->kind == Kind::File && v.s != "none"));
            const std::string title = o ? o->full ? o->full : o->title : "";
            if (path && v.type == Json::Str) all.emplace_back(title, v.s);
            else if (o && o->kind == Kind::Files) { for (const Json& x : v.a) if (const Json* p = x.get("path")) all.emplace_back(title, p->s); }
            else if (o && std::string_view(o->key) == "image-dir") { for (const Json& x : v.a) all.emplace_back(title, x.s); }
            else if (!o && v.type == Json::Obj) look(v);
        }
    };
    look(data);
    return all;
}

Json UserSettings::give_presets() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return presets_json(kept_);
}

bool UserSettings::take_presets(const Json& data, std::string& err) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Kept k = kept_;
        if (data.type == Json::Null) k.presets.clear(), first_presets(k);
        else if (!read_presets(data, k, err)) return false;
        for (auto& [f, m] : k.models) if (!k.presets.count(m.preset)) m.preset.clear();
        if (!save(k, err)) return false;
        kept_ = std::move(k);
    }
    if (around_.changed) around_.changed(true);
    return true;
}

}  // namespace bfuzed::config
