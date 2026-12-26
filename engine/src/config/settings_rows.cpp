// What the page, the tray and scripts see of the settings: the topic `settings` with its rows, and the settings of now as a command.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>

#include "config/user_settings.hpp"
#include "product.hpp"
#include "util/json_out.hpp"

namespace bfuzed::config {
namespace {
constexpr const char* kSays[] = {"lock", "failed", "harm", "mute", "fact", "given"};
constexpr int kBlocks[] = {16, 32, 64, 128};                  // of the KV cache types with a scale (kv/kv_form.hpp)
constexpr int kBlock = 32;                                    // that is meant where none is said

std::string number_text(double v) { return json_of(v).s; }

// The values of a choice whose setting is a number are numbers.
bool numeric(const Option& o) { return o.kind == Kind::Steps || std::string_view(o.key) == "draft-vocab-size"; }
Raw choice_value(const Option& o, const char* value) { return !value ? Raw{"null"} : numeric(o) ? Raw{value} : Raw{json_text(value)}; }

Raw words_list(const char* find) {
    JsonArray a;
    std::stringstream in(find ? find : "");
    for (std::string w; std::getline(in, w, ',');) {
        const size_t from = w.find_first_not_of(' ');
        if (from != std::string::npos) a(w.substr(from));
    }
    return {a.str()};
}

// "Top-k" in the middle of a sentence.
std::string inside(std::string t) {
    if (t.size() > 1 && std::islower(static_cast<unsigned char>(t[1]))) t[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(t[0])));
    return t;
}

// A value as the page has it: pairs and adapters as lists.
Json shown_value(const Option& o, const Json& v, const Facts& facts) {
    if (o.kind == Kind::Pairs && v.type == Json::Obj) {
        Json list;
        list.type = Json::Arr;
        for (const auto& [id, bias] : v.o) {
            Json one;
            one.type = Json::Obj;
            one.o = {{"token", json_of(std::strtod(id.c_str(), nullptr))}, {"value", bias}};
            list.a.push_back(one);
        }
        return list;
    }
    if (o.kind == Kind::Files && v.type == Json::Arr) {       // with the word why one cannot be used
        Json list = v;
        for (Json& one : list.a) {
            const Json* const path = one.get("path");
            const auto why = path ? facts.adapters.find(path->s) : facts.adapters.end();
            const Json text = why == facts.adapters.end() || why->second.empty() ? Json() : json_of(why->second);
            one.o.emplace_back("text", text);
        }
        return list;
    }
    return v;
}

// The setting as it stands on the command line: --ctx-size 65536, --system-prompt "Answer in one sentence."
std::string option_text(const Option& o, const Json& v, size_t most = 32000) {
    std::string s;
    for (const std::string& w : words_for(o, v)) {
        std::string word = w.size() > most ? w.substr(0, most) + "..." : w;
        if (word.empty() || word.find_first_of(" \t\r\n\"") != std::string::npos) {
            std::string all;
            for (const char c : word) all += c == '"' ? std::string("\\\"") : std::string(1, c);
            word = '"' + all + '"';
        }
        s += (s.empty() ? "" : " ") + word;
    }
    return s.empty() ? o.flag() : s;
}

}  // namespace

std::string UserSettings::holds(const Values& v, Family f, const Facts& facts) const {
    std::string s;
    for (const Option& o : options()) {
        const auto it = v.find(o.key);
        if (it == v.end() || !o.setting()) continue;
        const std::string title = o.full ? o.full : o.title;
        std::string one = o.kind == Kind::Long ? (s.empty() ? "A " : "a ") + inside(title) : title;                          // named, not quoted: it would drown the rest
        if (o.kind != Kind::Long) one += " " + (o.kind == Kind::Switch ? inside(value_text(o, f, it->second)) : value_text(o, f, it->second, facts));
        s += s.empty() ? one : ", " + inside(one);
    }
    return s.empty() ? "Nothing: everything is on Auto" : s;
}

std::vector<std::string> UserSettings::custom(Family f) const {
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> all;
    const Values v = in_force(kept_, f);
    for (const Option& o : options())
        if (const auto it = v.find(o.key); it != v.end() && o.section && !o.by_server) all.push_back(holds({{it->first, it->second}}, f, facts));
    return all;
}

std::string UserSettings::row(const Kept& k, const Option& o, Family f, const Judged& j, const Facts& facts, int order, const std::vector<std::string>& waits) const {
    const Held h = o.of ? held(k, *option(o.of), f) : held(k, o, f);
    const bool is_auto = h.value.type == Json::Null, waiting = std::find(waits.begin(), waits.end(), o.key) != waits.end();
    const double low = j.low.value_or(o.low.of(f)), high = j.high.value_or(o.high.of(f));

    // Auto is never one of the choices: where it is a word of its own beside them, with_auto says so
    JsonArray choices;
    bool with_auto = false, any = !j.choices.empty();
    for (const Choice* c : choices_of(o, f)) {
        if (!c->value) { with_auto |= o.kind != Kind::File; continue; }
        const auto off = j.off.find(c->value);
        choices(JsonObject()("value", choice_value(o, c->value))("title", c->title)("figure", c->figure)("text", c->text)("off", text_or_null(off != j.off.end() ? off->second : "")));
        any = true;
    }
    for (const Known& c : j.choices) choices(JsonObject()("value", c.value)("title", c.title)("figure", nullptr)("text", text_or_null(c.text))("off", text_or_null(c.off)));

    // what Auto is: said by the engine, worked out by the rules, or a word of the table
    Json standard = j.standard;
    std::string standard_text = j.standard_text;
    if (standard_text.empty() && standard.type != Json::Null) standard_text = value_text(o, f, standard, facts);
    if (o.of) standard_text = o.standard_text.of(f);

    JsonArray says;
    const auto say = [&](const Say& s) { says(JsonObject()("kind", kSays[s.kind])("text", s.text)("keys", s.keys.empty() ? Raw{"[]"} : Raw{s.keys})); };
    for (const Say& s : j.says) say(s);
    const auto line = [&](From from) -> const Json* {
        const auto r = run_.find(from);
        if (r == run_.end()) return nullptr;
        const auto m = r->second.find(f);
        if (m == r->second.end()) return nullptr;
        const auto it = m->second.find(o.key);
        return it == m->second.end() ? nullptr : &it->second;
    };
    if (h.from && std::string_view(h.from) == "command_line") say({Say::Given, "From the command line (" + option_text(o, h.value, 60) + "). A change holds until the next start.", {}});
    else if (h.from && std::string_view(h.from) == "file") say({Say::Given, "From the configuration file. A change holds until the next start.", {}});
    else if (const Json* l = line(From::Line) ? line(From::Line) : line(From::File)) say({Say::Given, std::string(line(From::Line) ? "The command line" : "The configuration file") + " sets " + value_text(o, f, *l, facts) + " again at the next start.", {}});

    Json now;
    std::string now_text, none;
    if (running_ && running_->f == f && o.reload)
        if (const auto was = running_->values.find(o.key); was != running_->values.end()) {
            json_parse(was->second, now, none);
            now_text = now.type != Json::Null ? value_text(o, f, now, facts) : standard_text;
            if (now.type == Json::Null) now = standard;
        }

    const auto bound = [](double b) { return Raw{std::fabs(b) >= kNoBound ? "null" : number_text(b)}; };
    const bool time = o.unit && std::string_view(o.unit) == "s";
    const Json standing = is_auto ? standard : h.value;
    JsonObject r;
    r("title", o.title)("full", text_or_null(o.full ? o.full : ""))("help", o.help)("more", o.more)("option", o.section ? Raw{json_text(o.flag())} : Raw{"null"})("find", words_list(o.find))
        ("scope", word(o.scope))("subject", o.subject)("part", o.part)("depth", word(o.depth))("order", order)("kind", word(o.kind))
        ("min", bound(low))("max", bound(high))("step", o.step ? Raw{number_text(o.step)} : Raw{"null"})("unit", time ? "time" : o.unit)("slider", o.slider)("zero", o.zero)
        ("choices", any ? Raw{choices.str()} : Raw{"null"})("with_auto", with_auto)("foot", o.foot)
        ("value", shown_value(o, h.value, facts))("text", is_auto ? Raw{"null"} : Raw{json_text(value_text(o.of ? *option(o.of) : o, f, h.value, facts))})
        ("auto", JsonObject()("value", shown_value(o, standard, facts))("text", text_or_null(standard_text))("why", text_or_null(j.standard_why)))
        ("line", o.section && standing.type != Json::Null && !words_for(o, standing).empty() ? Raw{json_text(option_text(o, standing))} : Raw{"null"})
        ("from", h.from)("reload", o.reload)("waits", waiting)("now", shown_value(o, now, facts))("now_text", text_or_null(now_text))("says", says);
    if (o.kind == Kind::State) r("state", JsonObject()("good", j.good.value_or(true))("text", text_or_null(j.good.value_or(true) ? j.state : "")));
    if (o.kind == Kind::Apart) {                              // keys and values each with a form of its own: "int8-64/int4" (config/option_table.cpp takes every pair)
        JsonArray forms, blocks;
        for (const Choice* c : choices_of(o, f)) forms(JsonObject()("value", c->value)("title", c->title));
        for (const int b : kBlocks) blocks(b);
        r("of", o.of)("forms", forms)("blocks", blocks)("block", kBlock);
    }
    if (std::string_view(o.key) == "lora-cache-dir") r("unused", facts.lora_unused, 0);
    return r.str();
}

std::string UserSettings::topic(Family f) const {
    const Facts facts = this->facts(f);
    const double seconds = around_.load_seconds ? around_.load_seconds(f) : 0;
    const std::lock_guard<std::mutex> lock(mu_);
    const Values v = in_force(kept_, f);
    std::map<std::string, Judged> judged = judge(f, v, facts);
    const std::vector<std::string> waits = running_ && running_->f == f ? waiting_in(kept_) : std::vector<std::string>();

    JsonObject items, others, families, presets;
    std::map<std::string, int> order;
    for (const Option& o : options()) {
        if (!o.subject || o.scope > Scope::Studio) continue;
        const int at = order[o.subject]++;
        if (!o.has(f)) {
            others(o.key, std::string(o.full ? o.full : o.title) + ": only with " + family_name(f == Qwen ? Muse : Qwen) + ".");
            continue;
        }
        const Judged& j = judged[o.key];
        if (!j.absent) items(o.key, Raw{row(kept_, o, f, j, facts, at, waits)});
        for (const Choice& c : o.choices)                     // "MTP: only with Qwen 4 35B."
            if (!(c.families & f) && std::none_of(o.choices.begin(), o.choices.end(), [&](const Choice& x) { return (x.families & f) && c.value && x.value && std::string_view(x.value) == c.value; }))
                others(std::string(o.key) + "=" + c.value, std::string(c.title) + ": only with " + family_name(f == Qwen ? Muse : Qwen) + ".");
    }
    int at = 0;
    for (const Family m : {Qwen, Muse}) {
        const std::string mine = std::string(family_id(m)) + "/";
        if (m != f && facts.levels_known && std::none_of(facts.levels.begin(), facts.levels.end(), [&](const Facts::Level& l) { return l.id.compare(0, mine.size(), mine) == 0; })) continue;        // none of it is here
        const auto it = kept_.models.find(m);
        families(family_id(m), JsonObject()("order", at++)("name", family_name(m))("preset", it != kept_.models.end() && !it->second.preset.empty() ? it->second.preset : "Auto")("modified", modified(kept_, m)));
    }
    for (const auto& [name, p] : kept_.presets)
        presets(name, JsonObject()("order", p.order)("holds", holds(p.values, p.of == Both ? f : p.of, facts))("count", p.values.size())("model", p.of == Both ? Raw{"null"} : Raw{json_text(family_name(p.of))})("used", p.used > 0 ? Raw{json_text(p.used)} : Raw{"null"}));
    const auto mine = kept_.models.find(f);
    const auto plan = [](const std::optional<Plan>& p) -> Raw { return p ? Raw{JsonObject()("vram", p->vram, 0)("ram", p->ram, 0)("text", text_or_null(p->text)).str()} : Raw{"null"}; };
    Raw waiting{"null"};
    if (!waits.empty())
        waiting = {JsonObject()("keys", waits)("seconds", seconds > 0 ? Raw{json_text(std::round(seconds), 0)} : Raw{"null"})("with", plan(plan_with_))("now", plan(plan_now_))("problem", text_or_null(plan_with_ ? plan_with_->problem : "")).str()};
    return JsonObject()("family", family_id(f))("name", family_name(f))("active", running_ && running_->f == f)("families", families)("preset", mine != kept_.models.end() && !mine->second.preset.empty() ? mine->second.preset : "Auto")
        ("modified", modified(kept_, f))("pins", kept_.pins)("waits", waiting)("presets", presets)("others", others)("items", items).str();
}

// ---------------------------------------------------------------------------------------------------------------------
// The settings of now as a command
// ---------------------------------------------------------------------------------------------------------------------

namespace {
std::string quoted(const std::string& w, const std::string& shell) {
    if (!w.empty() && w.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./:,=+%") == std::string::npos && !(shell == "powershell" && w[0] != '-' && w.find(',') != std::string::npos)) return w;
    std::string s;
    if (shell == "sh") {
        for (const char c : w) s += c == '\'' ? std::string("'\\''") : std::string(1, c);
        return "'" + s + "'";
    }
    // the program takes a quote behind a backslash, whichever of the two shells of Windows has handed it over
    size_t slashes = 0;
    for (const char c : w) {
        if (c == '"') s.append(slashes + 1, '\\');
        slashes = c == '\\' ? slashes + 1 : 0;
        s += shell == "powershell" && c == '\'' ? std::string("''") : (shell == "cmd" && (c == '\n' || c == '\r')) ? std::string(" ") : std::string(1, c);
    }
    s.append(slashes, '\\');
    return shell == "powershell" ? "'" + s + "'" : "\"" + s + "\"";
}

}  // namespace

std::string UserSettings::command(Family f, const std::string& shell, bool everything, const std::string& model, const std::vector<std::string>& more) const {
    const Facts facts = this->facts(f);
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> w = {"serve"};
    if (!model.empty()) w.insert(w.end(), {"--model", model});
    w.insert(w.end(), more.begin(), more.end());
    const std::vector<std::string> engine = words(kept_, f, everything, facts);
    w.insert(w.end(), engine.begin(), engine.end());
    for (const Option& o : options()) {                       // those that only the server reads
        if (!o.setting() || !o.section || !o.by_server || !o.has(f)) continue;
        Json v = held(kept_, o, f).value;
        if (v.type == Json::Null && everything) v = standard_value(o, f);
        const std::vector<std::string> one = words_for(o, v);
        w.insert(w.end(), one.begin(), one.end());
    }
    std::string s = shell == "powershell" ? ".\\bfuzed.exe" : shell == "cmd" ? "bfuzed.exe" : "./bfuzed";
    for (const std::string& x : w) s += " " + quoted(x, shell);
    return s;
}

}  // namespace bfuzed::config
