// Presets: named lists of what differs from Auto. "Auto" is always there and holds nothing. A preset has values of the model, and those of the GPUs and the memory when the user wants them in it; never a path,
// a key or an address.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "config/user_settings.hpp"
#include "util/json_out.hpp"

namespace bfuzed::config {
namespace {
constexpr const char* kAuto = "Auto";
constexpr const char* kFileMark = "bfuzed_presets";           // of an exported file: the version of its form

Json object() { Json j; j.type = Json::Obj; return j; }

// Whether a setting can stand in a preset, and in which group: "generation", "context" (with speed and vision), "memory"; null: in none.
const char* group_of(const Option& o) {
    if (!o.setting() || !o.subject || o.kind == Kind::Folder || o.kind == Kind::File || o.kind == Kind::Files || o.kind == Kind::State || o.kind == Kind::Lines) return nullptr;
    const std::string_view s = o.subject;
    return s == "generation" ? "generation" : s == "context" || s == "speed" || s == "vision" ? "context" : s == "memory" ? "memory" : nullptr;
}

// A name for the user's eyes and for "Qwen 4 35B:<name>" in a request.
bool good_name(const std::string& given, std::string& name, std::string& err) {
    const size_t a = given.find_first_not_of(" \t"), b = given.find_last_not_of(" \t");
    name = a == std::string::npos ? "" : given.substr(a, b - a + 1);
    if (name.empty()) { err = "A preset needs a name."; return false; }
    if (name.size() > 60 || std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32 || c == 127 || c == ':' || c == '/'; })) { err = "At most 60 letters, without : and /."; return false; }
    if (name == kAuto) { err = "Auto is always there and cannot be changed."; return false; }
    return true;
}

std::string text_of(const Json& body, const char* key) {
    const Json* const j = body.get(key);
    return j && j->type == Json::Str ? j->s : "";
}
bool yes(const Json& body, const char* key) {
    const Json* const j = body.get(key);
    return j && j->type == Json::Bool && j->b;
}

}  // namespace

bool UserSettings::means(const Preset& p, const Option& o, Family f, Json& v) {
    const auto it = p.values.find(o.key);
    std::string none;
    if (it == p.values.end() || !o.has(f)) return false;
    if (std::string_view(o.key) == "reasoning-effort" && it->second.s == "off" && p.of != Both && p.of != f) return false;                     // Off and Hidden are two things
    return take_value(o, f, it->second, v, none) && v.type != Json::Null;
}

void UserSettings::first_presets(Kept& k) {
    const auto add = [&](const char* name, Values v) {
        Preset p;
        p.values = std::move(v);
        p.order = static_cast<int>(k.presets.size());
        p.rest = object();
        k.presets[name] = std::move(p);
    };
    add("Quick answers", {{"reasoning-effort", json_of(std::string("low"))}});
    add("Long documents", {{"max-seq", json_of(262144.0)}, {"kv", json_of(std::string("bfuzed16/8"))}});
    add("Repeatable", {{"temp", json_of(0.0)}});
}

Json UserSettings::presets_json(const Kept& k) {
    Json all = object();
    for (const auto& [name, p] : k.presets) {
        Json one = p.rest.type == Json::Obj ? p.rest : object(), values = one.get("values") ? *one.get("values") : object();
        std::erase_if(one.o, [](const auto& x) { return x.first == "values"; });
        for (const auto& [key, v] : p.values) values.o.emplace_back(key, v);
        one.o.emplace_back("values", values);
        if (p.of != Both) one.o.emplace_back("model", json_of(std::string(family_id(p.of))));
        if (p.used > 0) one.o.emplace_back("used", json_of(std::floor(p.used)));
        one.o.emplace_back("order", json_of(static_cast<double>(p.order)));
        all.o.emplace_back(name, one);
    }
    Json j = object();
    j.o = {{"version", json_of(1.0)}, {"presets", all}};
    return j;
}

bool UserSettings::read_presets(const Json& j, Kept& k, std::string& err) {
    const Json* const all = j.get("presets");
    if (!all || all->type != Json::Obj) { err = "It holds no presets."; return false; }
    std::map<std::string, Preset> read;
    for (const auto& [given, one] : all->o) {
        std::string name, none;
        const Json* const values = one.get("values");
        if (!good_name(given, name, none) || !values || values->type != Json::Obj) continue;
        Preset p;
        p.rest = object();
        Json left = object();
        const std::string of = text_of(one, "model");
        p.of = family_of(std::string_view(of));
        for (const auto& [key, v] : values->o) {
            const Option* const o = option(key);
            Json kept;
            // a value that one of the two models takes: which one it is for is looked at when it is applied
            const bool ok = o && group_of(*o) && ((p.of != Both && o->has(p.of) && take_value(*o, p.of, v, kept, none)) || (o->has(Qwen) && take_value(*o, Qwen, v, kept, none)) || (o->has(Muse) && take_value(*o, Muse, v, kept, none)));
            if (ok && kept.type != Json::Null) p.values[key] = kept;
            else left.o.emplace_back(key, v);
        }
        if (!left.o.empty()) p.rest.o.emplace_back("values", left);
        if (const Json* used = one.get("used"); used && used->type == Json::Num) p.used = std::strtod(used->s.c_str(), nullptr);
        const Json* const order = one.get("order");
        p.order = order && order->type == Json::Num ? std::atoi(order->s.c_str()) : static_cast<int>(read.size());
        for (const auto& [key, v] : one.o)
            if (key != "values" && key != "model" && key != "used" && key != "order") p.rest.o.emplace_back(key, v);
        read[name] = std::move(p);
    }
    k.presets = std::move(read);
    return true;
}

bool UserSettings::preset_differences(const Json& data, std::vector<Difference>& all, std::vector<std::string>&, std::string& err) const {
    Kept then;
    if (data.type == Json::Null) first_presets(then);
    else if (!read_presets(data, then, err)) return false;
    const Facts facts = this->facts(Qwen);
    const std::lock_guard<std::mutex> lock(mu_);
    const auto text = [&](const std::map<std::string, Preset>& of, const std::string& name) { const auto it = of.find(name); return it == of.end() ? std::string() : holds(it->second.values, it->second.of == Both ? Qwen : it->second.of, facts); };
    std::set<std::string> names;
    for (const auto& [name, p] : kept_.presets) names.insert(name);
    for (const auto& [name, p] : then.presets) names.insert(name);
    for (const std::string& name : names)
        if (const std::string a = text(kept_.presets, name), b = text(then.presets, name); a != b) all.push_back({name, a, b});
    return true;
}

bool UserSettings::preset_text(const std::string& name, std::string& text) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = kept_.presets.find(name);
    if (it == kept_.presets.end()) return false;
    Kept one;
    one.presets[name] = it->second;
    one.presets[name].rest = object();
    one.presets[name].used = 0;
    Json j = object();
    j.o = {{kFileMark, json_of(1.0)}, {"presets", *presets_json(one).get("presets")}};
    text = json_dumps(j) + "\n";
    return true;
}

bool UserSettings::preset_call(const std::string& what, const Json& body, std::string& answer, Refused& no) {
    std::string name, err;
    const std::string given = text_of(body, "name"), model = text_of(body, "model");
    Edit e;
    e.f = model.empty() ? shown() : family_of(std::string_view(model.substr(0, model.find('/'))));
    if (e.f == Both) { no = {404, "model_not_found", "model", "There is no model '" + model + "'."}; return false; }
    e.facts = facts(e.f);
    const double now = clock();
    bool live = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        e.kept = kept_;
        const auto refuse = [&](int status, const char* code, const std::string& message) { no = {status, code, "name", message}; return false; };
        const auto known = [&](const std::string& n) { return kept_.presets.count(n) != 0; };
        const auto last = [&] { int most = -1; for (const auto& [n, p] : e.kept.presets) most = std::max(most, p.order); return most + 1; };
        const auto free_name = [&](const std::string& n) {     // "Coding 2"
            std::string base = n;
            if (const size_t space = n.rfind(' '); space != std::string::npos && space + 1 < n.size() && n.find_first_not_of("0123456789", space + 1) == std::string::npos) base = n.substr(0, space);
            for (int i = 2;; ++i)
                if (const std::string t = base + " " + std::to_string(i); !e.kept.presets.count(t)) return t;
        };
        const auto keep = [&](const std::string& reply) {
            if (!save(e.kept, err)) { no = {500, "cannot_save", "", err}; return false; }
            kept_ = std::move(e.kept);
            answer = reply;
            return true;
        };
        const auto missing = [&] { return refuse(404, "preset_not_found", "There is no preset '" + given + "'."); };

        if (what == "save") {
            if (!good_name(given, name, err)) return refuse(400, "invalid_value", err);
            if (known(name) && !yes(body, "replace")) return refuse(409, "exists", name + " exists already.");
            std::vector<std::string> with = {"generation", "context"};
            if (const Json* w = body.get("with"); w && w->type == Json::Arr) {
                with.clear();
                for (const Json& x : w->a) with.push_back(x.s);
            }
            Preset p;
            p.rest = object();
            p.of = e.f;
            p.used = now;
            p.order = known(name) ? kept_.presets.at(name).order : last();
            for (const auto& [key, v] : in_force(kept_, e.f)) {
                const Option& o = *option(key);
                const char* const g = group_of(o);
                if (g && std::find(with.begin(), with.end(), g) != with.end()) p.values[key] = v;
            }
            // from now on these values are the preset's, and what it does not hold stays the user's own
            Model& m = e.kept.models[e.f];
            for (const auto& [key, v] : p.values) m.own.erase(key);
            for (const auto& [key, v] : p.values) if (option(key)->scope != Scope::Model) e.kept.shared.erase(key);
            m.preset = name;
            e.kept.presets[name] = std::move(p);
            for (auto it = e.kept.changed.begin(); it != e.kept.changed.end();) it = e.kept.presets[name].values.count(it->second) && !own(e.kept, *option(it->second), e.f).count(it->second) ? e.kept.changed.erase(it) : std::next(it);
            if (!keep(JsonObject()("name", name).str())) return false;
        } else if (what == "apply" || what == "revert") {
            Model& m = e.kept.models[e.f];
            const std::string to = what == "revert" ? (m.preset.empty() ? kAuto : m.preset) : given;
            if (to != kAuto && !known(to)) return missing();
            JsonArray left_out;
            Values take;
            if (to != kAuto) {
                Preset& p = e.kept.presets[to];
                for (const auto& [key, v] : p.values) {
                    const Option& o = *option(key);
                    Json kept;
                    if (!means(p, o, e.f, kept)) {
                        const std::string title = o.full ? o.full : o.title;
                        std::string value = value_text(o, p.of == Both ? (e.f == Qwen ? Muse : Qwen) : p.of, v);
                        left_out(!o.has(e.f) ? title : key == "spec" ? value : title + " " + value);
                    } else {
                        take[key] = kept;
                    }
                }
                p.used = now;
                p.order = e.kept.presets[to].order;
            }
            // what the user had set by hand for this model gives way, and of the computer's settings those that the preset holds
            for (const auto& [key, v] : m.own) e.kept.changed.erase({e.f, key});
            for (const auto& [key, v] : m.own) if (const Option* o = option(key); o && !group_of(*o)) take[key] = v;       // (adapters and folders are not a preset's business)
            Values own_values;
            for (const auto& [key, v] : take) if (const Option* o = option(key); o && !group_of(*o)) own_values[key] = v;
            m.own = own_values;
            for (const auto& [key, v] : own_values) e.kept.changed.insert({e.f, key});
            for (const auto& [key, v] : take) if (option(key)->scope != Scope::Model) e.kept.shared.erase(key), e.kept.changed.erase({Both, key});
            m.preset = to == kAuto ? "" : to;
            // a value that stands on the command line gives way, too: the user has chosen the preset now
            for (const auto& [from, of] : run_)
                if (const auto it = of.find(e.f); it != of.end())
                    for (const auto& [key, v] : it->second) {
                        const Option& o = *option(key);
                        if (!group_of(o)) continue;
                        const auto t = take.find(key);
                        if (t == take.end() && o.scope != Scope::Model) continue;
                        own(e.kept, o, e.f)[key] = t == take.end() ? Json() : t->second;
                        e.kept.changed.insert({o.scope == Scope::Model ? e.f : Both, key});
                    }
            for (const auto& [key, v] : take) e.touched.push_back(key);
            if (!finish(e, false, live, answer, no, "\"left_out\":" + left_out.str())) return false;
        } else if (what == "rename") {
            if (!known(given)) return missing();
            if (!good_name(text_of(body, "to"), name, err)) return refuse(400, "invalid_value", err);
            if (name != given && known(name)) return refuse(409, "exists", name + " exists already.");
            Preset p = e.kept.presets[given];
            e.kept.presets.erase(given);
            e.kept.presets[name] = std::move(p);
            for (auto& [f, m] : e.kept.models) if (m.preset == given) m.preset = name;
            if (!keep(JsonObject()("name", name).str())) return false;
        } else if (what == "copy") {
            if (!known(given)) return missing();
            name = free_name(given);
            Preset p = e.kept.presets[given];
            p.order = last(), p.used = 0;
            e.kept.presets[name] = std::move(p);
            if (!keep(JsonObject()("name", name).str())) return false;
        } else if (what == "delete") {
            if (!known(given)) return missing();
            JsonArray used_by;
            const Preset gone = e.kept.presets[given];
            Kept one;
            one.presets[given] = gone;
            Json file = object();
            file.o = {{kFileMark, json_of(1.0)}, {"presets", *presets_json(one).get("presets")}};
            e.kept.presets.erase(given);
            for (auto& [f, m] : e.kept.models) {
                if (m.preset != given) continue;
                used_by(family_id(f));
                for (const auto& [key, v] : gone.values)      // the values stay, as the user's own
                    if (const Option* o = option(key); o && o->has(f)) own(e.kept, *o, f).insert({key, v});
                m.preset.clear();
            }
            if (!keep(JsonObject()("undo", JsonObject()("text", json_dumps(file))("same", "replace")("used_by", used_by)).str())) return false;
        } else if (what == "import") {
            Json file;
            Kept in;
            if (!json_parse(text_of(body, "text"), file, err) || !file.get(kFileMark) || !read_presets(file, in, err) || in.presets.empty()) return refuse(400, "invalid_value", "This is not a file with presets of BFuzed.");
            JsonArray list, names;
            const std::string same = text_of(body, "same");
            const bool look = yes(body, "look");
            for (auto& [n, p] : in.presets) {
                const bool there = known(n);
                list(JsonObject()("name", n)("holds", holds(p.values, p.of == Both ? e.f : p.of, e.facts))("model", p.of == Both ? Raw{"null"} : Raw{json_text(family_name(p.of))})("exists", there));
                if (look) continue;
                if (there && same.empty()) return refuse(409, "exists", n + " exists already.");
                name = there && same == "both" ? free_name(n) : n;
                names(name);
                p.order = there && same == "replace" ? kept_.presets.at(n).order : p.order < last() && same == "replace" ? p.order : last();
                e.kept.presets[name] = std::move(p);
            }
            if (const Json* used = body.get("used_by"); used && used->type == Json::Arr && !look)                             // a delete that is taken back
                for (const Json& id : used->a)
                    if (const Family f = family_of(std::string_view(id.s)); f != Both) {
                        Model& m = e.kept.models[f];
                        const Values& of = e.kept.presets[name].values;
                        std::erase_if(m.own, [&](const auto& x) { const auto it = of.find(x.first); return it != of.end() && json_dumps(it->second) == json_dumps(x.second); });
                        std::erase_if(e.kept.shared, [&](const auto& x) { const auto it = of.find(x.first); return it != of.end() && json_dumps(it->second) == json_dumps(x.second); });
                        m.preset = name;
                    }
            const std::string reply = JsonObject()("presets", list)("names", names).str();
            if (look) { answer = reply; return true; }
            if (!keep(reply)) return false;
        } else {
            return refuse(404, "not_here", "There is no such call.");
        }
    }
    if (around_.changed) around_.changed(live);
    return true;
}

}  // namespace bfuzed::config
