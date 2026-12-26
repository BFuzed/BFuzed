#include "config/config_file.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>

#include "server/model_names.hpp"

namespace bfuzed::config {
namespace {
namespace fs = std::filesystem;

// Options that decide what the program does at all, or which folder is its own: known before a file is read.
constexpr const char* kOnlyThere[] = {"serve", "open", "chat", "prompt", "prompt-file", "raw", "tokenize-only", "config", "home", "help", "help-json", "version", "owner", "behind-server"};

// Comments become blanks, so every line and every place stays where it was.
std::string blank_comments(std::string s) {
    bool in_string = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') s[i++] = ' ';
        }
    }
    return s;
}

int line_at(const std::string& text, size_t place) { return 1 + static_cast<int>(std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(std::min(place, text.size())), '\n')); }

// The line on which each name stands: "port", "models/Qwen 4 35B/max-seq". The text is JSON.
std::map<std::string, int> lines_of(const std::string& text) {
    std::map<std::string, int> lines;
    std::vector<std::string> at;                              // the names that lead here
    std::string last;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '{') at.push_back(last), last.clear();
        else if (c == '}' && !at.empty()) at.pop_back(), last.clear();
        else if (c == ',') last.clear();
        if (c != '"') continue;
        const size_t from = i;
        for (++i; i < text.size() && text[i] != '"'; ++i) if (text[i] == '\\') ++i;
        size_t next = i + 1;
        while (next < text.size() && std::isspace(static_cast<unsigned char>(text[next]))) ++next;
        if (next >= text.size() || text[next] != ':') continue;                                            // a value
        Json name;
        std::string none;
        json_parse(text.substr(from, i + 1 - from), name, none);
        last = name.s;
        std::string path;
        for (const std::string& a : at) if (!a.empty()) path += a + "/";
        lines.emplace(path + last, line_at(text, from));
    }
    return lines;
}

std::string plain(const std::string& s) {                     // names of models as people write them
    std::string r;
    for (const char c : s) if (c != ' ' && c != '-' && c != '_') r += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}
Family family_named(const std::string& name) {
    for (const Family f : {Qwen, Muse})
        if (plain(name) == plain(family_name(f)) || plain(name) == plain(family_id(f)) || plain(name) == plain(names::of_model(family_id(f), ""))) return f;      // "Muse Glimmer 1.5 30B", "muse1.5-30b"
    return Both;
}

std::string absolute(const std::string& path, const std::string& base) {
    const fs::path p(reinterpret_cast<const char8_t*>(path.c_str()));
    const std::u8string s = (p.is_absolute() ? p : fs::path(reinterpret_cast<const char8_t*>(base.c_str())) / p).lexically_normal().make_preferred().u8string();
    return std::string(reinterpret_cast<const char*>(s.c_str()), s.size());
}
bool is_path(const Option& o) { return o.kind == Kind::Folder || o.kind == Kind::File || o.kind == Kind::State || o.kind == Kind::Files || std::string_view(o.key) == "image-dir"; }

std::string as_option(const std::string& key) { return "--" + key.substr(std::min(key.size(), key.find_first_not_of('-'))); }              // "ctx_size", "--ctx-size"
const Option* option_of(const std::string& key) {             // by any of its names, as on the command line
    const std::string name = as_option(key);
    const Option* const o = option_called(name);
    return o ? o : option_named(name);
}

// One option with its value, as words of a command line. `f`: of this model; Both: of the server and of every model that knows it.
bool words_of(const std::string& key, const Json& v, Family f, const std::string& base, std::vector<std::string>& words, std::string& err) {
    const Option* const o = option_of(key);
    if (!o) {
        std::string near_by = nearest_option(as_option(key));  // "--vram <GB>"
        near_by = near_by.compare(0, 2, "--") == 0 ? near_by.substr(2, near_by.find(' ') - 2) : "";
        err = "there is no option '" + key + "'" + (near_by.empty() ? "" : "; try '" + near_by + "'");
        return false;
    }
    if (o->kind == Kind::Secret) { err = "'" + key + "' is not read from this file: name a file that holds it, \"" + (std::string_view(o->key) == "admin-token" ? "admin-token-file" : "api-key-file") + "\""; return false; }
    if (std::find(std::begin(kOnlyThere), std::end(kOnlyThere), std::string_view(o->key)) != std::end(kOnlyThere)) { err = "'" + key + "' is for the command line only"; return false; }
    if (f != Both && o->scope != Scope::Model) { err = "'" + key + "' belongs to the whole server: it stands outside of \"models\""; return false; }
    if (f != Both && !o->has(f)) { err = std::string("'") + key + "' is only for " + family_name(f == Qwen ? Muse : Qwen); return false; }

    if (v.type == Json::Null) { err = "'" + key + "' has no value: leave the line out"; return false; }
    if (v.type == Json::Obj || (v.type == Json::Arr && o->kind != Kind::Lines && o->kind != Kind::Files)) { err = "'" + key + "' takes one value"; return false; }
    std::vector<Json> values = v.type == Json::Arr ? v.a : std::vector<Json>{v};
    for (const Json& one : values) {
        if (one.type != Json::Str && one.type != Json::Num && one.type != Json::Bool) { err = "'" + key + "' takes texts or numbers"; return false; }
        std::string text = one.type == Json::Bool ? one.b ? "on" : "off" : one.s;
        if (is_path(*o) && !(std::string_view(o->key) == "generation-config" && text == "none")) text = absolute(text, base);
        if (std::string_view(o->key) == "vision") {           // a switch, or where images are read
            if (text == "on") text = "dynamic";
            if (text != "off" && text != "dynamic" && text != "cpu" && (text.size() != 1 || !std::isdigit(static_cast<unsigned char>(text[0])))) { err = "'vision' is true, false or \"cpu\""; return false; }
            words.insert(words.end(), {o->flag(), text});
            continue;
        }
        if (o->kind == Kind::Switch) {
            if (text != "on" && text != "off") { err = "'" + key + "' is true or false"; return false; }
            const std::vector<std::string> w = words_for(*o, json_of(text == "on"));
            words.insert(words.end(), w.begin(), w.end());
            continue;
        }
        const bool words_too = std::any_of(o->choices.begin(), o->choices.end(), [](const Choice& c) { return c.value && std::string_view(c.value) == "on"; });          // (auto, on, off: true and false are two of them)
        if (one.type == Json::Bool && !words_too) { err = "'" + key + "' takes " + (o->arg ? o->arg : "a value"); return false; }
        if (o->arg) {                                         // 0, -1 and a comma mean here what they mean on the command line
            const std::vector<std::string> said = usual_words({as_option(key), text});
            if (said.size() != 2 || said[0] != o->flag()) { words.insert(words.end(), said.begin(), said.end()); continue; }
            text = said[1];
        }
        std::string bounds;
        if (!number_fits(*o, text, bounds)) { err = "'" + key + "' expects " + bounds + ", got '" + text + "'"; return false; }
        bool taken = !o->setting();
        std::string why;
        for (const Family m : {Qwen, Muse}) {
            Json given, kept;
            if (taken || (f != Both && f != m) || !o->has(m)) continue;
            taken = value_from(*o, {text}, given) && (given.type == Json::Null || take_value(*o, m, given, kept, why));
        }
        if (!taken) {
            if (!why.empty() && why.back() == '.') why.pop_back();
            err = "'" + key + "', got '" + text + "': " + (why.empty() ? std::string("it takes ") + (o->arg ? o->arg : "another value") : why);
            return false;
        }
        words.insert(words.end(), {o->flag(), text});
    }
    return true;
}

}  // namespace

bool parse_config_text(const std::string& given, const std::string& base_dir, const std::string& name, ConfigFile& out, std::string& err) {
    out = ConfigFile();
    const std::string text = blank_comments(given.compare(0, 3, "\xEF\xBB\xBF") == 0 ? given.substr(3) : given);
    Json root;
    std::string why;
    if (!json_parse(text, root, why)) {
        const size_t at = why.rfind("at offset ");
        err = name + (at == std::string::npos ? "" : ", line " + std::to_string(line_at(text, static_cast<size_t>(std::atoll(why.c_str() + at + 10))))) + ": this is no JSON (" + why.substr(0, at == std::string::npos ? why.size() : at - (at > 0)) + ").";
        return false;
    }
    const std::map<std::string, int> lines = lines_of(text);
    const auto wrong = [&](const std::string& path, const std::string& what) {
        const auto line = lines.find(path);
        err = name + (line == lines.end() ? "" : ", line " + std::to_string(line->second)) + ": " + what + ".";
        return false;
    };
    if (root.type != Json::Obj) return wrong("", "it has to be an object: { \"max-seq\": 65536, \"models\": { ... } }");
    std::set<const Option*> seen;
    for (const auto& [key, v] : root.o) {
        if (key == "models") continue;
        if (!words_of(key, v, Both, base_dir, out.shared, why)) return wrong(key, why);
        if (const Option* o = option_of(key); o && !seen.insert(o).second) return wrong(key, "'" + key + "' stands there twice");
    }
    const Json* const models = root.get("models");
    if (!models) return true;
    if (models->type != Json::Obj) return wrong("models", "\"models\" holds the options of a model behind its name: { \"" + std::string(family_name(Qwen)) + "\": { \"max-seq\": 131072 } }");
    for (const auto& [model, options] : models->o) {
        const std::string path = "models/" + model;
        const Family f = family_named(model);
        if (f == Both) return wrong(path, "there is no model '" + model + "': it is \"" + family_name(Qwen) + "\" or \"" + family_name(Muse) + "\", and holds for all levels of it");
        if (options.type != Json::Obj) return wrong(path, "the options of a model are an object: { \"max-seq\": 131072 }");
        if (out.models.count(f)) return wrong(path, std::string(family_name(f)) + " stands there twice");
        std::vector<std::string>& words = out.models[f];
        for (const auto& [key, v] : options.o)
            if (!words_of(key, v, f, base_dir, words, why)) return wrong(path + "/" + key, why);
    }
    return true;
}

bool read_config_file(const std::string& path, ConfigFile& out, std::string& err) {
    const fs::path p(reinterpret_cast<const char8_t*>(path.c_str()));
    std::ifstream in(p, std::ios::binary);
    if (!in) { err = "--config: '" + path + "' cannot be read."; return false; }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::error_code ec;
    const fs::path whole = fs::absolute(p, ec);
    const std::u8string base = (ec ? p : whole).parent_path().u8string();
    return parse_config_text(text, std::string(reinterpret_cast<const char*>(base.c_str()), base.size()), "'" + path + "'", out, err);
}

}  // namespace bfuzed::config
