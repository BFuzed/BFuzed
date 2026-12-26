#include "server/library_line.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <string_view>
#include <utility>

#include "product.hpp"
#include "server/library_parts.hpp"
#include "server/model_names.hpp"
#include "util/console.hpp"
#include "util/folders.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
using namespace shelf;

namespace {
constexpr std::pair<const char*, const char*> kFiles[] = {{"--model", kRoleModel}, {"--ple", "ple"}, {"--tokenizer", "tokenizer"}, {"--model-draft", "drafter"}};
constexpr double kPatience = 5.0;                             // seconds, for a drive that slept

struct Seen { Trouble trouble = Trouble::NoAnswer; files::Facts facts; std::string words; };
Seen seen(const std::string& path) {
    Seen s;
    within<Seen>(kPatience, [path] {
        Seen r;
        r.trouble = files::facts(path, r.facts);
        r.words = files::last_words();
        return r;
    }, s);
    return s;
}
bool comes_back(const std::string& reason) { return reason == "away" || reason == "no_answer"; }

}  // namespace

std::shared_ptr<const Catalog> packaged_catalog() {
    auto c = std::make_shared<Catalog>();
    std::string text, err;
    Signature s{};
    if (read_whole(folders::part("catalog/catalog.json"), text, err) != FileRead::Yes || !read_catalog(text, kProductVersion, {0, 1}, {}, *c, s, err)) console::detail("the catalog that came with the program was not read: %s\n", console::reason(err));
    return c;
}

LibraryOptions own_library(const NamedFiles& named, std::shared_ptr<const Catalog> catalog) {
    LibraryOptions o;
    o.catalog = std::move(catalog);
    o.own = folders::model_folders();
    o.program = {folders::part("data/tokenizers")};
    o.places = folders::user_data("places.json");
    o.memory = folders::user_data("cache/models.json");
    o.moves = folders::user_data("moves.json");
    o.to_saved = folders::to_saved;
    o.from_saved = folders::from_saved;
    o.models_folder = named.models_folder;
    o.given = named.given;
    return o;
}

bool take_files(std::vector<std::string>& words, const std::shared_ptr<const Catalog>& catalog, NamedFiles& out, std::string& err) {
    const std::string here = files::current_folder();
    const std::shared_ptr<const Catalog> whole = complete(catalog);
    std::vector<std::string> rest;
    for (size_t i = 0; i < words.size(); ++i) {
        const auto file = std::find_if(std::begin(kFiles), std::end(kFiles), [&](const auto& f) { return words[i] == f.first; });
        const bool folder = words[i] == "--models-dir";
        if ((!folder && file == std::end(kFiles)) || i + 1 == words.size()) {
            rest.push_back(words[i]);
            continue;
        }
        const std::string option = words[i], typed = words[++i], path = files::understood(typed, here);
        const auto refused = [&](const Refusal& r) {
            std::string why = r.text;                         // the sentence of the interface, inside of another one here
            for (const std::string_view word : {"This ", "The ", "There ", "No "})
                if (why.compare(0, word.size(), word) == 0) why[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(why[0])));
            return err = option + ": " + why, false;
        };
        if (folder) {
            const Seen s = seen(path);
            const Refusal r = path.empty() ? refusal("no_path") : s.trouble != Trouble::None ? refusal(s.trouble, path, s.words) : s.facts.file ? refusal("not_folder", path) : Refusal{};
            if (r && !comes_back(r.reason)) return refused(r);
            out.models_folder = path;
            continue;
        }
        const std::string role = file->second;
        if (role == kRoleModel) {                             // a file, or the name of a level that the library finds
            const bool like_a_file = path.size() > 7 && files::same_path(path.substr(path.size() - 7), ".bfuzed") && typed.find_first_of("/\\") != std::string::npos;
            out.model = typed;
            if (path.empty() || (!like_a_file && !seen(path).facts.file)) continue;
            out.model = path;
        } else if (path.empty()) {
            return refused(refusal("no_path"));
        }
        Look l;
        l.catalog = whole;
        l.memory = std::make_shared<Memory>();
        l.patience = kPatience;
        SeenFile f;
        Refusal r = look_at(path, std::move(l), nullptr, f);
        if (!r && f.head.role != role) r = refusal("other_file", (f.head.role == kRoleModel ? "" : "the ") + title_of(*whole, f.head), role == kRoleModel ? "a model" : "the " + role_title(nullptr, role));
        if (r && !comes_back(r.reason)) return refused(r);
        out.given[role] = path;
    }
    words = std::move(rest);
    return true;
}

bool put_files(std::vector<std::string>& words, std::string& err, int* code) {
    if (code) *code = 2;
    const std::shared_ptr<const Catalog> catalog = packaged_catalog();
    std::vector<std::string> rest = words;
    NamedFiles named;
    if (!take_files(rest, catalog, named, err)) return false;
    LibraryOptions o = own_library(named, catalog);
    o.moves.clear();                                          // moves under way are the server's
    o.patience = 2.0;
    Library library(std::move(o), {});
    library.start();
    library.wait(kPatience);

    const std::shared_ptr<const Picture> p = library.picture();
    struct One { std::string family, level, api; bool ready = false, here = true; };
    std::vector<One> here, meant;
    for (const ModelInfo& m : p->models)
        for (const LevelInfo& l : m.levels)
            if (l.here()) here.push_back({m.id, l.id, l.api, l.ready() && m.runs});
    std::string list, first;
    for (const One& l : here)
        if (l.ready) list += (list.empty() ? "" : ", ") + l.api, first = first.empty() ? l.api : first;
    const auto failed = [&](const std::string& why) {         // no word is wrong: what is wanted is not here
        if (code) *code = 1;
        return err = why, false;
    };

    if (named.model.empty()) meant = here;
    else
        for (const Library::Named& n : library.named(named.model))
            if (const LevelInfo* const l = p->level(n.family, n.level)) meant.push_back({n.family, n.level, l->api, l->ready(), l->here()});
    if (meant.empty() && !named.model.empty())                // the name of a model: whatever is here of it
        for (const ModelInfo& m : p->models)
            if (const std::vector<std::string> ways = plain_names(m); std::find(ways.begin(), ways.end(), names::plain(named.model)) != ways.end())
                std::copy_if(here.begin(), here.end(), std::back_inserter(meant), [&](const One& l) { return l.family == m.id; });
    if (here.empty() && named.model.empty()) return failed("no model installed\ntry: " + product_slug() + " serve, the interface offers one that fits this computer");
    if (meant.empty()) return failed("no model '" + named.model + "' installed" + (list.empty() ? "" : "; here: " + list));
    if (std::none_of(meant.begin(), meant.end(), [](const One& l) { return l.here; })) return failed(meant[0].api + " is not downloaded" + (list.empty() ? "" : "; here: " + list) + "\ntry: " + product_slug() + " download " + meant[0].api);
    // one that can be loaded; where there is none the first one says what is missing
    if (std::any_of(meant.begin(), meant.end(), [](const One& l) { return l.ready; })) std::erase_if(meant, [](const One& l) { return !l.ready; });
    if (meant.size() > 1 && meant[0].ready) return err = (named.model.empty() ? "several models are installed: " : "'" + named.model + "' is the name of several models: ") + list + "\ntry: " + product_slug() + " run " + first, false;
    const EngineFiles e = library.engine_files(meant[0].family, meant[0].level);
    if (e.why) {
        const LevelInfo* const l = p->level(meant[0].family, meant[0].level);
        const std::string way = e.why.reason == word(LevelState::PartMissing) ? "\ntry: " + product_slug() + " download " + meant[0].api : "";
        return failed(meant[0].api + " cannot be loaded: " + (l && !l->text.empty() ? l->text : e.why.text) + way);
    }
    words = e.words;
    words.insert(words.end(), rest.begin(), rest.end());
    return true;
}

}  // namespace bfuzed
