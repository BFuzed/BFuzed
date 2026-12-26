#include "server/level_book.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <string_view>
#include <utility>

#include "config/option_table.hpp"
#include "product.hpp"
#include "serve/api_json.hpp"
#include "server/library_module.hpp"
#include "server/library_parts.hpp"
#include "server/model_names.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr double kSaveAfter = 2.0;

constexpr size_t kLongestName = 200;                          // letters of a name in a request: longer ones are nobody's

std::string file_name(const std::string& path) {              // without its folder and its end
    std::string s = path.substr(path.find_last_of("/\\") + 1);
    return s.substr(0, s.rfind('.') == std::string::npos ? s.size() : s.rfind('.'));
}

uint64_t mix(uint64_t h, const std::string& s) {
    for (const char c : s) h = (h ^ static_cast<unsigned char>(c)) * 0x100000001B3ull;
    return (h ^ 0xFF) * 0x100000001B3ull;
}

bool a_number(std::string_view s) {                           // of a level, in plain letters: "7.89", "bfuzed7.89"
    const std::string mark = names::plain(kProductName);
    if (s.substr(0, mark.size()) == mark) s.remove_prefix(mark.size());
    return !s.empty() && s.find_first_not_of("0123456789.") == std::string_view::npos && s.front() != '.' && s.back() != '.';
}

std::string problem_of(const ModelInfo& m, const LevelInfo& l) {
    if (!m.runs) return "Needs BFuzed " + m.needs + ".";
    for (const FileInfo& f : l.files)
        if (f.needed && f.state == FileState::Missing) return "The " + f.title + " is missing.";
    if (l.state == LevelState::Damaged) return l.title + " is damaged.";
    return l.text.empty() ? l.title + " is not complete." : l.text + (l.text.back() == '.' ? "" : ".");
}

// What programs see of it before it is loaded, as far as its settings say so.
void shown(Level& l, const std::vector<std::string>& words) {
    if (const std::vector<std::string> name = config::values_given(words, "--alias"); !name.empty()) l.api_name = name.back();
    Json v;
    double tokens = 0.0;
    if (const std::vector<std::string> n = config::values_given(words, "--ctx-size"); !n.empty() && config::value_from(*config::option("max-seq"), n, v) && json_number(&v, tokens)) l.context = static_cast<int>(tokens);
    if (const std::vector<std::string> on = config::values_given(words, "--vision"); !on.empty()) l.vision = config::value_from(*config::option("vision"), on, v) && v.type == Json::Bool && v.b;
}

}  // namespace

LevelBook::LevelBook(LibraryModule& library, Timers& timers, std::string file) : library_(library), timers_(timers), file_(std::move(file)) {
    library_.on_change([this] { look(); });
    library_.level = [this](const std::string& id, JsonObject& level) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = own_.find(id);
        const Own o = at == own_.end() ? Own() : at->second;
        level("used", o.last > 0.0 ? Raw{json_text(o.last)} : Raw{"null"})("by_request", o.by_request)("nick", text_or_null(o.nick));
    };
}
LevelBook::~LevelBook() { stop(); }

std::shared_ptr<const LevelBook::Picture> LevelBook::picture() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return picture_;
}

void LevelBook::look() {
    const std::lock_guard<std::mutex> one(look_mu_);
    const std::shared_ptr<const bfuzed::Picture> files = library_.library().picture();
    std::map<std::string, Own> own;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        own = own_;
    }
    auto p = std::make_shared<Picture>();
    p->looked = files->looked > 0.0;
    // How each model may be written, also by the name that the user has given to it, and how the files of its levels are called: all in plain letters.
    std::map<std::string, std::vector<std::string>> ways, files_of;
    for (const ModelInfo& m : files->models) {
        std::vector<std::string>& w = ways[m.id] = plain_names(m);
        for (const LevelInfo& info : m.levels) {
            if (!info.here()) continue;
            Level l;
            l.family = m.id, l.level = info.id, l.id = m.id + "/" + info.id, l.name = m.title, l.number = info.id.substr(std::min<size_t>(6, info.id.size())), l.lossless = info.lossless;
            const Own& o = own[l.id];
            l.last = o.last, l.by_request = o.by_request, l.api = info.api, l.nick = o.nick;
            Start s;
            if (settings) settings(m.id, s);
            const bool suspected = library_.suspected(l.id);
            l.ready = info.ready() && m.runs && !suspected;
            if (!l.ready) l.problem = suspected && info.ready() ? l.title() + " is being verified." : problem_of(m, info);
            shown(l, s.words);
            uint64_t v = 1469598103934665603ull;
            for (const FileInfo& f : info.files) v = mix(mix(mix(v, f.path), std::to_string(f.bytes)), word(f.state));
            for (const std::string& w : s.words) v = mix(v, w);
            p->versions[l.id] = v;
            if (const std::string n = names::plain(l.api_name); !n.empty() && std::find(w.begin(), w.end(), n) == w.end()) w.push_back(n);
            for (const std::string& name : {file_name(info.model().path), file_name(info.model().name)})
                if (const std::string n = names::plain(name); !n.empty()) files_of[l.id].push_back(n);
            p->all.push_back(std::move(l));
        }
    }
    std::vector<std::string> as_listed;
    for (const Level& l : p->all) as_listed.push_back(l.id);
    std::stable_sort(p->all.begin(), p->all.end(), [](const Level& a, const Level& b) { return a.last > b.last; });
    for (const std::string& id : as_listed) p->listed.push_back(static_cast<size_t>(std::find_if(p->all.begin(), p->all.end(), [&](const Level& l) { return l.id == id; }) - p->all.begin()));

    // What a name stands for: whoever comes first has it. A nickname, which nothing else was called when it was given; the levels that are here, of several with one name the one that can be loaded, then the one used
    // last; the models; and last the levels that are not here, so that nothing else answers in their place.
    const auto level_word = [&](const ModelInfo& m, const LevelInfo& info, int at) {
        return Word{m.id, m.id + "/" + info.id, info.api, at, at >= 0 ? "" : info.state == LevelState::NeedsUpdate ? "needs a newer version of BFuzed" : "is not downloaded"};
    };
    const auto place_of = [&](const std::string& id) {
        const auto at = std::find_if(p->all.begin(), p->all.end(), [&](const Level& l) { return l.id == id; });
        return at == p->all.end() ? -1 : static_cast<int>(at - p->all.begin());
    };
    const auto call = [&](const ModelInfo& m, const LevelInfo& info, int at) {
        const Word w = level_word(m, info, at);
        const std::string level = names::plain(info.id), number = names::plain(names::number_of(info.id));
        for (const std::string& model : ways[m.id])
            for (const std::string& n : {level, number}) p->words.emplace(model + n, w);
        for (const std::string& n : {level, number}) p->words.emplace(n, w);
        for (const std::string& n : files_of[w.id]) p->words.emplace(n, w);
    };
    for (const ModelInfo& m : files->models)
        for (const LevelInfo& info : m.levels)
            if (const auto o = own.find(m.id + "/" + info.id); o != own.end() && !o->second.nick.empty()) p->words.emplace(names::plain(o->second.nick), level_word(m, info, place_of(o->first)));
    for (const bool ready : {true, false})
        for (size_t i = 0; i < p->all.size(); ++i)
            if (const Level& l = p->all[i]; l.ready == ready)
                if (const ModelInfo* const m = files->model(l.family))
                    if (const LevelInfo* const info = m->level(l.level)) call(*m, *info, static_cast<int>(i));
    for (const ModelInfo& m : files->models)
        for (const std::string& n : ways[m.id]) {
            p->words.emplace(n, Word{m.id, {}, m.api, -1, {}});
            p->models.push_back(n);
        }
    for (const ModelInfo& m : files->models)
        for (const LevelInfo& info : m.levels)
            if (!info.here()) call(m, info, -1);

    // Of those that are ready: the one that was loaded last. Nothing was ever loaded: the one that the page recommends, of the first model that has it here; else what comes next to it, of the first model that has any.
    const auto best = [&](const std::string& family, bool by_request) -> std::optional<Level> {
        const auto asked = [&](const Level& l) { return l.ready && (family.empty() || l.family == family) && (l.by_request || !by_request); };
        for (const Level& l : p->all)
            if (asked(l) && l.last > 0.0) return l;
        for (const bool recommended : {true, false})
            for (const ModelInfo& m : files->models) {
                const Advice a = library_.advice(m.id);
                for (const Level& l : p->all)
                    if (asked(l) && l.family == m.id && l.level == (recommended ? a.best : a.here)) return l;
            }
        return {};
    };
    p->best[""] = {best("", false), best("", true)};
    for (const ModelInfo& m : files->models) p->best[m.id] = {best(m.id, false), best(m.id, true)};
    {
        const std::lock_guard<std::mutex> lock(mu_);
        picture_ = std::move(p);
    }
    news_.notify_all();
    if (changed) changed();
}

void LevelBook::settings_changed() { look(); }

bool LevelBook::ever() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return std::any_of(own_.begin(), own_.end(), [](const auto& o) { return o.second.last > 0.0; });
}

std::vector<Level> LevelBook::all() const { return picture()->all; }

std::optional<Level> LevelBook::find(const std::string& id) const {
    const std::shared_ptr<const Picture> p = picture();
    for (const Level& l : p->all)
        if (l.id == id) return l;
    return {};
}

// The levels of this model that a request can have, and `more` behind them; the models that are here when there is none of it. Empty: there is nothing at all.
std::string LevelBook::here(const Picture& p, const std::string& family, const std::vector<std::string>& more) {
    constexpr size_t kNamed = 8;
    std::vector<std::string> all;
    for (const size_t i : p.listed)
        if (const Level& l = p.all[i]; l.ready && l.by_request && l.family == family) all.push_back(l.api);
    all.insert(all.end(), more.begin(), more.end());
    if (all.empty() && !family.empty())
        for (const size_t i : p.listed)
            if (const Level& l = p.all[i]; l.ready && l.by_request && std::find(all.begin(), all.end(), l.model_api()) == all.end()) all.push_back(l.model_api());
    std::string s;
    for (size_t i = 0; i < std::min(all.size(), kNamed); ++i) s += (i ? ", " : " Here: ") + all[i];
    if (all.size() > kNamed) s += " and " + std::to_string(all.size() - kNamed) + " more";
    return s.empty() ? s : s + ".";
}

Levels::Meaning LevelBook::meaning(const std::string& name, bool by_request) const {
    Meaning m;
    if (name.empty() || name.size() > kLongestName) return m;
    const std::shared_ptr<const Picture> p = picture();
    const auto find = [&](std::string_view s) {
        const auto at = p->words.find(names::plain(s));
        return at == p->words.end() ? nullptr : &at->second;
    };
    // The whole of it first, so a level wins over a preset of the same name; then without what stands behind its colons.
    std::string_view head = name, behind;
    const Word* w = find(head);
    for (size_t cut = 0; !w && (cut = head.rfind(':')) != std::string_view::npos && cut > 0; w = find(head)) {
        if (names::plain(head.substr(cut + 1)) != "latest") behind = std::string_view(name).substr(cut + 1);
        head = head.substr(0, cut);
    }
    std::string more(behind);
    bool level_like = false;                                  // "qwen4-35b-7.9": a level that there is not
    if (!w) {
        const std::string n = names::plain(name);
        more.clear();
        if (n.size() > 7 && n.compare(n.size() - 7, 7, ".bfuzed") == 0) w = find(file_name(name));
        for (auto at = p->models.begin(); !w && at != p->models.end(); ++at)
            if (n.compare(0, at->size(), *at) == 0 && a_number(std::string_view(n).substr(at->size()))) w = find(*at), more = n.substr(n.find_first_of("0123456789", at->size())), level_like = true;
        if (!w) return m;
    }
    if (w->id.empty() ? std::none_of(p->all.begin(), p->all.end(), [&](const Level& l) { return l.family == w->family; }) : w->at < 0)
        return m.no = w->api + " " + (w->why.empty() ? "is not downloaded" : w->why) + "." + here(*p, w->family), m;
    while (!more.empty() && more.front() == ' ') more.erase(0, 1);
    if (!more.empty() && (level_like || (is_preset && !is_preset(more)))) {
        std::vector<std::string> with;
        for (const std::string& name : presets ? presets() : std::vector<std::string>()) with.push_back(w->api + ":" + name);
        m.no = w->api + (w->id.empty() ? " has no level or preset \"" : " has no preset \"") + more + "\"." + here(*p, w->id.empty() ? w->family : "", with);
        return m;
    }
    m.preset = more;
    if (w->id.empty()) {
        m.family = w->family;
        if (const auto best = p->best.find(w->family); best != p->best.end()) m.level = by_request ? best->second.by_request : best->second.by_hand;
        if (m.level) return m;
        const Level *one = nullptr, *closed = nullptr;        // of it, that is here; that requests may not load
        for (const size_t i : p->listed)
            if (const Level& l = p->all[i]; l.family == w->family) one = one ? one : &l, closed = l.ready && !closed ? &l : closed;
        m.no = w->api + (closed ? " may not be loaded by requests. It can be allowed in Models." : " cannot be loaded: " + one->problem);
        return m;
    }
    m.level = p->all[static_cast<size_t>(w->at)];
    if (!m.level->ready) m.no = w->api + " cannot be loaded: " + m.level->problem;
    else if (by_request && !m.level->by_request) m.no = w->api + " may not be loaded by requests. It can be allowed in Models.";
    return m;
}

std::string LevelBook::id_of(const std::string& name) const {
    const std::shared_ptr<const Picture> p = picture();
    const auto at = name.size() > kLongestName ? p->words.end() : p->words.find(names::plain(name));
    return at == p->words.end() ? std::string() : at->second.id.empty() ? at->second.family : at->second.id;
}

void LevelBook::name_it(const std::string& id, std::vector<std::string>& words) const {
    if (!config::values_given(words, "--alias").empty()) return;
    if (const std::optional<Level> l = find(id)) words.insert(words.end(), {"--alias", l->api});
}

std::optional<Level> LevelBook::usual(bool by_request) const {
    const std::shared_ptr<const Picture> p = picture();
    const auto at = p->best.find("");
    return at == p->best.end() ? std::nullopt : by_request ? at->second.by_request : at->second.by_hand;
}

Levels::Coming LevelBook::coming() const { return on_its_way ? on_its_way() : Coming(); }

bool LevelBook::looked(double patience) const {
    std::unique_lock<std::mutex> lock(mu_);
    if (patience > 0.0) news_.wait_for(lock, std::chrono::duration<double>(patience), [this] { return picture_->looked; });
    return picture_->looked;
}

uint64_t LevelBook::version(const std::string& id) const {
    const std::shared_ptr<const Picture> p = picture();
    const auto at = p->versions.find(id);
    return at == p->versions.end() ? 0 : at->second;
}

LevelBook::Start LevelBook::check(const std::string& id) const {
    Start s;
    if (settings) settings(id.substr(0, id.find('/')), s);
    return s;
}

LevelBook::Start LevelBook::start(const std::string& id) {
    Start s;
    const size_t cut = id.find('/');
    const std::string family = id.substr(0, cut), level = cut == std::string::npos ? "" : id.substr(cut + 1);
    const EngineFiles files = library_.library().engine_files(family, level);
    if (files.why) return s.err = files.why.text, s;
    s.words = files.words;
    if (settings) settings(family, s);
    name_it(id, s.words);
    if (begins && s.err.empty()) begins(id);
    return s;
}

void LevelBook::loaded(const std::string& id, double seconds) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Own& o = own_[id];
        o.last = wall_now();
        if (seconds > 0.0) o.seconds = o.seconds > 0.0 ? 0.5 * (o.seconds + seconds) : seconds;                                // the first after a start of the computer reads from the drive, the next ones from the RAM
        saved_ = false;
        timers_.cancel(later_);
        later_ = timers_.after(kSaveAfter, [this] { save(); });
    }
    look();
    library_.touched();
    if (was_loaded) was_loaded(id, seconds);
}

double LevelBook::usual_seconds(const std::string& id) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto at = own_.find(id);
    return at == own_.end() ? 0.0 : at->second.seconds;
}

// ---- the file

void LevelBook::start() {
    std::string note;
    const Json j = read_own_json(file_, note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    if (const Json* levels = j.get("levels")) {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [id, x] : levels->o) {
            Own& o = own_[id];
            json_number(x.get("last"), o.last), json_number(x.get("seconds"), o.seconds), json_bool(x.get("by_request"), o.by_request);
            if (const Json* const nick = x.get("nick"); nick && nick->is_str()) o.nick = nick->s;
        }
    }
    look();
}

void LevelBook::stop() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        timers_.cancel(later_);
    }
    save();
}

void LevelBook::save() {
    JsonObject levels;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (saved_) return;
        saved_ = true;
        for (const auto& [id, o] : own_)
            if (o.last > 0.0 || !o.by_request || !o.nick.empty()) levels(id, JsonObject()("last", o.last)("seconds", o.seconds, 1)("by_request", o.by_request)("nick", text_or_null(o.nick)));
    }
    std::string err;
    if (!write_whole(file_, JsonObject()("version", 1)("levels", levels).str() + "\n", err)) console::warn("nicknames and use of the levels not saved: %s\n", console::reason(err));
}

std::vector<Route> LevelBook::routes() {
    std::vector<Route> r;
    for (const char* path : {"/v1/library/level", "/v1/library/requests"}) r.push_back({"POST", path, Right::Manage, [this](Asked& a) { change(a); }});
    return r;
}

// ---- the nickname

std::string LevelBook::nick_in_the_way(const std::string& id, const std::string& nick) const {
    const std::string n = names::plain(nick);
    if (!std::all_of(nick.begin(), nick.end(), names::sign) || n.empty()) return "A nickname has letters, digits, - _ and . only, without spaces.";
    if (nick.size() > names::kLongest) return "A nickname has at most " + std::to_string(names::kLongest) + " characters.";
    if (n == "latest" || n == "default") return "\"" + nick + "\" always means the level used last.";
    const std::shared_ptr<const Picture> p = picture();
    if (const auto w = p->words.find(n); w != p->words.end()) {
        std::string its;                                      // the nickname of the level that has this name
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (const auto o = own_.find(w->second.id); o != own_.end()) its = names::plain(o->second.nick);
        }
        if (w->second.id == id && n == its) return {};        // its own, written in another way
        const std::shared_ptr<const bfuzed::Picture> files = library_.library().picture();
        std::string family, level;
        shelf::split_id(w->second.id, family, level);
        const ModelInfo* const m = files->model(w->second.family);
        const LevelInfo* const l = m && !level.empty() ? m->level(level) : nullptr;
        return "\"" + nick + "\" is already the " + (n == its ? "nickname" : "name") + " of " + (l ? l->title : m ? m->title : w->second.api) + ".";
    }
    if (is_preset && is_preset(nick)) return "\"" + nick + "\" is already the name of a preset.";
    return {};
}

// A level by its id, or by any of its names; "on": may requests load it; "nick": its nickname, null for none. What is not said stays as it is.
void LevelBook::change(Asked& a) {
    std::string asked, family, level, id;
    for (const char* key : {"level", "id", "model"})
        if (asked.empty()) asked = a.text(key);
    if (shelf::split_id(asked, family, level)) {              // by its id also one that is not here: it keeps its nickname for the day on which it comes back
        const std::shared_ptr<const bfuzed::Picture> files = library_.library().picture();
        if (const LevelInfo* const info = files->level(family, level)) id = family + "/" + info->id;
    }
    if (id.empty())
        if (const Meaning means = meaning(asked); means.level) id = means.level->id;
    if (id.empty()) return a.refuse(404, "model_not_found", "There is no such level on this computer.", "level");
    const Json* const given = a.body.get("nick");
    std::string nick;
    if (given && given->type != Json::Null) {
        if (!given->is_str()) return a.refuse(400, "invalid_value", "nick: a name, or null for none.", "nick");
        nick = given->s;
        while (!nick.empty() && nick.back() == ' ') nick.pop_back();
        while (!nick.empty() && nick.front() == ' ') nick.erase(0, 1);
        if (const std::string no = nick.empty() ? "" : nick_in_the_way(id, nick); !no.empty()) return a.refuse(409, "invalid_name", no, "nick");
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        Own& o = own_[id];
        if (given) o.nick = nick;
        if (a.body.get("on")) o.by_request = a.flag("on", true);
        nick = o.nick;
        saved_ = false;
    }
    save();
    look();
    library_.touched();
    a.reply(JsonObject()("ok", true)("id", id)("nick", text_or_null(nick)));
}

}  // namespace bfuzed
