#include "server/downloads_module.hpp"

#include <algorithm>
#include <cctype>
#include <utility>

#include "platform/disk.hpp"
#include "server/model_names.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr double kFigures = 1.0, kFiguresFar = 5.0;           // seconds between two pictures with figures: for the page; for the tray, which shows percents
constexpr double kFinished = 3600.0;                          // seconds that a finished download stays on the list, unless its model is loaded or the program starts anew before. That it is there stands at its level

struct Carried {                                              // by a download, for this module (Wanted::note)
    std::string model, level;                                 // "qwen4-35b/BFuzed6.59", or "qwen4-35b" for a part alone
    bool load_after = false;
    std::string error;                                        // the file of the error when it has failed last
};

std::string text_of(const Carried& n) { return JsonObject()("model", n.model)("level", n.level)("load_after", n.load_after)("error", n.error).str(); }

bool read_note(const std::string& s, Carried& n) {
    Json j;
    std::string err;
    if (s.empty() || !json_parse(s, j, err) || j.type != Json::Obj) return false;
    if (const Json* v = j.get("model")) n.model = v->s;
    if (const Json* v = j.get("level")) n.level = v->s;
    if (const Json* v = j.get("load_after")) n.load_after = v->b;
    if (const Json* v = j.get("error")) n.error = v->s;
    return !n.model.empty();
}

std::string family_of(const std::string& model) { return model.substr(0, model.find('/')); }

// "BFuzed6.59" -> "6.59"
std::string number_of(const std::string& level) {
    const size_t at = level.find_first_of("0123456789");
    return at == std::string::npos ? level : level.substr(at);
}

// ---- names ----

struct Meant {
    const CatalogFamily* family = nullptr;
    const CatalogLevel* level = nullptr;                      // null: the family alone was named
};

// As names are compared: "qwen4-35b:6.59" is "Qwen 4 35B BFuzed6.59" and "qwen4-35b/BFuzed6.59".
std::string plain(const std::string& s) { return names::plain(s); }

// What `word` can mean: an id, a name with or without the level, a level alone ("BFuzed6.59", "6.59"), or the name of its file.
std::vector<Meant> meanings(const Catalog& c, const std::string& word) {
    std::vector<Meant> all;
    const std::string want = plain(word);
    for (const CatalogFamily& f : c.families) {
        const std::string names[] = {plain(names::of_model(f.id, f.api)), plain(f.id), plain(f.title), plain(f.name)};
        if (std::find(std::begin(names), std::end(names), want) != std::end(names) && !want.empty()) all.push_back({&f, nullptr});
        for (const CatalogLevel& l : f.levels) {
            bool hit = want == plain(l.file) || want + ".bfuzed" == plain(l.file);
            for (const std::string& level : {plain(l.id), number_of(l.id)}) {
                hit = hit || want == level;
                for (const std::string& name : names) hit = hit || want == name + level;
            }
            if (hit) all.push_back({&f, &l});
        }
    }
    return all;
}

// "a, b or c"
std::string listed(const std::vector<std::string>& words, const char* last) {
    std::string s;
    for (size_t i = 0; i < words.size(); ++i) s += (i == 0 ? "" : i + 1 < words.size() ? ", " : std::string(" ") + last + " ") + words[i];
    return s;
}

// "Qwen 4 35B has BFuzed16, 8.88, 7.89 and 6.59"
std::string levels_of(const CatalogFamily& f) {
    std::vector<std::string> all;
    for (const CatalogLevel& l : f.levels) all.push_back(all.empty() ? l.id : number_of(l.id));
    return f.title + " has " + listed(all, "and");
}

// The sentence for a word that means nothing: what there is instead, of the model that was named, or of all.
std::string nothing_means(const Catalog& c, const std::string& word) {
    if (word.empty()) return "Name the model that is to be downloaded.";
    const std::string want = plain(word);
    std::string named, all;
    for (const CatalogFamily& f : c.families) {
        for (const std::string& name : {plain(names::of_model(f.id, f.api)), plain(f.id), plain(f.title), plain(f.name)})
            if (!name.empty() && want.rfind(name, 0) == 0) named = levels_of(f) + ".";
        all += (all.empty() ? "" : "; ") + levels_of(f);
    }
    return "There is no '" + word + "'. " + (named.empty() ? all + "." : named);
}

JsonObject model_json(const CatalogFamily* f, const std::string& family, const std::string& level) {
    const CatalogLevel* const l = f && !level.empty() ? f->level(level) : nullptr;
    return JsonObject()("id", level.empty() ? family : family + "/" + level)("family", family)("name", f ? f->title : family)("level", text_or_null(level))("number", text_or_null(level.empty() ? "" : number_of(level)))(
        "lossless", l && l->lossless);
}

std::string drive_name(std::string root) {
    while (root.size() > 1 && (root.back() == '\\' || root.back() == '/')) root.pop_back();
    return root;
}

bool same_path(std::string a, std::string b) {
    a = disk::full_path(a), b = disk::full_path(b);
    for (std::string* s : {&a, &b}) {
        while (s->size() > 1 && (s->back() == '\\' || s->back() == '/')) s->pop_back();
#ifdef _WIN32
        for (char& c : *s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#endif
    }
    return a == b;
}

std::string upper_first(std::string s) {
    if (!s.empty()) s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    return s;
}

}  // namespace

DownloadsModule::DownloadsModule(Board& board, Notes& notes, Timers& timers, Options opt)
    : board_(board), notes_(notes), timers_(timers), opt_(std::move(opt)), downloads_({opt_.dir, opt_.sources.hosts, opt_.agent}, [this](const DownloadEvent& e) { heard(e); }) {}

DownloadsModule::~DownloadsModule() { stop(); }

// ---------------------------------------------------------------------------------------------------------------------
// From a level to the files it lacks
// ---------------------------------------------------------------------------------------------------------------------

DownloadsModule::Request DownloadsModule::read(const Asked& a) {
    Request r;
    r.model = a.text("model"), r.role = a.text("role"), r.folder = a.text("folder");
    if (r.model.empty()) r.model = a.param("model"), r.role = a.param("role");
    if (const Json* v = a.body.get("parts"); v && v->type == Json::Arr) {
        const std::vector<std::string> parts = a.list("parts");
        r.parts.emplace(parts.begin(), parts.end());
    }
    r.repair = a.flag("repair"), r.newer = a.flag("newer"), r.load_after = a.flag("load_after");
    return r;
}

// `c` has to live as long as `m`.
bool DownloadsModule::make(Asked& a, const Request& r, const Catalog& c, Made& m) const {
    const auto unknown = [&](const std::string& text) {
        a.refuse(404, "model_not_found", text, "model");
        return false;
    };
    std::vector<Meant> found = meanings(c, r.model);
    const bool part_alone = !r.role.empty() && r.role != kRoleModel;
    if (!part_alone) std::erase_if(found, [](const Meant& x) { return !x.level; });
    if (found.empty()) return unknown(nothing_means(c, r.model));
    if (std::any_of(found.begin(), found.end(), [&](const Meant& x) { return x.family != found[0].family; })) {
        std::vector<std::string> names;
        for (const Meant& x : found) names.push_back(x.family->title + (x.level ? " " + x.level->id : ""));
        return unknown("Several models have this level. Which one: " + listed(names, "or") + "?");
    }
    m.family = found[0].family, m.level = found[0].level;
    const std::shared_ptr<const Picture> picture = library ? library->picture() : nullptr;
    const ModelInfo* const model = picture ? picture->model(m.family->id) : nullptr;
    const LevelInfo* known = model && m.level ? model->level(m.level->id) : nullptr;
    if (!known && model && !model->levels.empty()) known = &model->levels.front();             // for the parts that all levels share
    m.first_level = m.level && (!model || std::none_of(model->levels.begin(), model->levels.end(), [](const LevelInfo& l) { return l.here(); }));

    const std::string usual = library ? library->models_folder() : "";
    m.folder = r.folder.empty() ? usual : r.folder;
    if (m.folder.empty()) {
        a.refuse(409, "no_folder", "There is no models folder.", "folder");
        return false;
    }
    m.other_folder = !usual.empty() && !same_path(m.folder, usual);
    if (picture && !m.other_folder)
        for (const FolderInfo& x : picture->folders)
            if (x.models && (x.state == FolderState::Away || x.state == FolderState::NoAnswer)) m.away = !x.instead.empty() ? x.instead : x.drive + (x.state == FolderState::Away ? " is not connected." : " does not answer.");
    const std::string own = m.other_folder || !library ? disk::join(m.folder, m.family->folder) : library->folder_for(m.family->id);

    const Carried note{m.level ? m.family->id + "/" + m.level->id : m.family->id, m.level ? m.level->id : "", r.load_after && m.level};
    m.wanted.id = m.level ? note.model : m.family->id + "/" + r.role;
    m.wanted.title = m.family->title + (m.level ? " " + m.level->id : "");
    m.wanted.note = text_of(note);
    m.wanted.repair = r.repair;

    // `here`: as the library has found it; null: it knows nothing of it
    const auto want = [&](const std::string& name, const std::string& role, const std::string& title, const std::string& about, uint64_t bytes, const std::string& sha256, const FileInfo* here, bool optional) {
        Made::Row row{role, title, about, bytes, false, optional, -1};
        const bool whole = here && here->state == FileState::Here;
        const bool broken = here && (here->state == FileState::Damaged || here->state == FileState::Incomplete) && !here->path.empty();
        if (r.repair ? !broken : whole && !(r.newer && here->newer)) {
            row.there = true;
            if (!r.repair) m.rows.push_back(row);
            return;
        }
        WantedFile f;
        f.urls = {m.family->url(opt_.sources.hub, name)};
        f.folder = own, f.name = name;
        f.bytes = bytes, f.sha256 = sha256;
        f.role = role, f.title = title;
        f.optional = role == "text";                          // a licence that cannot be had is no reason to have no model
        if (here && !here->path.empty() && (r.repair || (r.newer && here->newer))) {           // where it lies, under the name it has
            f.folder = disk::parent(here->path);
            f.name = here->path.substr(f.folder.size() + (f.folder.back() == '\\' || f.folder.back() == '/' ? 0 : 1));
            f.replace = true;
            if (r.repair && library)
                for (const Stretch& s : library->damage(here->path)) f.damaged.push_back({s.at, s.bytes});
        }
        row.file = static_cast<int>(m.wanted.files.size());
        m.wanted.files.push_back(std::move(f));
        if (role != "text") m.rows.push_back(row);
    };
    const auto part = [&](const CatalogFile& f) {
        want(f.name, f.role, f.title, f.about, f.bytes, f.sha256, known ? known->file(f.role) : nullptr, f.need == CatalogFile::Need::Optional);
    };
    if (!r.role.empty() && r.role != kRoleModel) {
        for (const CatalogFile& f : m.family->files)
            if (f.role == r.role) part(f);
    } else {
        if (!r.repair && !r.newer)                            // the licence and other small texts, once and first: a moment, and they lie beside the model
            for (const CatalogFile& f : m.family->files)
                if (f.need == CatalogFile::Need::WithFirst && !disk::there(disk::join(own, f.name))) want(f.name, "text", f.title, f.about, f.bytes, f.sha256, nullptr, false);
        for (const CatalogFile& f : m.family->files)          // what every level shares, then the level, then what it can do without
            if (f.need == CatalogFile::Need::Always) part(f);
        want(m.level->file, kRoleModel, m.level->id, m.level->about, m.level->bytes, m.level->sha256, known && known->id == m.level->id ? &known->model() : nullptr, false);
        for (const CatalogFile& f : m.family->files)
            if (f.need == CatalogFile::Need::Optional && (!r.parts || r.parts->count(f.role))) part(f);
            else if (f.need == CatalogFile::Need::Optional) {
                const FileInfo* const here = known ? known->file(f.role) : nullptr;
                m.rows.push_back({f.role, f.title, f.about, f.bytes, here && here->state == FileState::Here, true, -1});
            }
    }
    if (m.wanted.files.empty()) {
        a.refuse(409, "nothing_to_download", r.repair ? "Nothing of it is known to be damaged." : m.wanted.title + " is here already.");
        return false;
    }
    if (m.wanted.files.size() == 1 && !m.level) m.wanted.title = upper_first(m.wanted.files[0].title) + " of " + m.family->title;
    return true;
}

std::string DownloadsModule::plan(const Made& m) const {
    DownloadPlan p;
    if (m.away.empty()) p = downloads_.plan(m.wanted);
    else p.files.resize(m.wanted.files.size()), p.problems.push_back({DownloadReason::DriveGone, m.away, "", -1});             // nobody asks a drive that does not answer
    JsonArray files, problems, notes;
    for (const Made::Row& r : m.rows) {
        const DownloadPlan::File* const f = r.file >= 0 ? &p.files[static_cast<size_t>(r.file)] : nullptr;
        files(JsonObject()("role", r.role)("title", r.title)("about", text_or_null(r.about))("bytes", r.bytes)("have", f ? f->have : 0)("there", r.there || (f && f->there))("optional", r.optional)("by", text_or_null(f ? f->by : "")));
    }
    for (const DownloadProblem& x : p.problems) problems(JsonObject()("reason", word(x.reason))("text", x.text));
    for (const DownloadProblem& x : p.notes) notes(JsonObject()("reason", word(x.reason))("text", x.text));
    if (p.metered) notes(JsonObject()("reason", "metered")("text", "This connection is metered. " + Downloads::size_text(p.to_fetch) + " may cost money."));
    JsonObject o;
    o("model", model_json(m.family, m.family->id, m.level ? m.level->id : ""))("files", files)("bytes", p.bytes)("to_fetch", p.to_fetch)("folder", m.folder);
    if (p.drives.empty()) {
        o("drive", nullptr);
    } else {
        const DownloadPlan::Drive& d = p.drives.back();       // where the large ones go
        o("drive", JsonObject()("name", drive_name(d.root))("free", d.free > d.promised ? d.free - d.promised : 0)("after", d.after)("total", d.total)("system", d.system)("network", d.network));
    }
    const bool ask = m.first_level || !p.problems.empty() || p.metered || (m.first_level && !m.family->license.terms.empty());
    return o("problems", problems)("notes", notes)("metered", p.metered)("ask", ask).str();
}

// ---------------------------------------------------------------------------------------------------------------------
// Calls
// ---------------------------------------------------------------------------------------------------------------------

void DownloadsModule::add(Asked& a) {
    const Request r = read(a);
    const std::shared_ptr<const Catalog> c = catalog ? catalog() : nullptr;
    Made m;
    if (!c) return a.refuse(503, "not_ready", "The catalog of the models is not there yet.");
    if (r.repair && look_first && look_first(r.model, r.role, r.load_after)) return a.reply(JsonObject()("id", r.model)("state", "checking"), 202);
    if (!make(a, r, *c, m)) return;
    if (!m.away.empty()) return a.refuse(409, word(DownloadReason::DriveGone), m.away);
    DownloadProblem why;
    if (!downloads_.add(m.wanted, why)) return a.refuse(409, word(why.reason), why.text);
    if (m.other_folder && library) library->add(m.folder);    // so that it is found there
    if (r.load_after) load_after(m.wanted.id, true);
    if (a.flag("first")) downloads_.first(m.wanted.id, true);
    const std::optional<DownloadStatus> d = downloads_.status(m.wanted.id);
    put();
    a.reply(JsonObject()("id", m.wanted.id)("state", word(d ? d->state : DownloadState::Queued)));
}

void DownloadsModule::repair(const std::string& model, const std::string& role, bool load_after) {
    class Nobody : public Conn {
    public:
        std::string all;
        using Conn::send;
        bool send(const char* data, size_t n) override { return all.append(data, n), true; }
        bool peer_closed() override { return false; }
    } nobody;
    const HttpRequest request;
    const Caller here;
    Asked a{request, nobody, here, "/v1/downloads/add", {}, {}, {}};
    std::string err;
    json_parse(JsonObject()("model", model)("role", role)("repair", true)("load_after", load_after).str(), a.body, err);
    add(a);
    Json answer;
    if (const size_t at = nobody.all.find("\r\n\r\n"); at != std::string::npos) json_parse(nobody.all.substr(at + 4), answer, err);
    const Json* const why = answer.get("error");
    if (why && why->get("message")) notes_.tell("repair-" + model, why->get("message")->s, "#models");
}

// Only one of them can have it.
void DownloadsModule::load_after(const std::string& id, bool on) {
    for (const DownloadStatus& d : downloads_.status()) {
        Carried n;
        if (!read_note(d.note, n)) continue;
        const bool want = on && d.id == id && !n.level.empty();
        if (n.load_after == want || (!on && d.id != id)) continue;
        n.load_after = want;
        downloads_.set_note(d.id, text_of(n));
    }
}

std::vector<Route> DownloadsModule::routes() {
    // `f(id)`; without an id `all`
    const auto each = [this](std::function<bool(const std::string&)> f, std::function<void()> all) {
        return [this, f, all](Asked& a) {
            const std::string id = a.text("id");
            if (id.empty() && all) all();
            else if (!f(id)) return a.refuse(404, "not_here", "There is no such download, or this cannot be done with it now.", "id");
            put();                                            // whoever asks for the topic after his answer finds it done
            a.reply("{}");
        };
    };
    return {
        {"POST", "/v1/downloads/plan", Right::Manage, [this](Asked& a) {
            const std::shared_ptr<const Catalog> c = catalog ? catalog() : nullptr;
            Made m;
            if (!c) return a.refuse(503, "not_ready", "The catalog of the models is not there yet.");
            if (make(a, read(a), *c, m)) a.reply(plan(m));
        }},
        {"POST", "/v1/downloads/add", Right::Manage, [this](Asked& a) { add(a); }},
        {"POST", "/v1/downloads/pause", Right::Manage, each([this](const std::string& id) { return downloads_.pause(id); }, [this] { downloads_.pause_all(); })},
        {"POST", "/v1/downloads/resume", Right::Manage, each([this](const std::string& id) { return downloads_.resume(id); }, [this] { downloads_.resume_all(); })},
        {"POST", "/v1/downloads/discard", Right::Manage, each([this](const std::string& id) { return downloads_.discard(id); }, {})},
        {"POST", "/v1/downloads/first", Right::Manage, [this](Asked& a) {
            if (!downloads_.first(a.text("id"), a.flag("alone"))) return a.refuse(404, "not_here", "There is no such download, or this cannot be done with it now.", "id");
            a.reply("{}");
        }},
        // for as long as something has the right of way (a game): they stand still, and go on afterwards; what the user has paused stays paused
        {"POST", "/v1/downloads/hold", Right::Manage, [this](Asked& a) { downloads_.hold(a.flag("on", true)), a.reply("{}"); }},
        {"POST", "/v1/downloads/limit", Right::Manage, [this](Asked& a) {
            const std::optional<double> v = a.number("limit");
            if (!v || *v < 0 || *v > 1e12) return a.refuse(400, "invalid_value", "The limit is a number of bytes a second; 0: none.", "limit");
            const uint64_t limit = static_cast<uint64_t>(*v);
            downloads_.set_limit(limit);
            if (!keep_limit || !keep_limit(limit)) {
                std::string err;
                if (!write_whole(disk::join(opt_.dir, "limit.json"), JsonObject()("limit", limit).str() + "\n", err)) console::warn("speed limit of downloads not saved: %s\n", console::reason(err));
            }
            put();
            a.reply("{}");
        }},
        {"POST", "/v1/downloads/load_after", Right::Manage, [this](Asked& a) {
            if (!downloads_.status(a.text("id"))) return a.refuse(404, "not_here", "There is no such download.", "id");
            load_after(a.text("id"), a.flag("on", true));
            a.reply("{}");
        }},
        {"GET", "/v1/downloads/command", Right::Manage, [this](Asked& a) {
            const std::shared_ptr<const Catalog> c = catalog ? catalog() : nullptr;
            Made m;
            if (!c) return a.refuse(503, "not_ready", "The catalog of the models is not there yet.");
            if (!make(a, read(a), *c, m)) return;
            std::string text;
            for (const WantedFile& f : m.wanted.files)
                if (!f.optional) text += (text.empty() ? "" : "\n") + by_hand(f);
            a.reply(JsonObject()("text", text));
        }}};
}

// ---------------------------------------------------------------------------------------------------------------------
// What happens
// ---------------------------------------------------------------------------------------------------------------------

void DownloadsModule::start() {
    std::string note;
    const Json kept = read_own_json(disk::join(opt_.dir, "limit.json"), note);
    if (const Json* v = kept.type == Json::Obj && !keep_limit ? kept.get("limit") : nullptr; v && v->type == Json::Num) downloads_.set_limit(std::strtoull(v->s.c_str(), nullptr, 10));
    for (const char* topic : {"downloads", "glance"})
        board_.on_wanted(topic, [this](const std::string&, bool on) {
            if (on) tick();
        });
    downloads_.start();
    put_away([](const DownloadStatus&, const std::string&) { return true; });
    for (const DownloadStatus& d : downloads_.status()) tell(d);
    keep_awake();
    put();
    if (library) adopting_ = std::thread([this] { adopt(); });
}

void DownloadsModule::stop() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (std::exchange(over_, true)) return;
        timers_.cancel(timer_);
        timers_.cancel(old_);
    }
    if (adopting_.joinable()) adopting_.join();
    downloads_.stop();
}

// Half files that lie in the models folder and are on no list (it was lost, or the folder came from another computer): they stand among the downloads, paused, and the user says what becomes of them.
void DownloadsModule::adopt() {
    for (int i = 0; i < 50 && !library->wait(0.2); ++i) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (over_) return;
    }
    library_changed();
    const std::shared_ptr<const Catalog> c = catalog ? catalog() : nullptr;
    for (Wanted w : downloads_.left_behind(library->models_folder())) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (over_) return;
        }
        WantedFile& f = w.files[0];
        Carried n;
        if (c)
            for (const CatalogFamily& family : c->families) {
                for (const CatalogLevel& l : family.levels)
                    if (l.sha256 == f.sha256) n = {family.id + "/" + l.id, l.id, false}, w.id = n.model, w.title = family.title + " " + l.id, f.title = l.id;
                for (const CatalogFile& x : family.files)
                    if (x.sha256 == f.sha256 && !x.sha256.empty()) n = {family.id, "", false}, w.id = family.id + "/" + x.role, w.title = upper_first(x.title) + " of " + family.title, f.title = x.title;
            }
        if (!n.model.empty()) w.note = text_of(n);
        if (f.title.empty()) f.title = f.name;
        if (downloads_.status(w.id)) continue;
        DownloadProblem why;
        if (!downloads_.add(w, why, true)) console::detail("A half download in '%s' cannot go on: %s\n", f.folder.c_str(), console::reason(why.text));
    }
}

// The line of a download that is done goes when its files were deleted or have gone elsewhere, unless its level is whole all the same.
void DownloadsModule::library_changed() {
    put_away([this](const DownloadStatus& d, const std::string& level) {
        if (std::all_of(d.files.begin(), d.files.end(), [](const FileStatus& f) { return f.state != DownloadState::Done || disk::there(f.path); })) return false;
        const std::shared_ptr<const Picture> p = library ? library->picture() : nullptr;
        const ModelInfo* const m = p ? p->model(family_of(level)) : nullptr;
        const LevelInfo* const l = m && level.find('/') != std::string::npos ? m->level(level.substr(level.find('/') + 1)) : nullptr;
        return !l || !l->ready();
    });
}

void DownloadsModule::put_away(const std::function<bool(const DownloadStatus&, const std::string&)>& whom) {
    for (const DownloadStatus& d : downloads_.status()) {
        Carried n;                                            // (what others have asked for is theirs)
        if (d.state == DownloadState::Done && read_note(d.note, n) && whom(d, n.model)) downloads_.discard(d.id);
    }
}

void DownloadsModule::put_away_old() {
    double next = 0.0;
    put_away([&](const DownloadStatus& d, const std::string&) {
        const double left = d.ended + rule_time(kFinished) - wall_now();
        if (left > 0.0) next = next > 0.0 ? std::min(next, left) : left;
        return left <= 0.0;
    });
    const std::lock_guard<std::mutex> lock(mu_);
    timers_.cancel(old_);
    if (next > 0.0 && !over_) old_ = timers_.after(next + 1.0, [this] { put_away_old(); });
}

void DownloadsModule::engine(const std::string& level, bool loads, bool loaded) {
    const std::lock_guard<std::mutex> lock(engine_mu_);
    if (const std::string before = std::exchange(loaded_, loaded ? level : ""); loaded && before != level) put_away([&](const DownloadStatus&, const std::string& mine) { return mine == level; });
    if (read_for_ == (loads ? level : "")) return;
    read_for_ = loads ? level : "";
    for (const std::string& path : std::exchange(read_, {})) downloads_.drive_busy(path, false);
    if (!loads || !library || level.find('/') == std::string::npos) return;
    for (const auto& [role, path] : library->engine_files(family_of(level), level.substr(level.find('/') + 1)).paths) read_.push_back(path), downloads_.drive_busy(path, true);
}

void DownloadsModule::keep_awake() {
    const bool on = downloads_.active();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (awake_ == on) return;
        awake_ = on;
    }
    if (awake) awake(on);
}

void DownloadsModule::heard(const DownloadEvent& e) {
    std::optional<DownloadStatus> d = downloads_.status(e.id);
    Carried n;
    const bool ours = d && read_note(d->note, n);
    if (e.kind == DownloadEvent::FileDone && library) library->look(e.path);
    const std::string name = d && library ? typed(*library->picture(), d->title) : std::string(), &called = name.empty() && d ? d->title : name;                 // as somebody types it
    if (e.kind == DownloadEvent::Done && ours) {
        console::say("downloaded %s\n", console::ours(called));
        std::vector<Note::Key> keys;
        if (!n.level.empty() && !n.load_after) {
            Note::Key k;
            k.what = Note::Key::Call, k.text = "Load", k.to = "/v1/load", k.body = JsonObject()("model", n.model)("wait", false).str();
            keys.push_back(std::move(k));
        }
        notes_.tell("came-" + d->id, d->title + " is downloaded.", "#models/" + family_of(n.model), std::move(keys));
        if (n.load_after && load) load(n.model);
    }
    if (e.kind == DownloadEvent::Done) put_away_old();
    if (e.kind == DownloadEvent::Changed && d) console::detail("Download of %s: %s%s%s%s%s\n", console::ours(d->title), word(d->state), d->reason == DownloadReason::None ? "" : ", ", word(d->reason), d->detail.empty() ? "" : ": ", d->detail.c_str());
    if (e.kind == DownloadEvent::Failed && d) {
        const bool more = !d->detail.empty() && d->text.find(d->detail) == std::string::npos;
        const console::Together with_its_file;
        console::warn("download of %s stopped: %s\n", console::ours(called), console::reason(d->text));
        if (more) console::detail("  %s\n", d->detail.c_str());
        if (ours) {
            const bool damaged = d->reason == DownloadReason::Damaged || d->reason == DownloadReason::DamagedThere;
            n.error = fault && is_fault(d->reason) ? fault(damaged ? "Damaged download" : "Download failed", d->text, d->detail, d->title) : "";
            d->note = text_of(n);
            downloads_.set_note(d->id, d->note);
        }
    }
    if (d) {
        tell(*d);
    } else {
        take_note(e.id);
    }
    keep_awake();
    put();
    look_later();
    for (const auto& f : hearers_) f(e);
}

// What the user has to know although he looks elsewhere.
void DownloadsModule::tell(const DownloadStatus& d) {
    Carried ours;
    if (!read_note(d.note, ours)) return;                     // whoever has asked for it says what there is to say
    const std::string id = "download-" + d.id;
    if (d.state != DownloadState::Failed && !(d.state == DownloadState::Waiting && d.reason == DownloadReason::Full)) return take_note(d.id);
    Note note;
    note.kind = d.state == DownloadState::Failed ? "download_failed" : "drive_full";
    note.rank = Note::Rank::Waits;
    note.text = d.state == DownloadState::Failed ? "The download of " + d.title + " has stopped. " + d.text : d.text;
    Note::Key show;
    show.text = "Show", show.to = "#models/downloads";
    note.keys = {show};
    if (d.state == DownloadState::Failed) note.error = ours.error;
    note.notify = true;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        noted_.insert(d.id);
    }
    notes_.put(id, std::move(note));
}

void DownloadsModule::take_note(const std::string& id) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!noted_.erase(id)) return;
    }
    notes_.take("download-" + id);
}

// ---------------------------------------------------------------------------------------------------------------------
// The topic
// ---------------------------------------------------------------------------------------------------------------------

void DownloadsModule::put() {
    const std::lock_guard<std::mutex> one(put_mu_);
    const std::shared_ptr<const Catalog> c = catalog ? catalog() : nullptr;
    JsonObject items;
    double speed = 0.0;
    int order = 0;
    for (const DownloadStatus& d : downloads_.status()) {
        Carried n;
        const bool ours = read_note(d.note, n), moves = d.state == DownloadState::Running;
        speed += d.speed;
        JsonArray files;
        for (const FileStatus& f : d.files)
            if (ours && f.role != "text")
                files(JsonObject()("name", f.name)("title", f.title.empty() ? f.name : f.title)("role", f.role)("bytes", f.bytes)("done", f.done)("state", word(f.state))("by", text_or_null(f.by)));
        const CatalogFamily* const family = c && ours ? c->family(family_of(n.model)) : nullptr;
        JsonObject o;
        o("order", order++)("title", family ? family->title : d.title);
        if (ours) o("model", model_json(family, family_of(n.model), n.level));
        else o("model", nullptr);
        o("state", word(d.state))("reason", text_or_null(word(d.reason)))("text", d.text)("detail", text_or_null(d.detail))("error", text_or_null(d.state == DownloadState::Failed ? n.error : ""))("bytes", d.bytes)("done", d.done);
        if (moves) o("speed", d.speed, 0);
        else o("speed", nullptr);
        o("left", d.left)("checked", d.state == DownloadState::Checking ? std::optional<double>(d.checked) : std::nullopt)("retry", d.retry);
        if (d.reason == DownloadReason::Full) o("missing", d.missing);
        else o("missing", nullptr);
        items(d.id, o("drive", text_or_null(d.drive))("added", d.added)("load_after", n.load_after)("files", files));
    }
    bool on = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        on = awake_;
    }
    board_.put("downloads", JsonObject()("speed", speed, 0)("limit", downloads_.limit())("awake", on && (!stays_awake || stays_awake()))("items", items).str());
}

void DownloadsModule::tick() {
    put();
    look_later();
}

void DownloadsModule::look_later() {
    const bool near = board_.wanted("downloads"), far = board_.wanted("glance");
    if (!near && !far) return;
    const std::vector<DownloadStatus> all = downloads_.status();
    if (std::none_of(all.begin(), all.end(), [](const DownloadStatus& d) { return d.state == DownloadState::Running || d.state == DownloadState::Checking || d.retry; })) return;
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_ || timer_) return;
    timer_ = timers_.after(near ? kFigures : kFiguresFar, [this] {
        {
            const std::lock_guard<std::mutex> l(mu_);
            timer_ = 0;
            if (over_) return;
        }
        tick();
    });
}

}  // namespace bfuzed
