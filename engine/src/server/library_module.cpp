#include "server/library_module.hpp"

#include <algorithm>
#include <sstream>

#include "server/library_parts.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr const char* kRepair = "try: Repair, in the interface under Models";

// "qwen4-35b/BFuzed6.59", or "qwen4-35b" and a level beside it.
void name_level(Asked& a, std::string& family, std::string& level) {
    family = a.text("model");
    level = a.text("level");
    if (std::string f, l; shelf::split_id(family, f, l)) family = f, level = l;
}

int status_of(const Refusal& r) {
    return r.reason == "cannot_save" || r.reason == "system" ? 500 : r.reason == "unknown" || r.reason == "not_known" || r.reason == "not_there" ? 404 : r.reason == "no_path" ? 400 : 409;
}
bool refused(Asked& a, const Refusal& r) {
    if (r) a.refuse(status_of(r), r.reason, r.text);
    return static_cast<bool>(r);
}
void done(Asked& a, const Refusal& r) { if (!refused(a, r)) a.reply(JsonObject()("ok", true)); }

}  // namespace

LibraryModule::LibraryModule(Board& board, Timers& timers, Notes& notes, Options opt) : board_(board), timers_(timers), notes_(notes), catalog_(opt.catalog ? opt.catalog : packaged_catalog()) {
    LibraryOptions o = own_library(opt.named, catalog_);
    o.used = [this](const std::string& path) { return used ? used(path) : LibraryOptions::Use::Free; };
    library_ = std::make_unique<Library>(std::move(o), [this](const LibraryEvent& e) { heard(e); });
    board_.on_wanted("library", [this](const std::string&, bool wanted) {
        if (!wanted) return;
        library_->somebody_looks();
        tick();
    });
}

LibraryModule::~LibraryModule() { stop(); }

void LibraryModule::start() {
    library_->start();
    put();
}

void LibraryModule::stop() {
    std::vector<std::thread> threads;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (over_) return;
        over_ = true;
        timers_.cancel(timer_);
        threads.swap(threads_);
    }
    for (std::thread& t : threads) t.join();
    library_->stop();
}

void LibraryModule::set_catalog(std::shared_ptr<const Catalog> c) {
    {
        const std::lock_guard<std::mutex> lock(put_mu_);
        catalog_ = c;
    }
    library_->set_catalog(std::move(c));
    put();
}

void LibraryModule::touched() { put(); }

void LibraryModule::engine(const std::string& id, bool loads) {
    std::vector<Doomed> now;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (id == engine_ && loads == loads_) return;
        if (id != engine_ || loads) now.swap(doomed_);        // the one that had their files has ended
        engine_ = id, loads_ = loads;
    }
    std::string family, level;
    shelf::split_id(id, family, level);
    library_->engine(family, level, loads);
    for (Doomed& d : now) erase_now(std::move(d));
}

Advice LibraryModule::advice(const std::string& family) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto at = advice_.find(family);
    return at == advice_.end() ? Advice{} : at->second;
}

// ---- the topic

void LibraryModule::put(bool changed) {
    std::map<std::string, Advice> now;
    {
        const std::lock_guard<std::mutex> lock(put_mu_);
        Beside b;
        if (room) b.room = room();
        b.catalog = catalog_;
        b.level = level;
        b.jobs = library_->jobs();
        const std::shared_ptr<const Picture> p = library_->picture();
        look_at_folder(*p);
        for (const ModelInfo& m : p->models) now[m.id] = bfuzed::advice(m, b);
        board_.put("library", to_json(*p, b));
        const std::lock_guard<std::mutex> inner(mu_);
        changed = changed || now != advice_;
        advice_ = std::move(now);
    }
    if (changed)
        for (const auto& f : hearers_) f();
}

void LibraryModule::tick(bool changed) {
    put(changed);
    const std::lock_guard<std::mutex> lock(mu_);
    timers_.cancel(timer_);
    if (!over_ && board_.wanted("library") && (library_->picture()->copying || library_->active())) timer_ = timers_.after(1.0, [this] { tick(); });
}

void LibraryModule::look_at_folder(const Picture& p) {
    if (p.folders.empty() || p.looked == 0.0) return;
    const FolderInfo& f = p.folders[0];
    if (f.state != FolderState::Away && f.state != FolderState::NoAnswer) return notes_.take("models_folder");
    Note n;
    n.rank = Note::Rank::Broken;
    n.kind = "models_folder";
    n.text = f.instead.empty() ? "The models folder is on " + f.drive + (f.state == FolderState::Away ? ", which is not connected." : ", which does not answer.") : "The models folder cannot be used: " + f.instead;
    n.keys = {{Note::Key::Go, "Show", "#models", {}}};
    notes_.put("models_folder", n);
}

void LibraryModule::heard(const LibraryEvent& e) {
    switch (e.kind) {
        case LibraryEvent::Changed: break;
        case LibraryEvent::Came: case LibraryEvent::Gone: {
            console::detail("%s (%s)\n", console::ours(e.text), e.path.c_str());
            const bool came = e.kind == LibraryEvent::Came;
            if (came && used && used(e.path) == LibraryOptions::Use::Download) break;       // the downloads tell it, with the same id
            const std::shared_ptr<const Picture> p = library_->picture();
            const LevelInfo* const l = e.level.empty() ? nullptr : p->level(e.family, e.level);
            const std::string id = shelf::level_id(e.family, e.level.empty() ? e.role : e.level);
            std::vector<Note::Key> keys;
            if (came && l && l->ready()) keys.push_back({Note::Key::Call, "Load", "/v1/load", JsonObject()("model", id)("wait", false).str()});
            notes_.tell((came ? "came-" : "gone-") + id, e.text, "#models/" + e.family, std::move(keys), !came);
            break;
        }
        case LibraryEvent::Job: {
            std::optional<JobStatus> now;                     // empty: it was taken off the list
            for (JobStatus& j : library_->jobs())
                if (j.id == e.id) now = std::move(j);
            if (now && now->state != JobState::Done && now->state != JobState::Failed) break;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                if (!ended_.insert(e.id).second) break;       // the word that it began may come when it has ended already
            }
            if (looked_at(e.id, now)) return tick(true);      // one sentence for all files, and the level can be loaded again
            if (!now) break;
            const std::string text = now->title + ": " + now->text;
            const Called what = called(now->title);
            if (now->state == JobState::Failed) console::warn("%s not %s: %s\n", what.line(), now->kind == JobStatus::Move ? "moved" : "verified", console::instead(now->text, now->reason));
            else if (now->damaged) console::warn("%s is damaged (%s)\n", what.line(), console::ours(shelf::size_words(now->damaged))), console::hint(kRepair);
            else if (now->kind == JobStatus::Verify) console::detail("verified %s: %s\n", what.line(), console::ours(now->text));
            else console::detail("moved %s: %s\n", what.line(), now->text.c_str());
            notes_.tell("library-" + now->id, text, "#models");
            break;
        }
    }
    tick(e.kind != LibraryEvent::Job);
}

// ---- what a load has found damaged

void LibraryModule::suspect(const std::string& id) {
    Doubt d;
    d.model = id;
    if (doubt(std::move(d))) tick(true);
}

bool LibraryModule::suspected(const std::string& id) const {
    const std::lock_guard<std::mutex> lock(mu_);
    return std::any_of(doubts_.begin(), doubts_.end(), [&](const Doubt& d) { return d.model == id; });
}

bool LibraryModule::look_first(const std::string& model, const std::string& role, bool load_after) {
    Doubt d;
    d.model = model, d.role = role == kRoleModel ? "" : role;
    d.repair = true, d.load_after = load_after;
    if (std::string f, l; d.role.empty() && !shelf::split_id(model, f, l))                  // a name
        if (const std::vector<Library::Named> named = library_->named(model); !named.empty()) d.model = shelf::level_id(named[0].family, named[0].level);
    if (!doubt(std::move(d))) return false;
    tick(true);
    return true;
}

bool LibraryModule::doubt(Doubt d) {
    std::string family = d.model, level;
    shelf::split_id(d.model, family, level);
    const std::shared_ptr<const Picture> p = library_->picture();
    const ModelInfo* const m = p->model(family);
    const LevelInfo* const l = !m || m->levels.empty() ? nullptr : level.empty() ? &m->levels[0] : m->level(level);
    if (!l || (d.role.empty() && l->model().state != FileState::Here)) return false;
    const std::lock_guard<std::mutex> lock(mu_);              // held until all checks are on the list: one may end at once
    for (Doubt& x : doubts_)
        if (x.model == d.model && x.role == d.role) return x.repair = x.repair || d.repair, x.load_after = x.load_after || d.load_after, true;
    std::vector<std::string> paths;
    for (const FileInfo& f : l->files) {
        if (!d.role.empty() ? f.role != d.role : level.empty()) continue;
        if (f.state == FileState::Damaged || f.state == FileState::Incomplete) return false;
        if (f.state == FileState::Here && f.by != FoundBy::Program) paths.push_back(f.path);
        if (d.title.empty()) d.title = f.role == kRoleModel ? l->title : f.title + " of " + m->title;
    }
    for (const std::string& path : paths) {
        Refusal why;
        if (const std::string id = library_->verify(path, why); !id.empty()) d.jobs.insert(id);
    }
    if (d.jobs.empty()) return false;
    console::detail("%s is checked: a load has found something damaged.\n", console::ours(d.title));
    doubts_.push_back(std::move(d));
    return true;
}

const char* LibraryModule::Called::line() const { return ours ? console::ours(name) : name.c_str(); }

LibraryModule::Called LibraryModule::called(const std::string& title) const {
    std::string name = typed(*library_->picture(), title);
    const bool known = !name.empty();
    return {known ? std::move(name) : title, known};
}

bool LibraryModule::looked_at(const std::string& job, const std::optional<JobStatus>& end) {
    bool one_of_these = false;
    std::vector<Doubt> over;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (auto at = doubts_.begin(); at != doubts_.end();) {                             // (a file may be in several: the PLE)
            if (!at->jobs.erase(job)) { ++at; continue; }
            one_of_these = true;
            at->damaged = at->damaged || (end && end->damaged);
            if (end && end->state == JobState::Failed) at->failed = end->title + ": " + end->text, at->why = end->reason;
            if (end && !at->jobs.empty()) { ++at; continue; }
            if (end) over.push_back(std::move(*at));
            at = doubts_.erase(at);
        }
    }
    for (const Doubt& d : over) {
        std::string family = d.model, level;
        shelf::split_id(d.model, family, level);
        if (d.damaged) {
            if (d.repair && repair) console::warn("%s is damaged, repairing it\n", called(d.title).line()), repair(d.model, d.role, d.load_after);
            else console::warn("%s is damaged\n", called(d.title).line()), console::hint(kRepair);
            continue;
        }
        const std::string text = d.failed.empty() ? d.title + " has no errors on the disk. If it happens again, test the RAM of this computer." : d.failed;
        std::vector<Note::Key> keys;
        if (d.failed.empty() && !level.empty()) keys.push_back({Note::Key::Call, "Load", "/v1/load", JsonObject()("model", d.model)("wait", false).str()});
        if (d.failed.empty()) console::warn("%s has no errors on the drive; if it fails to load again, test the RAM\n", called(d.title).line());
        else console::warn("%s not verified: %s\n", called(d.title).line(), console::instead(d.failed, d.why));
        notes_.tell("checked-" + d.model, text, "#models/" + family, std::move(keys));
    }
    return one_of_these;
}

// ---- the routes

DeletePlan LibraryModule::plan_of(Asked& a) const {
    std::vector<std::string> paths = a.list("paths");
    if (paths.empty() && !a.text("path").empty()) paths.push_back(a.text("path"));
    if (!paths.empty()) return library_->plan_delete(paths);
    std::string family, level;
    name_level(a, family, level);
    const std::string role = a.text("role");
    return library_->plan_delete(family, level, role == kRoleModel ? "" : role);
}

void LibraryModule::erase_now(Doomed d) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_) return;
    threads_.emplace_back([this, d = std::move(d)] {
        Refusal r;
        for (int tries = 0; tries < 20; ++tries) {            // the files of a program that has just ended may be held for a moment longer
            r = library_->erase(d.paths);
            if (r.reason != "held") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        if (!r) return;
        const std::string text = d.title + " was not deleted" + (r.reason == "loaded" ? ": a model that uses it was loaded again." : ". " + r.text);
        console::warn("%s not deleted: %s\n", called(d.title).line(), r.reason == "loaded" ? "a model that uses it was loaded again" : console::instead(r.text, r.reason));
        notes_.tell("library-delete", text, "#models");
    });
}

std::vector<Route> LibraryModule::routes() {
    const auto manage = [](const char* method, const char* path, std::function<void(Asked&)> f) { return Route{method, path, Right::Manage, std::move(f)}; };
    const auto files_of = [](const DeletePlan& p) {
        std::vector<std::string> paths;
        for (const DeletePlan::File& f : p.files) paths.push_back(f.path);
        return paths;
    };
    return {
        manage("GET", "/v1/library", [this](Asked& a) { put(); a.reply(board_.get("library")); }),
        manage("POST", "/v1/library/refresh", [this](Asked& a) {
            if (refreshed) refreshed();
            a.reply(to_json(library_->refresh()));
        }),
        manage("POST", "/v1/library/add", [this](Asked& a) {
            const Added r = library_->add(a.text("path"));
            if (!refused(a, r.why)) a.reply(to_json(r));
        }),
        manage("POST", "/v1/library/choose", [this](Asked& a) {
            std::string family, level;
            name_level(a, family, level);
            done(a, library_->choose(family, a.text("role"), a.text("path")));
        }),
        manage("POST", "/v1/library/auto", [this](Asked& a) {
            std::string family, level;
            name_level(a, family, level);
            done(a, library_->automatic(family, a.text("role"), level));
        }),
        manage("POST", "/v1/library/folders", [this](Asked& a) { done(a, library_->set_folders(a.list("set"))); }),
        manage("POST", "/v1/library/models_folder", [this](Asked& a) { done(a, library_->set_models_folder(a.text("path"))); }),
        manage("POST", "/v1/library/forget", [this](Asked& a) { done(a, library_->forget(a.text("path"))); }),
        manage("POST", "/v1/library/show", [this](Asked& a) {
            if (!a.who.local) return a.refuse(403, "forbidden", "Folders are opened only for somebody at this computer.");
            done(a, library_->show(a.text("path")));
        }),
        manage("POST", "/v1/library/verify", [this, files_of](Asked& a) {
            const DeletePlan p = plan_of(a);
            std::vector<std::string> ids;
            Refusal why = p.files.empty() ? p.why : Refusal{};
            for (const std::string& path : files_of(p)) {
                Refusal r;
                const std::string id = library_->verify(path, r);
                if (!id.empty()) ids.push_back(id);
                else if (!why) why = r;
            }
            if (ids.empty()) return refused(a, why) ? void() : a.refuse(404, "not_known", "There is nothing to check.");
            a.reply(JsonObject()("ok", true)("jobs", ids));
        }),
        manage("POST", "/v1/library/delete/plan", [this](Asked& a) { a.reply(to_json(plan_of(a))); }),
        manage("POST", "/v1/library/delete", [this, files_of](Asked& a) {
            const DeletePlan p = plan_of(a);
            if (refused(a, p.why)) return;
            const std::string title = p.files.size() == 1 ? p.files[0].title : std::to_string(p.files.size()) + " files";
            const JsonObject said = JsonObject()("ok", true)("frees", p.frees)("drive", p.drive);
            if (p.loaded) {
                if (!unload) return a.refuse(409, "loaded", title + " is in use by the loaded model. Unload it first.");
                if (!unload(a)) return;
                bool ended = false;
                {
                    const std::lock_guard<std::mutex> lock(mu_);
                    ended = engine_.empty();
                    if (!ended) doomed_.push_back({files_of(p), title});
                }
                if (ended) erase_now({files_of(p), title});
                return a.reply(JsonObject(said)("state", "waits"), 202);
            }
            if (!refused(a, library_->erase(files_of(p)))) a.reply(JsonObject(said)("state", "done"));
        }),
        manage("POST", "/v1/library/move/plan", [this, files_of](Asked& a) {
            const DeletePlan p = plan_of(a);
            if (p.files.empty()) { MovePlan m; m.why = p.why; return a.reply(to_json(m)); }
            a.reply(to_json(library_->plan_move(files_of(p), a.text("folder"))));
        }),
        manage("POST", "/v1/library/move", [this, files_of](Asked& a) {
            const DeletePlan p = plan_of(a);
            if (refused(a, p.why)) return;
            Refusal why;
            const std::string id = library_->move(files_of(p), a.text("folder"), why);
            if (!refused(a, why)) a.reply(JsonObject()("ok", true)("id", id));
        }),
        manage("POST", "/v1/library/jobs/cancel", [this](Asked& a) {
            library_->cancel(a.text("id"));
            a.reply(JsonObject()("ok", true));
        }),
        manage("GET", "/v1/files", [this](Asked& a) {
            // `for`: "qwen4-35b/BFuzed6.59:ple", what the file is wanted for
            std::string what = a.param("for"), role, family, level;
            if (const size_t at = what.rfind(':'); at != std::string::npos) role = what.substr(at + 1), what.resize(at);
            if (!shelf::split_id(what, family, level)) family = what;
            std::vector<std::string> ends;
            std::istringstream in(a.param("ends"));
            for (std::string e; std::getline(in, e, ',');)
                if (!e.empty()) ends.push_back(e);
            a.reply(to_json(library_->browse(a.param("path"), family, role, ends)));
        }),
    };
}

}  // namespace bfuzed
