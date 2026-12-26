// What the library (server/library.hpp) does with files: deletes them, moves them to another folder, checks them, shows what lies in a folder.
//
// Moves and checks are jobs, done one after the other by a thread that lives as long as there is one. A move to another drive is a copy (<name>.moving), which is read back from the drive and compared before it gets
// its name; only then the user's places lead to it, and only then the old file goes. How far it has come is written down, so it goes on after a break; one that was given up leaves nothing behind.
#include "server/library_parts.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

#include "server/read_ahead.hpp"
#include "util/whole_file.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
using namespace shelf;
using std::chrono::duration;
using Use = LibraryOptions::Use;

namespace {
constexpr const char* kMoving = ".moving";
constexpr size_t kPiece = ReadAhead::kPiece;
constexpr size_t kFlushEvery = 32;                            // pieces: 256 MB, what a power cut costs at the most

double now_epoch() { return duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

bool contains(const std::vector<std::string>& list, const std::string& path) {
    return std::any_of(list.begin(), list.end(), [&](const std::string& x) { return files::same_path(x, path); });
}

Json text(const std::string& s) { Json j; j.type = Json::Str; j.s = s; return j; }
Json number(uint64_t n) { Json j; j.type = Json::Num; j.s = std::to_string(n); return j; }
Json make(Json::Type t) { Json j; j.type = t; return j; }
bool blank(const std::string& s) { return s.find_first_not_of(" \t\r\n") == std::string::npos; }
bool names_before(const std::string& a, const std::string& b) {                             // as people look for them
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), [](unsigned char x, unsigned char y) { return std::tolower(x) < std::tolower(y); });
}
std::string text_of(const Json& j, const char* key) { const Json* v = j.get(key); return v && v->is_str() ? v->s : ""; }
uint64_t number_of(const Json& j, const char* key) { const Json* v = j.get(key); return v && v->type == Json::Num ? std::strtoull(v->s.c_str(), nullptr, 10) : 0; }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Deleting
// ---------------------------------------------------------------------------------------------------------------------

bool Library::Impl::known(const std::string& path, Known& k) const {
    for (const auto& f : folders) {
        if (!f->shelf.seen || f->shelf.kind == Shelf::Program || f->shelf.state == FolderState::Gone) continue;
        for (const SeenFile& s : f->shelf.seen->files)
            if (files::same_path(s.path, path)) {
                k = {s.path, title_of(*catalog, s.head), s.head.role, f->shelf.path, s.bytes, 0, s.names, s.read_only, s.behind_link, s.data, {s.head.family, s.head.role, s.head.level, s.path, s.whole(), false}};
                return true;
            }
        for (const OtherFile& o : f->shelf.seen->others)
            if (files::same_path(o.path, path)) {
                k = {o.path, o.name, "", f->shelf.path, o.bytes, 0, 1, false, false, {}, {}};
                return true;
            }
    }
    return false;
}

// The small files that came along with a model: only in folders below the models folder, and only when they are what the catalogue says.
std::vector<std::string> Library::Impl::texts_of(const std::string& family) const {
    const CatalogFamily* const f = catalog->family(family);
    std::vector<std::string> all;
    const std::string base = models_folder();
    if (!f || f->folder.empty() || base.empty()) return all;
    for (const CatalogFile& x : f->files)
        if (x.need == CatalogFile::Need::WithFirst) all.push_back(files::join(files::join(base, f->folder), x.name));
    return all;
}

DeletePlan Library::Impl::plan(const std::vector<std::string>& paths, std::vector<Known>* all) const {
    DeletePlan p;
    std::vector<Known> found;
    std::shared_ptr<Picture> after;
    std::shared_ptr<const Picture> before;
    std::vector<std::pair<std::string, std::string>> roots;
    {
        const std::lock_guard<std::mutex> lock(mu);
        const std::string models = models_folder();
        for (const std::string& typed : paths) {
            const std::string path = files::understood(typed);
            Known k;
            if (!known(path, k)) {                            // a licence that lies beside a model
                bool small = false;
                for (const CatalogFamily& f : catalog->families) small = small || contains(texts_of(f.id), path);
                if (!small) { p.why = refusal("not_known", path.empty() ? typed : path); return p; }
                k.path = path, k.title = files::name_of(path), k.role = "text", k.root = models;
            }
            if (std::any_of(found.begin(), found.end(), [&](const Known& x) { return files::same_path(x.path, k.path); })) continue;
            if (p.files.empty()) p.drive = drive_name(k.path);
            p.files.push_back({k.path, k.title, k.role, k.bytes, !files::inside(k.path, models)});
            p.bytes += k.bytes;
            if (k.read_only && !p.why) p.why = refusal("read_only", files::name_of(k.path));
            if (std::any_of(jobs.begin(), jobs.end(), [&](const auto& j) { return j->status.state != JobState::Done && j->status.state != JobState::Failed && std::any_of(j->files.begin(), j->files.end(), [&](const Job::File& f) { return files::same_path(f.from, k.path) || files::same_path(f.to, k.path); }); }) && !p.why)
                p.why = refusal("job", files::name_of(k.path));
            found.push_back(std::move(k));
        }
        // what is freed: the data goes with its last name
        for (const Known& k : found) {
            const auto same = std::count_if(found.begin(), found.end(), [&](const Known& x) { return k.data && x.data == k.data; });
            if (static_cast<uint32_t>(std::max<std::ptrdiff_t>(1, same)) >= k.names) p.frees += k.bytes / static_cast<uint64_t>(std::max<std::ptrdiff_t>(1, same));
        }
        // the picture without them
        before = picture;
        Places then = places;
        for (const Known& k : found) {
            std::erase_if(then.chosen, [&](const Choice& c) { return files::same_path(c.path, k.path); });
            then.hidden.push_back(k.path);
        }
        Scene s;
        s.catalog = catalog;
        s.places = &then;
        for (const Choice& c : given)
            if (std::none_of(found.begin(), found.end(), [&](const Known& k) { return files::same_path(k.path, c.path); })) s.given.push_back(c);
        for (const auto& f : folders) s.shelves.push_back(&f->shelf);
        after = paint(s);
    }
    const auto goes = [&](const std::string& path) { return std::any_of(found.begin(), found.end(), [&](const Known& k) { return files::same_path(k.path, path); }); };
    for (const ModelInfo& m : before->models) {
        const ModelInfo* const now = after->model(m.id);
        bool here = false;
        for (const LevelInfo& l : m.levels) {
            const LevelInfo* const x = now ? now->level(l.id) : nullptr;
            here = here || (x && x->here());
            if (l.ready() && !(x && x->ready()) && !goes(l.model().path)) p.breaks.push_back(l.title);
        }
        if (here || std::none_of(m.levels.begin(), m.levels.end(), [&](const LevelInfo& l) { return goes(l.model().path); })) continue;
        for (const FileInfo& f : now && !now->levels.empty() ? now->levels[0].files : std::vector<FileInfo>{})                                              // the last level goes: nobody needs its parts any more
            if (f.role != kRoleModel && f.role != "tokenizer" && f.state == FileState::Here) p.spare.push_back({f.path, f.title + " of " + m.title, f.role, f.bytes, !files::inside(f.path, Library::Impl::models_folder())});
    }
    for (const Known& k : found) {
        const Use u = use(k.path);
        p.loaded = p.loaded || u == Use::Engine;
        if (u == Use::Download && !p.why) p.why = refusal("download", files::name_of(k.path));
        if (!p.why && k.link) p.why = refusal("link", files::name_of(k.path), k.root);
    }
    if (p.files.empty() && !p.why) p.why = refusal("nothing_to_do");
    if (all) *all = std::move(found);
    return p;
}

DeletePlan Library::plan_delete(const std::vector<std::string>& paths) const { return p_->plan(paths, nullptr); }

DeletePlan Library::plan_delete(const std::string& family, const std::string& level, const std::string& role) const {
    Impl& i = *p_;
    std::vector<std::string> paths;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        const ModelInfo* const m = i.picture->model(family);
        const LevelInfo* const l = level.empty() ? nullptr : i.picture->level(family, level);
        const auto there = [](const FileInfo& f) { return !f.path.empty() && f.by != FoundBy::Program && f.state != FileState::Missing && f.state != FileState::Gone && f.state != FileState::Other && f.state != FileState::Away && f.state != FileState::NoAnswer; };
        if (!m || (!level.empty() && !l)) {
            DeletePlan p;
            p.why = refusal("unknown", level.empty() ? family : level_id(family, level));
            return p;
        }
        if (l && role.empty()) {
            if (there(l->model())) paths.push_back(l->model().path);
        } else if (!role.empty()) {
            for (const LevelInfo& x : m->levels)
                if (const FileInfo* const f = x.file(role); f && there(*f) && (!l || &x == l) && !contains(paths, f->path)) paths.push_back(f->path);
        } else {
            for (const auto& f : i.folders)
                if (f->shelf.kind != Shelf::Program && f->shelf.seen && f->shelf.state == FolderState::Here)
                    for (const SeenFile& s : f->shelf.seen->files)
                        if (s.head.family == family && !contains(paths, s.path) && !contains(i.places.hidden, s.path) && (f->deep || std::any_of(i.places.chosen.begin(), i.places.chosen.end(), [&](const Choice& c) { return files::same_path(c.path, s.path); }))) paths.push_back(s.path);
        }
    }
    return i.plan(paths, nullptr);
}

Refusal Library::erase(const std::vector<std::string>& typed) {
    Impl& i = *p_;
    std::vector<Impl::Known> all;
    const DeletePlan p = i.plan(typed, &all);
    if (p.why) return p.why;
    if (p.loaded) return refusal("loaded", p.files[0].title);
    std::vector<std::string> paths, folders, texts;
    std::vector<files::DataId> data;
    std::vector<std::string> made;                            // folders that were made for a model
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        const std::string models = i.models_folder();
        for (const CatalogFamily& f : i.catalog->families)
            if (!f.folder.empty() && !models.empty()) {
                made.push_back(files::join(models, f.folder));
                const bool goes = std::any_of(all.begin(), all.end(), [&](const Impl::Known& k) { return k.what.family == f.id; });
                const auto stays = [&](const SeenFile& s) { return s.head.family == f.id && files::inside(s.path, made.back()) && std::none_of(all.begin(), all.end(), [&](const Impl::Known& k) { return files::same_path(k.path, s.path); }); };
                bool rest = false;
                for (const auto& x : i.folders)
                    if (x->shelf.seen) rest = rest || std::any_of(x->shelf.seen->files.begin(), x->shelf.seen->files.end(), stays);
                if (goes && !rest)                            // nothing of the model is left there: its licence goes as well
                    for (const CatalogFile& c : f.files)
                        if (c.need == CatalogFile::Need::WithFirst) texts.push_back(files::join(made.back(), c.name));
            }
    }
    for (const Impl::Known& k : all) {
        paths.push_back(k.path);
        data.push_back(k.data);
        if (const std::string f = files::folder_of(k.path); !contains(folders, f)) folders.push_back(f);
    }
    struct Done { Trouble trouble = Trouble::NoAnswer; std::string which, words, link; };
    Done d;
    std::vector<std::string> roots;
    for (const Impl::Known& k : all) roots.push_back(k.root);
    const bool came = within<Done>(60.0, [=] {
        Done r;
        for (size_t n = 0; n < paths.size(); ++n)             // never through a link; the folder that the user named may be one itself
            if (r.link = files::link_between(roots[n], paths[n]); !r.link.empty()) { r.which = paths[n]; return r; }
        r.trouble = files::erase(paths, data, r.which);
        r.words = r.trouble == Trouble::None ? "" : files::last_words();
        if (r.trouble != Trouble::None) return r;
        for (const std::string& t : texts) {
            std::string which;
            if (files::link_between(files::folder_of(files::folder_of(t)), t).empty()) files::erase({t}, {}, which);
        }
        for (const std::string& f : folders)
            if (contains(made, f)) files::erase_empty(f);
        return r;
    }, d);
    if (!came) return refusal(Trouble::NoAnswer, paths[0]);
    const std::string name = files::name_of(d.which);
    if (!d.link.empty()) return refusal("link", name, d.link);
    switch (d.trouble) {
        case Trouble::None: break;
        case Trouble::Held: return refusal("held", name);
        case Trouble::NotThere: look(d.which); return refusal("changed", name);
        case Trouble::Other: return {"system", name + ": " + d.words + ". Nothing was deleted."};
        default: {
            Refusal r = refusal(d.trouble, d.which);
            r.text += " Nothing was deleted.";
            return r;
        }
    }
    std::unique_lock<std::mutex> lock(i.mu);
    std::erase_if(i.places.chosen, [&](const Choice& c) { return contains(paths, c.path); });
    std::erase_if(i.places.hidden, [&](const std::string& h) { return contains(paths, h); });
    std::string err;
    i.save_places(err);                                       // (a choice whose file is gone says so by itself)
    i.arrange();
    i.silent = true;
    std::vector<Impl::Answer> answers;
    for (const auto& f : i.folders)
        for (const std::string& path : paths)
            if (i.holds(*f, path)) answers.push_back({f->shelf.path, f->deep, i.ask(*f, path)});
    i.wake();
    i.wait_for(lock, answers, 3.0);
    return {};
}

// ---------------------------------------------------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------------------------------------------------

void Library::Impl::start_work() {
    if (working || stopping || !started) return;
    if (std::none_of(jobs.begin(), jobs.end(), [](const auto& j) { return j->status.state == JobState::Queued; }) && leftovers.empty()) return;
    working = true;
    std::thread([self = shared_from_this()] { self->work(); }).detach();
}

void Library::Impl::work() {
    std::unique_lock<std::mutex> lock(mu);
    while (!stopping) {
        lock.unlock();
        sweep();
        lock.lock();
        const auto it = std::find_if(jobs.begin(), jobs.end(), [](const auto& j) { return j->status.state == JobState::Queued; });
        if (it == jobs.end()) break;
        const std::shared_ptr<Job> j = *it;
        lock.unlock();
        if (j->status.kind == JobStatus::Move) move_now(*j);
        else verify_now(*j);
        lock.lock();
    }
    working = false;
    news.notify_all();
}

void Library::Impl::set(Job& j, JobState s, const std::string& reason, const std::string& more) {
    const std::lock_guard<std::mutex> lock(mu);
    if (j.status.state == s && j.status.reason == reason && j.more == more) return;
    j.status.state = s;
    j.status.reason = reason;
    j.more = more;
    j.since = Clock::now();
    j.since_done = j.status.done;
    if (s == JobState::Done || s == JobState::Failed) j.status.ended = now_epoch(), j.status.speed = 0.0;
    events.push_back({LibraryEvent::Job, {}, {}, {}, j.status.path, {}, j.status.id});
    wake();
}

void Library::Impl::progress(Job& j, uint64_t done) {
    const std::lock_guard<std::mutex> lock(mu);
    j.status.done = done;
    const double s = duration<double>(Clock::now() - j.since).count();
    if (s < 0.5) return;
    const double now = static_cast<double>(done - std::min(done, j.since_done)) / s;
    j.status.speed = j.status.speed > 0.0 ? 0.7 * j.status.speed + 0.3 * now : now;
    j.since = Clock::now();
    j.since_done = done;
}

bool Library::Impl::go_on(Job& j) {
    if (stop || j.cancelled) return false;
    std::unique_lock<std::mutex> lock(mu);
    if (!held) return true;
    const JobState was = j.status.state;
    lock.unlock();
    set(j, JobState::Waiting, "loading");
    lock.lock();
    news.wait(lock, [&] { return stopping || j.cancelled || !held; });
    lock.unlock();
    if (stop || j.cancelled) return false;
    set(j, was);
    return true;
}

std::vector<JobStatus> Library::jobs() const {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    std::vector<JobStatus> all;
    for (const auto& j : i.jobs) {
        JobStatus s = j->status;
        if (s.state != JobState::Running && s.state != JobState::Checking) s.speed = 0.0;
        if (s.speed > 0.0 && s.bytes > s.done) s.left = static_cast<double>(s.bytes - s.done) / s.speed;
        s.text = job_text(s, j->more);
        all.push_back(std::move(s));
    }
    return all;
}

void Library::cancel(const std::string& id) {
    Impl& i = *p_;
    std::shared_ptr<Impl::Job> gone;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        const auto it = std::find_if(i.jobs.begin(), i.jobs.end(), [&](const auto& j) { return j->status.id == id; });
        if (it == i.jobs.end()) return;
        (*it)->cancelled = true;
        const JobState s = (*it)->status.state;
        // one that is being worked on ends by itself; whoever works on it clears up
        if (s == JobState::Queued || s == JobState::Done || s == JobState::Failed || (s == JobState::Waiting && ((*it)->status.reason == "in_use" || (*it)->status.reason == "away"))) gone = *it, i.jobs.erase(it);
        if (gone) i.events.push_back({LibraryEvent::Job, {}, {}, {}, gone->status.path, {}, gone->status.id});
        i.wake();
    }
    if (!gone || gone->status.kind != JobStatus::Move) return;
    for (const Impl::Job::File& f : gone->files) {
        if (f.moved || !f.time) continue;                     // it was never begun
        const std::string half = f.to + kMoving;
        std::string which;
        if (!is_away(f.to_mark, f.to)) { files::erase({half}, {}, which); continue; }
        const std::lock_guard<std::mutex> lock(i.mu);
        i.leftovers[half] = f.to_mark;                        // it goes when its drive is back
    }
    i.save_moves();
}

LibraryOptions::Use Library::Impl::use(const std::string& path) const {
    {
        const std::lock_guard<std::mutex> lock(mu);
        if (contains(in_use, path)) return Use::Engine;
    }
    return opt.used ? opt.used(path) : Use::Free;
}

void Library::engine(const std::string& family, const std::string& level, bool loads) {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    const LevelInfo* const l = i.picture->level(family, level);
    const std::string id = family.empty() ? "" : level_id(family, l ? l->id : level);
    if (id != i.engine || (loads && !i.held)) i.in_use = id.empty() ? std::vector<std::string>() : i.handed[id];             // (another choice of the user's changes nothing for the one that runs)
    i.engine = id;
    i.held = loads;
    i.news.notify_all();
    if (!loads) i.again("in_use"), i.start_work();
}

void Library::Impl::again(const char* reason) {               // those that still cannot say so again
    for (const auto& j : jobs)
        if (j->status.state == JobState::Waiting && j->status.reason == reason) j->status.state = JobState::Queued, j->status.reason.clear();
    start_work();
}

bool Library::active() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    return std::any_of(p_->jobs.begin(), p_->jobs.end(), [](const auto& j) {
        const JobStatus& s = j->status;
        return s.state == JobState::Queued || s.state == JobState::Running || s.state == JobState::Checking || (s.state == JobState::Waiting && s.reason == "loading");
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Checking
// ---------------------------------------------------------------------------------------------------------------------

std::string Library::verify(const std::string& typed, Refusal& why) {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    const std::lock_guard<std::mutex> lock(i.mu);
    Impl::Known k;
    why = {};
    if (!i.known(path, k) || k.role.empty()) { why = refusal("not_known", path.empty() ? typed : path); return {}; }
    for (const auto& j : i.jobs)
        if (j->status.kind == JobStatus::Verify && files::same_path(j->status.path, path) && j->status.state != JobState::Done && j->status.state != JobState::Failed) return j->status.id;
    std::erase_if(i.jobs, [&](const auto& j) { return j->status.kind == JobStatus::Verify && files::same_path(j->status.path, path); });                       // the answer of an earlier check
    const auto j = std::make_shared<Impl::Job>();
    j->status.id = "verify-" + std::to_string(++i.job_number);
    j->status.kind = JobStatus::Verify;
    j->status.title = k.title;
    j->status.path = k.path;
    j->status.bytes = k.bytes;
    j->status.added = now_epoch();
    j->files.push_back({k.path, {}, k.what, k.bytes, 0, 0, {}, false});
    i.jobs.push_back(j);
    i.events.push_back({LibraryEvent::Job, {}, {}, {}, path, {}, j->status.id});
    i.start_work();
    i.wake();
    return j->status.id;
}

void Library::Impl::verify_now(Job& j) {
    const Choice what = j.files[0].what;
    const std::string path = j.files[0].from;
    files::Facts before;
    if (const Trouble t = files::facts(path, before); t != Trouble::None) return set(j, JobState::Failed, refusal(t, path).reason, refusal(t, path).text);
    // the SHA-256 of the catalogue counts only for the very file that the catalogue has
    std::string sha;
    {
        const std::lock_guard<std::mutex> lock(mu);
        const auto r = memory->find(path);
        const std::string mark = r == memory->end() ? "" : r->second.head.mark;
        const CatalogFamily* const f = catalog->family(what.family);
        const auto same = [&](const std::string& listed, uint64_t bytes) { return bytes == before.bytes && (listed.empty() || mark.empty() || listed == mark); };
        if (f && what.role == kRoleModel) {
            for (const CatalogLevel& l : f->levels)
                if (level_number(l) == what.level && same(l.mark, l.bytes)) sha = l.sha256;
        } else if (f) {
            for (const CatalogFile& x : f->files)
                if (x.role == what.role && same(x.mark, x.bytes)) sha = x.sha256;
        }
        j.status.bytes = before.bytes;
    }
    set(j, JobState::Running);
    const ContentCheck c = check_content(path, sha, [&](uint64_t done) {
        progress(j, done);
        return go_on(j);
    });
    if (c.result == ContentCheck::Stopped) {
        const std::lock_guard<std::mutex> lock(mu);
        if (j.cancelled) std::erase_if(jobs, [&](const auto& x) { return x.get() == &j; }), events.push_back({LibraryEvent::Job, {}, {}, {}, path, {}, j.status.id}), wake();
        return;
    }
    if (c.result == ContentCheck::Unreadable) return set(j, JobState::Failed, "system", files::name_of(path) + " cannot be read: " + c.detail);
    if (c.result == ContentCheck::Unknown) return set(j, JobState::Failed, "no_checksums", refusal("no_checksums", files::name_of(path)).text);
    files::Facts after;
    if (files::facts(path, after) == Trouble::None && after.bytes == before.bytes && after.time == before.time) {
        std::unique_lock<std::mutex> lock(mu);
        checked[path] = {before.bytes, before.time, c.bytes, c.damaged.size() == 1 && c.damaged[0].bytes == before.bytes ? std::vector<Stretch>{} : c.damaged};
        std::vector<Answer> answers;                          // the picture says the same as the job
        for (const auto& f : folders)
            if (holds(*f, path)) answers.push_back({f->shelf.path, f->deep, ask(*f, path)});
        wake();
        wait_for(lock, answers, 3.0);
        j.status.damaged = c.bytes;
        j.status.done = before.bytes;
    }
    set(j, JobState::Done, c.result == ContentCheck::Good ? "" : "damaged", c.detail);
}

std::vector<Stretch> Library::damage(const std::string& path) const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto it = p_->memory->find(files::understood(path));
    return it == p_->memory->end() ? std::vector<Stretch>{} : it->second.wrong;
}

// ---------------------------------------------------------------------------------------------------------------------
// Moving
// ---------------------------------------------------------------------------------------------------------------------

MovePlan Library::plan_move(const std::vector<std::string>& typed, const std::string& folder) const {
    Impl& i = *p_;
    MovePlan p;
    p.folder = files::understood(folder);
    std::vector<Impl::Known> all;
    const DeletePlan d = i.plan(typed, &all);                 // what can be deleted can be moved
    p.files = d.files;
    p.loaded = d.loaded;
    if (d.why) { p.why = d.why; return p; }
    if (p.folder.empty()) { p.why = refusal("no_path"); return p; }
    std::vector<std::string> links;
    struct Seen { Refusal why; files::Drive drive; uint64_t bytes = 0; double seconds = 0.0; };
    Seen s;
    const bool came = within<Seen>(i.opt.patience + 2.0, [all, folder = p.folder] {
        Seen r;
        files::Facts f, x;
        std::string at = folder;                              // the first folder on the way there that is there already
        Trouble t = files::facts(at, f);
        while (t == Trouble::NotThere && !files::folder_of(at).empty()) at = files::folder_of(at), t = files::facts(at, f);
        if (t != Trouble::None) { r.why = refusal(t, folder); return r; }
        if (!f.folder) { r.why = refusal("not_folder", at); return r; }
        if (const Trouble u = files::drive(at, r.drive); u != Trouble::None) { r.why = refusal(u, folder); return r; }
        double read = 1e10;
        for (const Impl::Known& k : all) {
            if (const std::string link = files::link_between(k.root, k.path); !link.empty()) { r.why = refusal("link", files::name_of(k.path), link); return r; }
            if (files::same_path(files::folder_of(k.path), folder)) { r.why = refusal("same"); return r; }
            if (files::facts(files::join(folder, files::name_of(k.path)), x) == Trouble::None) { r.why = refusal(k.data && x.data == k.data ? "same" : "exists", files::name_of(k.path)); return r; }
            if (r.drive.largest && k.bytes > r.drive.largest) { r.why = refusal("small_files", r.drive.name, r.drive.system); return r; }
            if (k.data.volume == f.data.volume && k.data.volume) continue;                  // on the same drive it only gets another name
            r.bytes += k.bytes;
            if (k.bytes < 4 * kPiece) continue;
            // how fast the drive gives it: a moment of reading, somewhere in the middle
            files::RawFile file;
            uint8_t* const m = files::RawFile::memory(kPiece);
            const auto began = Clock::now();
            uint64_t n = 0;
            size_t got = 0;
            if (m && file.open(k.path) == Trouble::None)
                while (n < 8 * kPiece && n + 2 * kPiece < k.bytes / 2 && duration<double>(Clock::now() - began).count() < 0.4 && file.read(k.bytes / 2 / kPiece * kPiece + n, m, kPiece, got) && got == kPiece) n += got;
            files::RawFile::give_back(m);
            if (n) read = std::min(read, static_cast<double>(n) / std::max(1e-4, duration<double>(Clock::now() - began).count()));
        }
        if (!r.bytes) return r;
        const files::DriveKind to = r.drive.network ? files::DriveKind::Unknown : files::drive_kind(at);
        const double write = to == files::DriveKind::Nvme ? 1.5e9 : to == files::DriveKind::Ssd ? 4e8 : to == files::DriveKind::Disk ? 1.5e8 : 1e8;
        const double back = to == files::DriveKind::Nvme ? 3e9 : to == files::DriveKind::Ssd ? 5e8 : to == files::DriveKind::Disk ? 1.6e8 : 1e8;                 // it is read once more at the end
        r.seconds = static_cast<double>(r.bytes) / std::min(read, write) + static_cast<double>(r.bytes) / back;
        if (r.drive.free && *r.drive.free < r.bytes) r.why = refusal("full", {}, size_words(r.bytes) + " are needed, " + size_words(*r.drive.free) + " are free on " + r.drive.name + ".");
        return r;
    }, s);
    p.why = came ? s.why : refusal(Trouble::NoAnswer, p.folder);
    p.bytes = s.bytes;
    p.free = s.drive.free.value_or(0);
    if (s.bytes) p.seconds = s.seconds;
    return p;
}

std::string Library::move(const std::vector<std::string>& paths, const std::string& folder, Refusal& why) {
    Impl& i = *p_;
    const MovePlan p = plan_move(paths, folder);
    why = p.why;
    if (why) return {};
    struct Marks { std::string to; std::map<std::string, std::string> from; };
    Marks marks;
    within<Marks>(i.opt.patience, [p] {                       // (these drives have just answered)
        Marks m;
        files::Drive d;
        if (files::drive(p.folder, d) == Trouble::None) m.to = mark_of(d);
        for (const DeletePlan::File& f : p.files)
            if (files::drive(f.path, d) == Trouble::None) m.from[f.path] = mark_of(d);
        return m;
    }, marks);
    const auto j = std::make_shared<Impl::Job>();
    std::string id;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        j->status.id = id = "move-" + std::to_string(++i.job_number);
        j->status.kind = JobStatus::Move;
        j->status.to = p.folder;
        j->status.added = now_epoch();
        for (const DeletePlan::File& f : p.files) {
            Impl::Known k;
            if (!i.known(f.path, k)) { why = refusal("not_known", f.path); return {}; }
            j->files.push_back({k.path, files::join(p.folder, files::name_of(k.path)), k.what, k.bytes, 0, 0, {}, false, marks.from[f.path], marks.to});
            j->status.bytes += k.bytes;
        }
        j->status.title = p.files.size() == 1 ? p.files[0].title : std::to_string(p.files.size()) + " files";
        j->status.path = j->files[0].from;
        i.jobs.push_back(j);
        i.events.push_back({LibraryEvent::Job, {}, {}, {}, j->status.path, {}, id});
    }
    i.save_moves();
    const std::lock_guard<std::mutex> lock(i.mu);
    i.start_work();
    i.wake();
    return id;
}

bool Library::Impl::waits_for_drive(Job& j, const Job::File& f) {
    for (const auto& [path, mark] : {std::pair(f.from, f.from_mark), std::pair(f.to, f.to_mark)}) {
        if (!is_away(mark, path)) continue;
        set(j, JobState::Waiting, "away", missing_name(mark, path) + " is not connected.");
        save_moves();
        return true;
    }
    return false;
}

void Library::Impl::move_now(Job& j) {
    set(j, JobState::Running);
    const auto failed = [&](const Job::File& f, Trouble t, const std::string& path) {
        if (!waits_for_drive(j, f)) set(j, JobState::Failed, refusal(t, path).reason, refusal(t, path).text);
    };
    j.before = 0;
    for (Job::File& f : j.files) {
        if (f.moved) { j.before += f.bytes; continue; }
        {
            const std::lock_guard<std::mutex> lock(mu);
            j.status.path = f.from;
        }
        if (waits_for_drive(j, f)) return;
        if (const Trouble t = files::make_folder(j.status.to); t != Trouble::None) return failed(f, t, j.status.to);
        files::Facts there;
        const Trouble source = files::facts(f.from, there);
        if (source == Trouble::NotThere && files::facts(f.to, there) == Trouble::None && there.bytes == f.bytes) {          // a break came between the last two steps
            switch_over(j, f);
            continue;
        }
        Trouble t = Trouble::None;
        files::Renamed r = files::Renamed::No;
        for (int tries = 0; tries < 10; ++tries) {            // a guard against viruses may hold a file for a moment
            r = f.done ? files::Renamed::OtherDrive : files::rename(f.from, f.to, t);
            if (r != files::Renamed::No || t != Trouble::Held || use(f.from) == Use::Engine) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (r == files::Renamed::No && t == Trouble::Held && use(f.from) == Use::Engine) return set(j, JobState::Waiting, "in_use");                       // let_go() brings it back
        if (r == files::Renamed::Exists) return set(j, JobState::Failed, "exists", refusal("exists", files::name_of(f.to)).text);
        if (r == files::Renamed::No) return failed(f, t, source == Trouble::None ? f.to : f.from);
        if (r == files::Renamed::OtherDrive && !copy(j, f)) return;
        switch_over(j, f);
        j.before += f.bytes;
        progress(j, j.before);
    }
    bool left = false;
    {
        const std::lock_guard<std::mutex> lock(mu);
        left = leftovers.count(j.files.back().from) > 0;
    }
    set(j, JobState::Done, {}, left ? "leftover" : "");
    save_moves();
}

bool Library::Impl::copy(Job& j, Job::File& f) {
    const std::string half = f.to + kMoving;
    const auto fail = [&](const std::string& reason, const std::string& words) {
        if (is_away(f.from_mark, f.from) || is_away(f.to_mark, f.to)) {                     // what is safe on the drive stays, and it goes on when both are there
            f.sums.resize(static_cast<size_t>(f.done / kPiece));
            if (waits_for_drive(j, f)) return false;
        }
        std::string which;
        files::erase({half}, {}, which);
        f.done = 0;
        f.sums.clear();
        set(j, JobState::Failed, reason, words);
        save_moves();
        return false;
    };
    const auto over = [&] {                                   // cancelled, or the program ends: then it goes on at the next start
        if (!j.cancelled) return false;
        std::string which;
        files::erase({half}, {}, which);
        {
            const std::lock_guard<std::mutex> lock(mu);
            std::erase_if(jobs, [&](const auto& x) { return x.get() == &j; });
            events.push_back({LibraryEvent::Job, {}, {}, {}, f.from, {}, j.status.id});
            wake();
        }
        save_moves();
        return false;
    };
    files::Facts now, there;
    if (const Trouble t = files::facts(f.from, now); t != Trouble::None) return fail(refusal(t, f.from).reason, refusal(t, f.from).text);
    if (f.done && (now.time != f.time || now.bytes != f.bytes || files::facts(half, there) != Trouble::None || there.bytes != f.bytes || f.sums.size() * kPiece != f.done)) f.done = 0;              // not the one it was
    if (!f.done) f.sums.clear(), f.time = now.time, f.bytes = now.bytes;

    files::RawFile in, out;
    if (const Trouble t = in.open(f.from); t != Trouble::None) return fail(refusal(t, f.from).reason, refusal(t, f.from).text);
    for (;;) {
        Trouble t = out.change(half, f.done == 0);
        if (t == Trouble::None && !out.size(f.bytes)) t = files::last_trouble();            // takes the room at once: "full" is known now, not after half an hour
        if (t == Trouble::None) break;
        if (t != Trouble::Full) return fail(refusal(t, f.to).reason, refusal(t, f.to).text);
        out.close();
        set(j, JobState::Waiting, "full");
        std::unique_lock<std::mutex> lock(mu);
        news.wait_for(lock, std::chrono::seconds(10), [&] { return stopping || j.cancelled; });
        lock.unlock();
        if (stop || j.cancelled) return over();
        set(j, JobState::Running);
    }
    {
        ReadAhead ahead(in, f.done, f.bytes);
        if (!ahead.ok()) return fail("system", "There is not enough memory.");
        size_t loose = 0;                                     // pieces that are not safe on the drive yet
        for (uint64_t at = f.done; at < f.bytes;) {
            if (!go_on(j)) { out.close(); return over(); }
            const ReadAhead::Piece& p = ahead.next();
            if (p.unreadable) return fail("system", files::name_of(f.from) + " cannot be read: " + p.words);
            f.sums.push_back(crc32c(p.data, p.bytes));
            std::memset(p.data + p.bytes, 0, (4096 - p.bytes % 4096) % 4096);
            if (!out.write(at, p.data, p.bytes)) {
                const Trouble t = files::last_trouble();
                const std::string words = files::last_words();
                return fail(t == Trouble::Full ? "full" : "system", drive_name(f.to) + " does not take it: " + words);
            }
            at += p.bytes;
            ahead.done();
            progress(j, j.before + at);
            if (++loose < kFlushEvery || at >= f.bytes) continue;
            if (!out.flush()) return fail("system", drive_name(f.to) + " does not take it: " + files::last_words());
            loose = 0;
            f.done = at;
            save_moves();
        }
    }
    if (!out.size(f.bytes) || !out.flush()) return fail("system", drive_name(f.to) + " does not take it: " + files::last_words());
    out.close();

    // what lies on the drive now, compared with what came from the other one
    set(j, JobState::Checking);
    files::RawFile back;
    for (int round = 0;; ++round) {
        std::vector<uint64_t> bad;
        if (const Trouble t = back.open(half); t != Trouble::None) return fail(refusal(t, half).reason, refusal(t, half).text);
        {
            ReadAhead ahead(back, 0, f.bytes);
            if (!ahead.ok()) return fail("system", "There is not enough memory.");
            for (uint64_t at = 0; at < f.bytes;) {
                if (!go_on(j)) { back.close(); return over(); }
                const ReadAhead::Piece& p = ahead.next();
                if (p.unreadable || crc32c(p.data, p.bytes) != f.sums[static_cast<size_t>(at / kPiece)]) bad.push_back(at);
                at += p.bytes;
                ahead.done();
                progress(j, j.before + at);
            }
        }
        back.close();
        if (bad.empty()) break;
        if (round == 2) return fail("damaged", "What was written to " + drive_name(f.to) + " does not read back the same. The drive or the RAM of this computer may be at fault. The file stays where it was.");
        if (out.change(half, false) != Trouble::None) return fail("system", files::last_words());
        uint8_t* const m = files::RawFile::memory(kPiece);
        for (const uint64_t at : bad) {
            size_t got = 0;
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kPiece, f.bytes - at));
            if (m && in.read(at, m, n, got) && got == n) {
                f.sums[static_cast<size_t>(at / kPiece)] = crc32c(m, n);
                std::memset(m + n, 0, (4096 - n % 4096) % 4096);
                out.write(at, m, n);
            }
        }
        files::RawFile::give_back(m);
        if (!out.size(f.bytes) || !out.flush()) return fail("system", files::last_words());
        out.close();
    }
    in.close();
    Trouble t = Trouble::None;
    files::Renamed r = files::Renamed::No;
    for (int tries = 0; tries < 10 && r == files::Renamed::No; ++tries) {
        if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        r = files::rename(half, f.to, t);
    }
    if (r == files::Renamed::Exists) return fail("exists", refusal("exists", files::name_of(f.to)).text);
    if (r != files::Renamed::Yes) return fail(refusal(t, f.to).reason, refusal(t, f.to).text);
    return true;
}

// The file lies in its new place: from now on it is the one that counts, and the old one goes as soon as nobody uses it.
void Library::Impl::switch_over(Job& j, Job::File& f) {
    f.moved = true;
    f.done = 0;
    f.sums.clear();
    {
        const std::lock_guard<std::mutex> lock(mu);
        bool chosen = false;
        for (Choice& c : places.chosen)
            if (files::same_path(c.path, f.from)) c.path = f.to, chosen = true;
        const bool listed = std::any_of(folders.begin(), folders.end(), [&](const auto& x) { return x->deep && x->shelf.kind != Shelf::Program && files::inside(f.to, x->shelf.path); });
        if (!chosen && !listed && !f.what.family.empty()) put_choice({f.what.family, f.what.role, f.what.level, f.to, f.bytes, false});                    // a place that nobody looks at: remembered as chosen
        std::erase_if(places.hidden, [&](const std::string& h) { return files::same_path(h, f.to); });
        std::string err;
        save_places(err);
        leftovers[f.from] = f.from_mark;
        arrange();
        silent = true;
        ask_all(f.from);
        ask_all(f.to);
        events.push_back({LibraryEvent::Job, {}, {}, {}, f.from, {}, j.status.id});
        wake();
    }
    save_moves();
    sweep();
}

void Library::Impl::sweep() {
    std::map<std::string, std::string> old;
    {
        const std::lock_guard<std::mutex> lock(mu);
        old = leftovers;
    }
    bool changed = false;
    for (const auto& [path, mark] : old) {
        if (is_away(mark, path)) continue;
        files::Facts f;
        const Trouble t = files::facts(path, f);
        if (t == Trouble::None && use(path) == Use::Engine) continue;
        std::string which;
        if (t == Trouble::None) {
            const Trouble e = files::erase({path}, {}, which);
            if (e == Trouble::Held) continue;                 // tried again when the engine has ended, or at the next start
        } else if (t != Trouble::NotThere) {
            continue;
        }
        const std::lock_guard<std::mutex> lock(mu);
        leftovers.erase(path);
        changed = true;
        ask_all(path);
    }
    if (changed) save_moves();
}

void Library::Impl::save_moves() {
    if (opt.moves.empty()) return;
    Json j = make(Json::Obj), list = make(Json::Arr), old = make(Json::Arr);
    const auto path = [&](const std::string& p) { return text(opt.to_saved ? opt.to_saved(p) : p); };
    bool any = false;
    {
        const std::lock_guard<std::mutex> lock(mu);
        for (const auto& x : jobs) {
            if (x->status.kind != JobStatus::Move || x->status.state == JobState::Done || x->status.state == JobState::Failed || x->cancelled) continue;
            Json job = make(Json::Obj), all = make(Json::Arr);
            for (const Job::File& f : x->files) {
                Json o = make(Json::Obj), sums = make(Json::Arr);
                o.o = {{"from", path(f.from)}, {"from_drive", text(f.from_mark)}, {"to", path(f.to)}, {"to_drive", text(f.to_mark)}, {"model", text(f.what.family)}, {"role", text(f.what.role)}, {"level", number(f.what.level)}, {"bytes", number(f.bytes)}, {"time", number(f.time)}, {"done", number(f.done)}, {"moved", number(f.moved)}};
                for (size_t n = 0; n < f.done / kPiece && n < f.sums.size(); ++n) sums.a.push_back(number(f.sums[n]));
                o.o.emplace_back("sums", std::move(sums));
                all.a.push_back(std::move(o));
            }
            job.o = {{"title", text(x->status.title)}, {"to", path(x->status.to)}};
            job.o.emplace_back("files", std::move(all));
            list.a.push_back(std::move(job));
            any = true;
        }
        for (const auto& [p, mark] : leftovers) {
            Json o = make(Json::Obj);
            o.o = {{"path", path(p)}, {"drive", text(mark)}};
            old.a.push_back(std::move(o));
            any = true;
        }
    }
    if (!any) {
        std::string which;
        for (const std::string& p : {opt.moves, opt.moves + ".old"}) files::erase({p}, {}, which);
        return;
    }
    j.o = {{"version", number(1)}};
    j.o.emplace_back("moves", std::move(list));
    j.o.emplace_back("old_files", std::move(old));
    std::string err;
    write_whole(opt.moves, json_dumps(j), err);
}

void Library::Impl::load_moves() {
    if (opt.moves.empty()) return;
    std::string note;
    const Json j = read_own_json(opt.moves, note);
    const auto path = [&](const std::string& p) { return files::understood(opt.from_saved ? opt.from_saved(p) : p); };
    if (const Json* old = j.get("old_files"))
        for (const Json& x : old->a)
            if (const std::string p = path(text_of(x, "path")); !p.empty()) leftovers[p] = text_of(x, "drive");
    const Json* const moves = j.get("moves");
    if (!moves) return;
    for (const Json& x : moves->a) {
        const auto job = std::make_shared<Job>();
        job->status.id = "move-" + std::to_string(++job_number);
        job->status.kind = JobStatus::Move;
        job->status.title = text_of(x, "title");
        job->status.to = path(text_of(x, "to"));
        job->status.added = now_epoch();
        if (const Json* all = x.get("files"))
            for (const Json& o : all->a) {
                Job::File f;
                f.from = path(text_of(o, "from")), f.from_mark = text_of(o, "from_drive");
                f.to = path(text_of(o, "to")), f.to_mark = text_of(o, "to_drive");
                f.bytes = number_of(o, "bytes");
                f.time = number_of(o, "time");
                f.done = number_of(o, "done");
                f.moved = number_of(o, "moved") != 0;
                f.what = {text_of(o, "model"), text_of(o, "role"), static_cast<uint32_t>(number_of(o, "level")), f.from, f.bytes, false};
                if (const Json* sums = o.get("sums"))
                    for (const Json& s : sums->a) f.sums.push_back(static_cast<uint32_t>(std::strtoul(s.s.c_str(), nullptr, 10)));
                if (f.from.empty() || f.to.empty()) continue;
                job->status.bytes += f.bytes;
                job->status.done += f.moved ? f.bytes : f.done;
                job->files.push_back(std::move(f));
            }
        if (job->files.empty() || job->status.to.empty()) continue;
        job->status.path = job->files[0].from;
        jobs.push_back(job);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Looking into folders
// ---------------------------------------------------------------------------------------------------------------------

Browsed Library::browse(const std::string& typed, const std::string& family, const std::string& role, const std::vector<std::string>& ends) const {
    Impl& i = *p_;
    Browsed b;
    Look l;
    std::vector<std::string> places, missing;                 // drives that the user's own places lie on: they are shown when they are away, too
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        l.catalog = i.catalog;
        l.memory = i.memory;
        l.patience = std::min(3.0, i.opt.patience);
        l.deep = false;
        for (const auto& f : i.folders) {
            if (f->shelf.kind == Shelf::Program) continue;
            const auto mark = i.marks.find(f->shelf.path);
            if (f->shelf.state == FolderState::Away && mark != i.marks.end() && files::inside(f->shelf.path, mark->second)) missing.push_back(mark->second);         // (Linux: without it the path leads to another one)
            else places.push_back(files::drive_root(f->shelf.path));
        }
    }
    const std::string path = blank(typed) ? std::string() : files::understood(typed);
    if (path.empty() && !blank(typed)) { b.why = refusal("no_path"); return b; }

    // every drive is asked by a thread of its own: one that sleeps does not keep the others waiting
    std::vector<std::string> roots = files::drive_roots();
    for (const std::string& r : places)
        if (!r.empty() && !contains(roots, r)) roots.push_back(r);
    struct Asked { std::mutex mu; std::condition_variable cv; std::map<std::string, uint64_t> free; std::set<std::string> away; size_t open = 0; };
    const auto room = std::make_shared<Asked>();
    room->open = roots.size();
    for (const std::string& r : roots)
        std::thread([room, r] {
            files::Drive d;
            const Trouble t = files::drive(r, d);
            const std::lock_guard<std::mutex> lock(room->mu);
            if (t == Trouble::None && d.free) room->free[r] = *d.free;
            if (t != Trouble::None) room->away.insert(r);
            --room->open;
            room->cv.notify_all();
        }).detach();

    if (!path.empty()) {
        struct Seen { Trouble trouble = Trouble::NoAnswer; files::Facts facts; std::vector<files::Entry> all; Looked look; std::string at; };
        Seen s;
        within<Seen>(i.opt.patience, [l, path, self = p_]() mutable {
            Seen r;
            r.at = path;
            r.trouble = files::facts(path, r.facts);
            if (r.trouble == Trouble::None && r.facts.file) r.at = files::folder_of(path);  // a file was pasted: its folder is shown
            if (r.trouble == Trouble::None) r.trouble = files::list(r.at, r.all);
            if (r.trouble != Trouble::None) return r;
            l.folder = r.at;
            r.look = look_through(l, self->stop);
            return r;
        }, s);
        b.path = s.at.empty() ? path : s.at;
        b.up = files::folder_of(b.path);
        if (s.trouble == Trouble::None && s.facts.file) b.picked = files::name_of(path);
        if (s.trouble != Trouble::None) b.why = refusal(s.trouble, path);
        for (const files::Entry& e : s.all) {
            const std::string full = files::join(b.path, e.name);
            files::Facts f;
            if (e.folder || (e.link && files::facts(full, f) == Trouble::None && f.folder)) {
                if (!e.hidden) b.folders.push_back(e.name);
                continue;
            }
            const auto x = std::find_if(s.look.files.begin(), s.look.files.end(), [&](const SeenFile& y) { return files::same_path(y.path, full); });
            if (x == s.look.files.end()) {
                const auto named = [&](const std::string& end) { return e.name.size() > end.size() + 1 && files::same_path(e.name.substr(e.name.size() - end.size() - 1), "." + end); };
                if (std::any_of(ends.begin(), ends.end(), named)) b.files.push_back({e.name, e.bytes, "", true});
                else ++b.others;
                continue;
            }
            Browsed::File file;
            file.name = e.name;
            file.bytes = x->bytes;
            file.text = title_of(*l.catalog, x->head);
            if (x->state == FileState::Copying) file.text += ", still being copied";
            if (x->state == FileState::Incomplete) file.text += ", incomplete";
            if (x->state == FileState::Damaged) file.text += ", damaged";
            file.fits = ends.empty() && (family.empty() || x->head.family == family) && (role.empty() || x->head.role == role) && (x->state == FileState::Here || x->state == FileState::Copying);
            b.files.push_back(std::move(file));
        }
        std::sort(b.folders.begin(), b.folders.end(), [](const std::string& x, const std::string& y) { return names_before(x, y); });
        std::stable_sort(b.files.begin(), b.files.end(), [](const Browsed::File& x, const Browsed::File& y) { return x.fits != y.fits ? x.fits : names_before(x.name, y.name); });
    }
    std::unique_lock<std::mutex> lock(room->mu);
    room->cv.wait_for(lock, std::chrono::milliseconds(700), [&] { return room->open == 0; });
    for (const std::string& r : roots) {
        const auto it = room->free.find(r);
        b.drives.push_back({r, drive_name(r), it == room->free.end() ? std::nullopt : std::optional<uint64_t>(it->second), room->away.count(r) > 0});
    }
    for (const std::string& r : missing)
        if (std::none_of(b.drives.begin(), b.drives.end(), [&](const Browsed::Drive& d) { return files::same_path(d.path, r); })) b.drives.push_back({r, r, std::nullopt, true});
    return b;
}

Refusal Library::show(const std::string& typed) const {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        Impl::Known k;
        if (path.empty() || (!i.known(path, k) && std::none_of(i.folders.begin(), i.folders.end(), [&](const auto& f) { return files::same_path(f->shelf.path, path); }))) return refusal("not_known", path.empty() ? typed : path);
    }
    struct Shown { Trouble trouble = Trouble::NoAnswer; bool ok = false; };
    Shown s;
    within<Shown>(i.opt.patience, [path] {
        Shown r;
        files::Facts f;
        r.trouble = files::facts(path, f);
        r.ok = r.trouble == Trouble::None && files::show(path);
        return r;
    }, s);
    if (s.trouble != Trouble::None) return refusal(s.trouble, path);
    return s.ok ? Refusal{} : Refusal{"system", "This computer has no file manager that can be asked. The path: " + path};
}

void Library::drive_speed(const std::string& path, double speed) {
    Impl& i = *p_;
    const std::string root = files::drive_root(files::understood(path));
    const std::lock_guard<std::mutex> lock(i.mu);
    if (speed > 0.0) i.speeds[root] = speed;
    else i.speeds.erase(root);
    i.dirty = i.silent = true;
    i.wake();
}

}  // namespace bfuzed
