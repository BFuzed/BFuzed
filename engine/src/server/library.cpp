// The library (server/library.hpp): the user's places, when a folder is looked at, and what is told.
//
// Two kinds of threads, and both only while there is something to do. Each look at a folder has one: it may have to wait for a drive, and nobody waits with it. And one attends to everything else: it begins looks
// that are due, makes the new picture, tells the news, writes down what was learned; it ends when nothing is left.
#include "server/library_parts.hpp"
#include "server/model_names.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>

#include "bfuzed_format.hpp"
#include "product.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
using namespace shelf;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::milliseconds;

namespace {
double now_epoch() { return duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
Clock::duration in(double seconds) { return duration_cast<Clock::duration>(duration<double>(seconds)); }

// ---- JSON

Json text(const std::string& s) {
    Json j;
    j.type = Json::Str;
    j.s = s;
    return j;
}
Json number(uint64_t n) {
    Json j;
    j.type = Json::Num;
    j.s = std::to_string(n);
    return j;
}
Json object() {
    Json j;
    j.type = Json::Obj;
    return j;
}
Json array() {
    Json j;
    j.type = Json::Arr;
    return j;
}
void put(Json& j, const std::string& key, Json v) {
    for (auto& [k, x] : j.o)
        if (k == key) { x = std::move(v); return; }
    j.o.emplace_back(key, std::move(v));
}
std::string text_of(const Json* j, const char* key) {
    const Json* v = j ? j->get(key) : nullptr;
    return v && v->is_str() ? v->s : "";
}
uint64_t number_of(const Json* j, const char* key) {
    const Json* v = j ? j->get(key) : nullptr;
    return v && v->type == Json::Num ? std::strtoull(v->s.c_str(), nullptr, 10) : 0;
}
const std::vector<Json>& list_of(const Json* j, const char* key) {
    static const std::vector<Json> none;
    const Json* v = j ? j->get(key) : nullptr;
    return v && v->type == Json::Arr ? v->a : none;
}

bool contains(const std::vector<std::string>& list, const std::string& path) {
    return std::any_of(list.begin(), list.end(), [&](const std::string& x) { return files::same_path(x, path); });
}
void take_out(std::vector<std::string>& list, const std::string& path) {
    std::erase_if(list, [&](const std::string& x) { return files::same_path(x, path); });
}

std::string saved(const LibraryOptions& o, const std::string& path) { return o.to_saved ? o.to_saved(path) : path; }
std::string restored(const LibraryOptions& o, const std::string& path) { return files::understood(o.from_saved ? o.from_saved(path) : path); }

FolderState folder_state(const Looked& r) {
    switch (r.trouble) {
        case Trouble::None: return r.stopped ? FolderState::TooMuch : FolderState::Here;
        case Trouble::NotThere: return FolderState::Gone;
        case Trouble::Away: return FolderState::Away;
        case Trouble::NoRight: return FolderState::NoRight;
        default: return FolderState::NoAnswer;
    }
}

// Every whole file of a model that is in use, by its title. Tokenizers come with the program: nobody misses them.
struct Whole { std::string family, level, role, path; };
std::map<std::string, Whole> whole_files(const Picture& p) {
    std::map<std::string, Whole> all;
    for (const ModelInfo& m : p.models)
        for (const LevelInfo& l : m.levels)
            for (const FileInfo& f : l.files) {
                if (f.state != FileState::Here || f.by == FoundBy::Program || f.role == "tokenizer") continue;
                if (f.role == kRoleModel) all.emplace(l.title, Whole{m.id, l.id, f.role, f.path});
                else all.emplace(f.title + " of " + m.title, Whole{m.id, {}, f.role, f.path});
            }
    return all;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The picture's own questions
// ---------------------------------------------------------------------------------------------------------------------

const FileInfo* LevelInfo::file(const std::string& role) const {
    for (const FileInfo& f : files)
        if (f.role == role) return &f;
    return nullptr;
}
const LevelInfo* ModelInfo::level(const std::string& which) const {
    for (const LevelInfo& l : levels)
        if (l.id == which || l.id == kProductName + which) return &l;
    return nullptr;
}
bool ModelInfo::here() const {
    return bytes || std::any_of(levels.begin(), levels.end(), [](const LevelInfo& l) { return l.model().state != FileState::Missing; });
}
const ModelInfo* Picture::model(const std::string& family) const {
    for (const ModelInfo& m : models)
        if (m.id == family) return &m;
    return nullptr;
}
const LevelInfo* Picture::level(const std::string& family, const std::string& level) const {
    const ModelInfo* const m = model(family);
    return m ? m->level(level) : nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// What is kept
// ---------------------------------------------------------------------------------------------------------------------

Library::Impl::Impl(LibraryOptions o, std::function<void(const LibraryEvent&)> h) : opt(std::move(o)), heard(std::move(h)) {
    catalog = complete(opt.catalog);
    std::string note;
    load_places(note);
    for (const auto& [role, path] : opt.given) {
        Choice c;
        c.role = role;
        c.path = files::understood(path);
        c.given = true;
        if (!c.path.empty()) given.push_back(std::move(c));
    }
    load_memory();
    arrange();
}

void Library::Impl::load_places(std::string& note) {
    places = {};
    places_file = opt.places.empty() ? object() : read_own_json(opt.places, note);
    if (places_file.type != Json::Obj) places_file = object();
    const auto path = [&](const Json& j) { return j.is_str() ? restored(opt, j.s) : std::string(); };
    if (const std::string m = text_of(&places_file, "models_folder"); !m.empty()) places.models = restored(opt, m);
    for (const Json& j : list_of(&places_file, "folders"))
        if (const std::string p = path(j); !p.empty() && !contains(places.folders, p)) places.folders.push_back(p);
    for (const Json& j : list_of(&places_file, "hidden"))
        if (const std::string p = path(j); !p.empty()) places.hidden.push_back(p);
    for (const Json& j : list_of(&places_file, "chosen")) {
        Choice c;
        c.family = text_of(&j, "model");
        c.role = text_of(&j, "role");
        c.level = static_cast<uint32_t>(number_of(&j, "level"));
        c.bytes = number_of(&j, "bytes");
        c.path = restored(opt, text_of(&j, "path"));
        if (!c.family.empty() && !c.role.empty() && !c.path.empty()) places.chosen.push_back(std::move(c));
    }
}

bool Library::Impl::save_places(std::string& err) {
    if (opt.places.empty()) return true;
    put(places_file, "version", number(1));
    put(places_file, "models_folder", places.models.empty() ? Json{} : text(saved(opt, places.models)));
    Json other = array(), chosen = array(), hidden = array();
    for (const std::string& f : places.folders) other.a.push_back(text(saved(opt, f)));
    for (const std::string& f : places.hidden) hidden.a.push_back(text(saved(opt, f)));
    for (const Choice& c : places.chosen) {
        Json j = object();
        put(j, "model", text(c.family));
        put(j, "role", text(c.role));
        if (c.role == kRoleModel) put(j, "level", number(c.level));
        put(j, "path", text(saved(opt, c.path)));
        put(j, "bytes", number(c.bytes));
        chosen.a.push_back(std::move(j));
    }
    put(places_file, "folders", std::move(other));
    put(places_file, "chosen", std::move(chosen));
    put(places_file, "hidden", std::move(hidden));
    return write_whole(opt.places, json_dumps(places_file), err);
}

// What was seen last: so that nothing is read twice, and that the files on a drive that is away have a row.
void Library::Impl::load_memory() {
    if (opt.memory.empty()) return;
    std::string note;
    const Json j = read_own_json(opt.memory, note);
    const bool same = text_of(&j, "program") == kProductVersion && number_of(&j, "catalog") == static_cast<uint64_t>(catalog->serial);
    auto all = std::make_shared<Memory>();
    for (const Json& x : list_of(&j, "files")) {
        Remembered r;
        r.bytes = number_of(&x, "bytes");
        r.time = number_of(&x, "time");
        r.damaged = number_of(&x, "damaged");
        r.head.kind = static_cast<FileHead::Kind>(std::min<uint64_t>(number_of(&x, "kind"), FileHead::Damaged));
        r.head.family = text_of(&x, "model");
        r.head.role = text_of(&x, "role");
        r.head.level = static_cast<uint32_t>(number_of(&x, "level"));
        r.head.bytes = number_of(&x, "whole");
        r.head.mark = text_of(&x, "mark");
        r.head.format = text_of(&x, "format");
        r.head.ended = true;
        const std::vector<Json>& wrong = list_of(&x, "wrong");
        for (size_t n = 0; n + 1 < wrong.size(); n += 2) r.wrong.push_back({std::strtoull(wrong[n].s.c_str(), nullptr, 10), std::strtoull(wrong[n + 1].s.c_str(), nullptr, 10)});
        if (const Json* w = x.get("weights"); w && w->a.size() == 3) r.weights = {std::strtoull(w->a[0].s.c_str(), nullptr, 10), std::strtoull(w->a[1].s.c_str(), nullptr, 10), std::strtoull(w->a[2].s.c_str(), nullptr, 10)};
        const bool ours = r.head.kind == FileHead::Model || r.head.kind == FileHead::Part;
        const CatalogFamily* const f = catalog->family(r.head.family);
        if (ours ? !f : !same) continue;                      // another catalogue or program may know what this one did not
        if (f) r.head.arch = f->arch;
        if (const std::string p = restored(opt, text_of(&x, "path")); !p.empty()) all->emplace(p, std::move(r));
    }
    memory = std::move(all);
    for (const Json& x : list_of(&j, "drives"))
        if (const std::string p = restored(opt, text_of(&x, "folder")); !p.empty()) marks[p] = text_of(&x, "drive");
}

void Library::Impl::save_memory() {
    if (opt.memory.empty()) return;
    std::shared_ptr<const Memory> all;
    uint64_t serial = 0;
    std::vector<std::pair<std::string, bool>> where;
    Json j = object(), list = array(), drives = array();
    {
        const std::lock_guard<std::mutex> lock(mu);
        memory_changed = false;
        all = memory;
        serial = static_cast<uint64_t>(catalog->serial);
        for (const auto& f : folders) {
            where.emplace_back(f->shelf.path, f->deep);
            const auto mark = marks.find(f->shelf.path);
            if (mark == marks.end()) continue;
            Json x = object();
            put(x, "folder", text(saved(opt, f->shelf.path)));
            put(x, "drive", text(mark->second));
            drives.a.push_back(std::move(x));
        }
    }
    put(j, "version", number(1));
    put(j, "program", text(kProductVersion));
    put(j, "catalog", number(serial));
    for (const auto& [path, r] : *all) {
        if (std::none_of(where.begin(), where.end(), [&](const auto& w) { return w.second ? files::inside(path, w.first) : files::same_path(files::folder_of(path), w.first); })) continue;
        Json x = object();
        put(x, "path", text(saved(opt, path)));
        put(x, "bytes", number(r.bytes));
        put(x, "time", number(r.time));
        put(x, "kind", number(static_cast<uint64_t>(r.head.kind)));
        if (!r.head.family.empty()) put(x, "model", text(r.head.family));
        if (!r.head.role.empty()) put(x, "role", text(r.head.role));
        if (r.head.level) put(x, "level", number(r.head.level));
        if (r.head.bytes) put(x, "whole", number(r.head.bytes));
        if (!r.head.mark.empty()) put(x, "mark", text(r.head.mark));
        if (!r.head.format.empty()) put(x, "format", text(r.head.format));
        if (r.damaged) put(x, "damaged", number(r.damaged));
        if (!r.wrong.empty()) {
            Json w = array();
            for (const Stretch& s : r.wrong) w.a.push_back(number(s.at)), w.a.push_back(number(s.bytes));
            put(x, "wrong", std::move(w));
        }
        if (r.weights.dense) {
            Json w = array();
            for (const uint64_t b : {r.weights.dense, r.weights.experts, r.weights.ram}) w.a.push_back(number(b));
            put(x, "weights", std::move(w));
        }
        list.a.push_back(std::move(x));
    }
    put(j, "files", std::move(list));
    put(j, "drives", std::move(drives));
    std::string err;
    write_whole(opt.memory, json_dumps(j), err);              // without it everything is read once more next time
}

// ---------------------------------------------------------------------------------------------------------------------
// The folders
// ---------------------------------------------------------------------------------------------------------------------

std::string Library::Impl::models_folder() const {
    if (!opt.models_folder.empty()) return files::understood(opt.models_folder);
    return !places.models.empty() ? places.models : opt.own.empty() ? std::string() : opt.own[0];
}

std::vector<const Choice*> Library::Impl::choices() const {
    std::vector<const Choice*> all;
    for (const Choice& c : given) all.push_back(&c);
    for (const Choice& c : places.chosen) all.push_back(&c);
    return all;
}

Library::Impl::Folder* Library::Impl::find(const std::string& path, bool deep) {
    for (const auto& f : folders)
        if (f->deep == deep && files::same_path(f->shelf.path, path)) return f.get();
    return nullptr;
}

void Library::Impl::arrange() {
    struct Wanted { std::string path; Shelf::Kind kind; bool deep, fixed; };
    std::vector<Wanted> want;
    const auto add = [&](const std::string& path, Shelf::Kind kind, bool fixed = false) {
        const bool deep = kind != Shelf::Beside;
        if (!path.empty() && std::none_of(want.begin(), want.end(), [&](const Wanted& w) { return w.deep == deep && files::same_path(w.path, path); })) want.push_back({path, kind, deep, fixed});
    };
    add(models_folder(), Shelf::Models, !opt.models_folder.empty());
    for (const std::string& f : places.folders) add(f, Shelf::Other);
    for (size_t i = 0; i < opt.own.size(); ++i)               // the program's own ones stay on the list when the user has named another one for his downloads
        if (i || opt.models_folder.empty()) add(opt.own[i], Shelf::Other, true);
    for (const std::string& f : opt.program) add(f, Shelf::Program);
    for (const Choice* c : choices()) add(files::folder_of(c->path), Shelf::Beside);

    std::vector<std::unique_ptr<Folder>> now;
    for (const Wanted& w : want) {
        std::unique_ptr<Folder> f;
        for (auto& x : folders)
            if (x && x->deep == w.deep && files::same_path(x->shelf.path, w.path)) f = std::move(x);
        if (!f) {
            f = std::make_unique<Folder>();
            f->shelf.path = w.path;
            f->deep = w.deep;
            f->due = Clock::now();
            // until it was looked at: as it was last time
            auto last = std::make_shared<Looked>();
            for (const auto& [path, r] : *memory) {
                if ((r.head.kind != FileHead::Model && r.head.kind != FileHead::Part) || !(w.deep ? files::inside(path, w.path) : files::same_path(files::folder_of(path), w.path))) continue;
                SeenFile s;
                s.path = path;
                s.head = r.head;
                s.bytes = s.have = r.bytes;
                s.damaged = r.damaged;
                s.weights = r.weights;
                if (r.damaged) s.state = FileState::Damaged;
                last->files.push_back(std::move(s));
            }
            if (!last->files.empty()) f->shelf.seen = std::move(last);
        }
        f->shelf.kind = w.kind;
        f->shelf.fixed = w.fixed;
        now.push_back(std::move(f));
    }
    for (const auto& x : folders)
        if (x) {
            unwatch.insert(unwatch.end(), x->links.begin(), x->links.end());
            if (std::none_of(now.begin(), now.end(), [&](const auto& f) { return files::same_path(f->shelf.path, x->shelf.path); })) unwatch.push_back(x->shelf.path);
        }
    folders = std::move(now);
    dirty = true;
}

// Which model a file of the command line belongs to is known when it has been looked at.
void Library::Impl::settle_given() {
    for (Choice& c : given) {
        const Folder* const f = c.family.empty() ? find(files::folder_of(c.path), false) : nullptr;
        if (!f || !f->shelf.seen) continue;
        for (const SeenFile& s : f->shelf.seen->files)
            if (files::same_path(s.path, c.path)) c.family = s.head.family, c.role = s.head.role, c.level = s.head.level, c.bytes = s.whole();
    }
}

void Library::Impl::begin_look(Folder& f) {
    Look l;
    l.folder = f.shelf.path;
    l.deep = f.deep;
    l.patience = opt.patience;
    l.catalog = catalog;
    l.memory = memory;
    if (const auto mark = marks.find(f.shelf.path); mark != marks.end()) l.mark = mark->second;
    if (!f.deep)
        for (const Choice* c : choices())
            if (files::same_path(files::folder_of(c->path), f.shelf.path)) l.wanted.push_back(c->path);
    f.looking = true;
    f.late = f.again = f.at_once = false;
    f.due.reset();
    f.began = Clock::now();
    ++f.round;
    ++threads;
    const bool own = f.looks == 0 && !opt.own.empty() && f.shelf.kind == Shelf::Models && files::same_path(f.shelf.path, opt.own[0]);
    std::thread([self = shared_from_this(), w = watch, l = std::move(l), round = f.round, own] {
        files::Facts there;
        if (own && files::facts(l.folder, there) == Trouble::NotThere) files::make_folder(l.folder);                       // the program's own one is there from the start, so that somebody can put something into it
        const bool watched = w && w->add(l.folder, l.deep);   // first, so that nothing that happens meanwhile is missed
        Looked r = look_through(l, self->stop);
        for (const std::string& link : r.links)
            if (w) w->add(link, true);
        self->seen(l.folder, l.deep, round, watched, std::move(r));
    }).detach();
}

void Library::Impl::seen(const std::string& path, bool deep, uint64_t round, bool watched, Looked r) {
    const std::lock_guard<std::mutex> lock(mu);
    --threads;
    Folder* const f = find(path, deep);
    if (f && f->round == round && !stopping) take(*f, watched, std::move(r));
    else if (!f && watched) unwatch.push_back(path);
    wake();
}

void Library::Impl::take(Folder& f, bool watched, Looked r) {
    const FolderState was = f.shelf.state, is = folder_state(r);
    const bool first = f.looks == 0, back = was != FolderState::Here && was != FolderState::TooMuch;
    f.looking = f.late = false;
    f.ended = Clock::now();
    f.took = r.seconds;
    ++f.looks;
    f.shelf.watched = watched;
    f.shelf.state = is;
    for (const std::string& l : f.links)
        if (!contains(r.links, l)) unwatch.push_back(l);
    f.links = r.links;
    if (first || back) silent_paths.insert(f.shelf.path);     // a drive that comes back brings nothing new
    silent_paths.insert(f.hush.begin(), f.hush.end());
    if (!f.again) f.hush.clear();
    for (auto& [path, x] : r.learned) {                       // a check that has ended meanwhile knows more than the head of the file
        const auto c = checked.find(path);
        if (c == checked.end()) continue;
        if (c->second.bytes != x.bytes || c->second.time != x.time) { checked.erase(c); continue; }                        // it is another file now
        x.damaged = c->second.damaged, x.wrong = c->second.wrong;
        for (SeenFile& s : r.files)
            if (s.path == path && (s.state == FileState::Here || s.state == FileState::Damaged)) s.damaged = x.damaged, s.state = x.damaged ? FileState::Damaged : FileState::Here;
    }

    if (is == FolderState::Here || is == FolderState::TooMuch) {
        auto m = std::make_shared<Memory>();
        if (is == FolderState::Here)                          // of what lay in this folder only what is there now is kept
            for (const auto& [path, x] : *memory) {
                if (!(f.deep ? files::inside(path, f.shelf.path) : files::same_path(files::folder_of(path), f.shelf.path))) m->emplace(path, x);
            }
        else *m = *memory;
        const bool more = r.learned.size() + m->size() != memory->size() || std::any_of(r.learned.begin(), r.learned.end(), [&](const auto& x) {
            const auto it = memory->find(x.first);
            return it == memory->end() || it->second.bytes != x.second.bytes || it->second.time != x.second.time || it->second.damaged != x.second.damaged;
        });
        for (auto& [path, x] : r.learned) m->insert_or_assign(path, x);
        if (more) memory = std::move(m), memory_changed = true;
        if (const std::string mark = mark_of(r.drive); !r.files.empty() && !mark.empty() && marks[f.shelf.path] != mark) marks[f.shelf.path] = mark, memory_changed = true;

        // A file that is all there and that somebody still holds: the word that he let go may have been the last one.
        const bool nearly = std::any_of(r.files.begin(), r.files.end(), [](const SeenFile& s) { return s.state == FileState::Copying && s.have == s.whole(); });
        const bool unsure = !watched && r.copying();
        f.tries = nearly || unsure ? f.tries + 1 : 0;
        if ((nearly || unsure) && f.tries < 30) f.due = f.ended + in(std::min(30.0, 0.5 * f.tries));
    } else {                                                  // what lay there keeps its row while the drive is away
        if (f.shelf.seen && is != FolderState::Gone) r.files = f.shelf.seen->files, r.others.clear();
        if (f.tries > 0 && --f.tries > 0) f.due = f.ended + in(f.tries > 1 ? 1.5 : 4.0);
    }
    f.shelf.seen = std::make_shared<Looked>(std::move(r));
    if (f.again) f.due = f.at_once ? f.ended : f.ended + in(std::max(0.15, 20.0 * f.took));
    settle_given();
    dirty = true;
}

// Something has happened in a folder. Most of it does not concern us: half files of downloads, what other programs write beside the models.
void Library::Impl::on_news(const FolderNews& n) {
    if (stop) return;
    if (n.kind == FolderNews::Names || n.kind == FolderNews::Content) {
        const std::string name = files::name_of(n.path);
        if (!n.path.empty() && unfinished_name(name) && name.find(".bfuzed.") == std::string::npos) return;
        if (!n.path.empty() && unfinished_name(name) && n.kind == FolderNews::Content) return;
    }
    std::unique_lock<std::mutex> lock(mu);
    if (stopping) return;
    const When now = Clock::now();
    if (n.kind == FolderNews::Drives) {
        std::vector<std::pair<std::string, std::string>> here;
        for (const auto& f : folders) {
            if (f->shelf.state != FolderState::Here && f->shelf.state != FolderState::TooMuch) f->tries = 3, f->due = now + in(0.3);                        // the system announces a drive before its folders can be read
            else if (f->shelf.seen) here.emplace_back(f->shelf.path, f->shelf.seen->drive.root);
        }
        again("away");
        wake();
        lock.unlock();
        std::vector<std::string> other;                       // where something else is mounted than was when it was looked at
        for (const auto& [path, root] : here)
            if (files::drive_root(path) != root) other.push_back(path);
        lock.lock();
        if (stopping || other.empty()) return;
        for (const auto& f : folders)
            if (contains(other, f->shelf.path)) f->due = std::min(f->due.value_or(When::max()), now + in(0.3));
        return wake();
    }
    for (const auto& f : folders) {
        const bool mine = files::same_path(f->shelf.path, n.folder), linked = !mine && contains(f->links, n.folder);
        if (!mine && !linked) continue;
        if (n.kind == FolderNews::Lost) {
            f->shelf.watched = false;
            f->due = now + in(1.0);                           // not at once: whoever takes out the drive must not find it in use again
            continue;
        }
        double wait = 0.15;
        if (n.kind == FolderNews::Content) {
            const Looked* const s = f->shelf.seen.get();
            const auto file = s ? std::find_if(s->files.begin(), s->files.end(), [&](const SeenFile& x) { return files::same_path(x.path, n.path); }) : std::vector<SeenFile>::const_iterator{};
            const bool known = s && file != s->files.end(), open = s && s->open.count(n.path);
            if (known && file->state == FileState::Copying) wait = 1.0;
            if (!known && !open && !worth_a_look(files::name_of(n.path), 1)) {
                // another name: only a large file that nobody has judged yet is worth a look
                if (memory->count(n.path)) continue;
                const bool deep = f->deep;
                lock.unlock();
                files::Facts x;
                const bool large = files::facts(n.path, x) == Trouble::None && x.file && worth_a_look(files::name_of(n.path), x.bytes);
                lock.lock();
                if (!large || stopping) return;
                wait = 1.0;
                Folder* const again = find(n.folder, deep);
                if (!again) return;
                again->due = std::min(again->due.value_or(When::max()), now + in(wait));
                return wake();
            }
        }
        const When then = std::max(now + in(wait), f->ended + in(std::min(10.0, 20.0 * f->took)));                                                          // a folder that is always busy costs a twentieth of a core at the most
        if (f->looking) f->again = true;
        else f->due = std::min(f->due.value_or(When::max()), then);
    }
    wake();
}

// ---------------------------------------------------------------------------------------------------------------------
// The one that attends
// ---------------------------------------------------------------------------------------------------------------------

void Library::Impl::wake() {
    news.notify_all();
    if (attending || stopping || !started) return;
    attending = true;
    std::thread([self = shared_from_this()] { self->attend(); }).detach();
}

void Library::Impl::attend() {
    std::unique_lock<std::mutex> lock(mu);
    while (!stopping) {
        const When now = Clock::now();
        When next = When::max();
        bool waits = false;
        for (const auto& f : folders) {
            if (!f->looking && f->due && *f->due <= now) begin_look(*f);
            if (f->looking && !f->late) {
                const When limit = f->began + in(opt.patience + 1.0);
                if (now >= limit) {                           // nobody waits any longer; its answer is taken when it comes
                    f->late = true;
                    if (f->shelf.state == FolderState::Looking || files::on_another_computer(f->shelf.path)) f->shelf.state = files::on_another_computer(f->shelf.path) ? FolderState::NoAnswer : FolderState::Looking;
                    dirty = true;
                } else {
                    next = std::min(next, limit);
                    waits = true;
                }
            } else if (!f->looking && f->due) {
                next = std::min(next, *f->due);
                waits = true;
            }
        }
        if (dirty) { repaint(); continue; }
        if (!unwatch.empty()) {
            const std::vector<std::string> gone = std::move(unwatch);
            unwatch.clear();
            const auto w = watch;
            lock.unlock();
            for (const std::string& path : gone)
                if (w) w->remove(path);
            lock.lock();
            continue;
        }
        for (auto it = going.begin(); it != going.end();) {
            if (it->second.second > now) { next = std::min(next, it->second.second), waits = true, ++it; continue; }
            if (!whole_files(*picture).count(it->first)) events.push_back(it->second.first);
            it = going.erase(it);
        }
        if (!events.empty()) {
            const LibraryEvent e = std::move(events.front());
            events.pop_front();
            lock.unlock();
            if (heard) heard(e);
            lock.lock();
            continue;
        }
        if (!waits && memory_changed && !saving) {            // bringing it to the drive takes its time: nobody waits with it
            saving = true;
            std::thread([self = shared_from_this()] {
                self->save_memory();
                const std::lock_guard<std::mutex> inner(self->mu);
                self->saving = false;
                if (self->memory_changed) self->wake();
                self->news.notify_all();
            }).detach();
        }
        if (!waits) break;
        news.wait_until(lock, next);
    }
    attending = false;
    news.notify_all();
}

void Library::Impl::repaint() {
    dirty = false;
    Scene s;
    s.catalog = catalog;
    s.places = &places;
    s.given = given;
    s.speeds = speeds;
    for (const auto& f : folders) s.shelves.push_back(&f->shelf);
    if (std::all_of(folders.begin(), folders.end(), [](const auto& f) { return f->looks > 0 || f->late; })) {
        double last = 0.0;
        for (const auto& f : folders)
            if (f->looks) last = std::max(last, now_epoch() - duration<double>(Clock::now() - f->ended).count());
        looked = last ? last : now_epoch();
    }
    s.looked = looked;
    const std::shared_ptr<Picture> p = paint(s);
    for (ModelInfo& m : p->models) m.text = model_text(m);
    p->copying = std::any_of(folders.begin(), folders.end(), [](const auto& f) { return f->shelf.state == FolderState::Here && f->shelf.seen && f->shelf.seen->copying(); });
    p->serial = picture->serial;

    // what came and what went, seen from the user: a file that only has another place now is no news
    const auto before = whole_files(*picture), after = whole_files(*p);
    const auto quiet = [&](const std::string& path) { return silent || std::any_of(silent_paths.begin(), silent_paths.end(), [&](const std::string& x) { return files::inside(path, x); }); };
    for (const auto& [title, w] : after) {
        const bool waited = going.erase(title) > 0;
        if (before.count(title) || waited || quiet(w.path) || !picture->looked) continue;
        events.push_back({LibraryEvent::Came, w.family, w.level, w.role, w.path, "New: " + title + ".", {}});
    }
    for (const auto& [title, w] : before) {
        if (after.count(title) || quiet(w.path)) continue;
        const LevelInfo* const l = p->level(w.family, w.level.empty() && p->model(w.family) && !p->model(w.family)->levels.empty() ? p->model(w.family)->levels[0].id : w.level);
        const FileInfo* const f = l ? l->file(w.role) : nullptr;
        if (f && (f->state == FileState::Away || f->state == FileState::NoAnswer || f->state == FileState::NoRight)) continue;                              // its drive has gone, not the file
        going[title] = {LibraryEvent{LibraryEvent::Gone, w.family, w.level, w.role, w.path, "Gone: " + title + ".", {}}, Clock::now() + in(1.5)};
    }
    silent = false;
    silent_paths.clear();

    Picture still = *p;                                       // without what changes all the time and means nothing
    still.serial = 0;
    still.looked = still.looked > 0.0;
    for (FolderInfo& f : still.folders) f.free.reset();
    std::string text = to_json(still);
    if (text != told) {
        told = std::move(text);
        ++p->serial;
        events.push_front({LibraryEvent::Changed, {}, {}, {}, {}, {}, {}});
    }
    picture = p;
    news.notify_all();
}

uint64_t Library::Impl::ask(Folder& f, const std::string& path) {
    if (std::find(f.hush.begin(), f.hush.end(), path) == f.hush.end()) f.hush.push_back(path);
    if (f.looking && !f.late) f.again = f.at_once = true;     // the one that is under way may have passed the place already
    else if (!f.looking) f.due = Clock::now();
    return f.looks + (f.looking && !f.late ? 2 : 1);
}

void Library::Impl::ask_all(const std::string& path) {
    for (const auto& f : folders)
        if (holds(*f, path)) ask(*f, path);
    wake();
}

bool Library::Impl::wait_for(std::unique_lock<std::mutex>& lock, const std::vector<Answer>& all, double seconds) {
    return wait_for_looks(lock, seconds, [&] {
        return std::all_of(all.begin(), all.end(), [&](const Answer& a) {
            const Folder* const f = find(a.folder, a.deep);
            return !f || f->looks >= a.looks || f->late;
        });
    });
}

bool Library::Impl::wait_for_looks(std::unique_lock<std::mutex>& lock, double seconds, const std::function<bool()>& done) {
    return news.wait_until(lock, Clock::now() + in(seconds), [&] { return stopping || (done() && !dirty); }) && !stopping;
}

void Library::Impl::rearranged(std::unique_lock<std::mutex>& lock) {
    arrange();
    silent = true;                                            // he knows
    wake();
    if (started) wait_for_looks(lock, 1.0, [] { return true; });
}

// ---------------------------------------------------------------------------------------------------------------------
// The library
// ---------------------------------------------------------------------------------------------------------------------

Library::Library(LibraryOptions opt, std::function<void(const LibraryEvent&)> heard) : p_(std::make_shared<Impl>(std::move(opt), std::move(heard))) {}

Library::~Library() { stop(); }

void Library::start() {
    Impl& i = *p_;
    const std::weak_ptr<Impl> weak = p_;
    auto w = std::make_shared<FolderWatch>([weak](const FolderNews& n) {
        if (const auto self = weak.lock()) self->on_news(n);
    });
    const std::lock_guard<std::mutex> lock(i.mu);
    if (i.started || i.stopping) return;
    i.started = true;
    i.watch = std::move(w);
    i.load_moves();
    i.wake();
    i.start_work();
}

void Library::stop() {
    Impl& i = *p_;
    std::shared_ptr<FolderWatch> w;
    {
        std::unique_lock<std::mutex> lock(i.mu);
        if (i.stopping) return;
        i.stopping = true;
        i.stop = true;
        i.news.notify_all();
        // whoever is still busy with a drive that does not answer is left behind: he holds what he needs and changes nothing any more
        i.news.wait_for(lock, std::chrono::seconds(1), [&] { return !i.attending && !i.working && i.threads == 0; });
        i.news.wait_for(lock, std::chrono::seconds(5), [&] { return !i.attending && !i.working && !i.saving; });
        w = std::move(i.watch);
        if (!i.memory_changed) return;
    }
    i.save_memory();
}

bool Library::wait(double seconds) const {
    std::unique_lock<std::mutex> lock(p_->mu);
    return p_->wait_for_looks(lock, seconds, [&] { return p_->picture->looked > 0.0; });
}

std::shared_ptr<const Picture> Library::picture() const {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    if (i.picture->copying && Clock::now() - i.grown > milliseconds(900)) {                 // somebody shows how far it is
        i.grown = Clock::now();
        for (const auto& f : i.folders)
            if (f->shelf.seen && f->shelf.seen->copying() && !f->looking) f->due = i.grown;
        i.wake();
    }
    return i.picture;
}

void Library::set_catalog(std::shared_ptr<const Catalog> catalog) {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    i.catalog = complete(std::move(catalog));
    auto m = std::make_shared<Memory>();                      // what nobody knew yesterday may be known today
    for (const auto& [path, r] : *i.memory)
        if ((r.head.kind == FileHead::Model || r.head.kind == FileHead::Part) && i.catalog->family(r.head.family)) m->emplace(path, r);
    i.memory = std::move(m);
    i.memory_changed = i.silent = i.dirty = true;
    for (const auto& f : i.folders) i.ask(*f, f->shelf.path);
    i.wake();
}

void Library::somebody_looks() {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    const auto now = Clock::now();
    for (const auto& f : i.folders)
        if (!f->looking && (!f->shelf.watched || f->shelf.state != FolderState::Here || (i.watch && !i.watch->in_place(f->shelf.path))) && now - f->ended > std::chrono::seconds(3)) f->due = now;
    i.again("away");                                          // (nobody tells when another computer is there again)
    i.wake();
}

void Library::look(const std::string& path) {
    Impl& i = *p_;
    const std::string p = files::understood(path);
    const std::lock_guard<std::mutex> lock(i.mu);
    i.ask_all(p);
}

Refreshed Library::refresh() {
    Impl& i = *p_;
    Refreshed r;
    std::unique_lock<std::mutex> lock(i.mu);
    const auto before = whole_files(*i.picture);
    const bool first = i.picture->looked == 0.0;
    std::vector<Impl::Answer> all;                            // each folder from its beginning on, from now on
    for (const auto& f : i.folders) all.push_back({f->shelf.path, f->deep, i.ask(*f, f->shelf.path)});
    i.wake();
    i.wait_for(lock, all, i.opt.patience + 1.5);
    for (const Impl::Answer& a : all) {
        const Impl::Folder* const f = i.find(a.folder, a.deep);
        if (f && f->looks < a.looks && f->shelf.kind != Shelf::Program && !contains(r.silent, a.folder)) r.silent.push_back(a.folder);
    }
    const auto after = whole_files(*i.picture);
    for (const auto& [title, w] : after)
        if (!before.count(title) && !first) r.came.push_back(title);
    for (const auto& [title, w] : before)
        if (!after.count(title)) r.gone.push_back(title);
    for (const auto& title : r.gone) i.going.erase(title);
    std::string s;
    if (!r.came.empty()) s += "New: " + list_words(r.came) + ".";
    if (!r.gone.empty()) s += (s.empty() ? "" : " ") + ("Gone: " + list_words(r.gone)) + ".";
    if (s.empty()) s = "Nothing changed.";
    for (const std::string& f : r.silent) s += " " + f + " does not answer.";
    r.text = std::move(s);
    return r;
}

// ---- places

void Library::Impl::put_choice(Choice c) {
    std::erase_if(places.chosen, [&](const Choice& x) { return x.family == c.family && x.role == c.role && (c.role != kRoleModel || x.level == c.level); });
    take_out(places.hidden, c.path);
    places.chosen.push_back(std::move(c));
}

// What a path has brought, told from the picture as it is now.
Added Library::Impl::answer(const std::string& path, bool folder) const {
    Added a;
    a.path = path;
    a.folder = folder;
    const auto there = [&](const std::string& p) { return !p.empty() && (folder ? files::inside(p, path) : files::same_path(p, path)); };
    for (const ModelInfo& m : picture->models) {
        std::vector<std::string> now;                         // parts that lie there
        bool level_here = false;
        for (const LevelInfo& l : m.levels) {
            level_here = level_here || (l.model().state != FileState::Missing && l.model().state != FileState::Gone);
            for (const FileInfo& f : l.files)
                if (f.role != kRoleModel && there(f.path) && std::find(now.begin(), now.end(), f.role) == now.end()) now.push_back(f.role);
        }
        for (const LevelInfo& l : m.levels) {
            const FileInfo& f = l.model();
            if (f.state == FileState::Missing || f.state == FileState::Gone || (!there(f.path) && now.empty())) continue;
            Added::Level x;
            x.family = m.id;
            x.id = l.id;
            x.title = l.title;
            x.state = l.state;
            x.files = l.files;
            for (const FileInfo& y : l.files)
                if (there(y.path)) x.now.push_back(y.role);
            x.text = added_text(l);
            if (!x.now.empty()) a.levels.push_back(std::move(x));
        }
        if (!level_here && !m.levels.empty())
            for (const std::string& role : now) a.parts.push_back(*m.levels[0].file(role));
    }
    std::stable_sort(a.levels.begin(), a.levels.end(), [](const Added::Level& x, const Added::Level& y) { return (x.state == LevelState::Ready) > (y.state == LevelState::Ready); });
    for (const OtherFile& o : picture->others)
        if (there(o.path)) a.others.push_back(o);
    if (!a.levels.empty()) {
        a.text = a.levels[0].text;
    } else if (!a.parts.empty()) {
        std::vector<std::string> what;
        for (const FileInfo& f : a.parts) what.push_back(f.title);
        a.text = "Found: " + list_words(what) + ". No level of this model is here yet.";
    } else if (!a.others.empty()) {
        std::map<std::string, int> kinds;
        for (const OtherFile& o : a.others) ++kinds[o.name.find_last_of('.') == std::string::npos ? o.name : o.name.substr(o.name.find_last_of('.'))];
        std::vector<std::string> what;
        for (const auto& [ending, n] : kinds) what.push_back(std::to_string(n) + " x " + ending);
        a.text = "The files in this folder are not BFuzed models (" + list_words(what) + ").";
    } else {
        a.text = "No BFuzed model in this folder yet. What is put there is found by itself.";
    }
    return a;
}

Added Library::add(const std::string& typed) {
    Impl& i = *p_;
    Added a;
    a.path = files::understood(typed);
    if (a.path.empty()) { a.why = refusal("no_path"); return a; }
    struct Seen { Trouble trouble = Trouble::NoAnswer; files::Facts facts; std::string words; Looked look; };
    Look l;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        l.catalog = i.catalog;
        l.memory = i.memory;
        l.patience = i.opt.patience;
    }
    Seen s;
    const bool came = within<Seen>(i.opt.patience + 2.0, [l, self = p_, path = a.path]() mutable {
        Seen r;
        r.trouble = files::facts(path, r.facts);
        if (r.trouble != Trouble::None) { r.words = files::last_words(); return r; }
        l.deep = r.facts.folder;
        l.folder = l.deep ? path : files::folder_of(path);
        if (!l.deep) l.wanted = {path};
        r.look = look_through(l, self->stop);
        return r;
    }, s);
    a.folder = s.facts.folder;
    if (!came || s.trouble != Trouble::None) { a.why = refusal(s.trouble, a.path, s.words); return a; }
    if (s.look.trouble != Trouble::None) { a.why = refusal(s.look.trouble, a.folder ? a.path : files::folder_of(a.path), s.look.words); return a; }

    std::unique_lock<std::mutex> lock(i.mu);
    if (i.stopping) { a.why = refusal("stopped"); return a; }
    const auto put = [&](const std::string& path, bool deep, const Looked& look) {          // what was seen just now is not looked for again
        i.arrange();
        if (Impl::Folder* const f = i.find(path, deep); f && !f->looking && f->looks == 0) f->shelf.state = FolderState::Here, f->shelf.seen = std::make_shared<Looked>(look);
    };
    const Places before = i.places;
    if (a.folder) {
        std::vector<std::string> add{a.path};
        if (s.look.stopped) {                                 // a whole drive: the folders in which something was found take its place
            add.clear();
            for (const SeenFile& f : s.look.files)
                if (const std::string p = files::folder_of(f.path); std::none_of(add.begin(), add.end(), [&](const std::string& x) { return files::inside(p, x); })) std::erase_if(add, [&](const std::string& x) { return files::inside(x, p); }), add.push_back(p);
            a.stopped = true;
            if (add.empty()) { a.why = refusal("too_much"); return a; }
        }
        for (const std::string& p : add) {
            const bool covered = std::any_of(i.folders.begin(), i.folders.end(), [&](const auto& f) { return f->deep && f->shelf.kind != Shelf::Program && files::inside(p, f->shelf.path) && f->shelf.state != FolderState::TooMuch; });
            if (!covered) i.places.folders.push_back(p), a.listed.push_back(p);
        }
        for (const SeenFile& f : s.look.files) take_out(i.places.hidden, f.path);
        if (!a.stopped) put(a.path, true, s.look);
        else i.arrange();
    } else {
        const auto f = std::find_if(s.look.files.begin(), s.look.files.end(), [&](const SeenFile& x) { return files::same_path(x.path, a.path); });
        if (f == s.look.files.end()) {
            const auto o = std::find_if(s.look.others.begin(), s.look.others.end(), [&](const OtherFile& x) { return files::same_path(x.path, a.path); });
            const std::string name = files::name_of(a.path);
            a.why = o != s.look.others.end() ? Refusal{o->reason, name + ": " + o->text} : refusal("not_model", name);
            return a;
        }
        if (f->state == FileState::Incomplete) { a.why = refusal("incomplete", title_of(*i.catalog, f->head), part_words(f->have, f->whole())); return a; }
        if (f->state == FileState::Damaged) { a.why = refusal("damaged", files::name_of(a.path)); return a; }
        if (f->state == FileState::NoRight) { a.why = refusal(Trouble::NoRight, a.path); return a; }
        i.put_choice({f->head.family, f->head.role, f->head.level, f->path, f->whole(), false});
        a.path = f->path;
        put(files::folder_of(a.path), false, s.look);
    }
    std::string err;
    if (!i.save_places(err)) {
        i.places = before;
        i.arrange();
        i.wake();
        a.why = {"cannot_save", err};
        return a;
    }
    // a folder that is on the list already is looked at once more, and the answer waits for that
    std::vector<Impl::Answer> all;
    for (const auto& f : i.folders)
        if (i.holds(*f, a.path) || files::inside(f->shelf.path, a.path) || files::same_path(f->shelf.path, a.path)) all.push_back({f->shelf.path, f->deep, i.ask(*f, a.path)});
    i.silent = true;
    i.wake();
    i.wait_for(lock, all, i.opt.patience + 2.0);
    Added r = i.answer(a.path, a.folder);
    r.listed = std::move(a.listed);
    r.stopped = a.stopped;
    if (r.stopped) r.text += " Too much to look through: only what was found in " + std::to_string(static_cast<int>(i.opt.patience)) + " s.";
    return r;
}

Refusal Library::choose(const std::string& family, const std::string& role, const std::string& typed) {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    if (path.empty()) return refusal("no_path");
    std::string wanted;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        const CatalogFamily* const f = i.catalog->family(family);
        if (!f) return refusal("unknown", family);
        wanted = role == kRoleModel ? "a level of " + f->title : "the " + title_of(*i.catalog, family, role, 0);
    }
    Look l;
    std::shared_ptr<const Catalog> catalog;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        l.catalog = catalog = i.catalog;
        l.memory = i.memory;
        l.patience = i.opt.patience;
    }
    SeenFile f;
    const Refusal r = look_at(path, std::move(l), std::shared_ptr<const std::atomic<bool>>(p_, &i.stop), f);
    if (!f.path.empty() && (f.head.family != family || f.head.role != role)) return refusal("other_file", (f.head.role == kRoleModel ? "" : "the ") + title_of(*catalog, f.head), wanted);
    if (r) return r;
    const Added a = add(path);                                // from here on both ways are one
    return a.why;
}

Refusal Library::automatic(const std::string& family, const std::string& role, const std::string& level) {
    Impl& i = *p_;
    std::unique_lock<std::mutex> lock(i.mu);
    const LevelInfo* const l = level.empty() ? nullptr : i.picture->level(family, level);
    const Places before = i.places;
    std::erase_if(i.places.chosen, [&](const Choice& c) { return c.family == family && c.role == role && (role != kRoleModel || level.empty() || (l && c.level == l->number)); });
    if (i.places.chosen.size() == before.chosen.size())
        return std::any_of(i.given.begin(), i.given.end(), [&](const Choice& c) { return c.family == family && c.role == role; }) ? refusal("command_line", title_of(*i.catalog, family, role, l ? l->number : 0)) : refusal("nothing_to_do");
    if (std::string err; !i.save_places(err)) { i.places = before; return {"cannot_save", err}; }
    i.rearranged(lock);
    return {};
}

Refusal Library::forget(const std::string& typed) {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    if (path.empty()) return refusal("no_path");
    std::unique_lock<std::mutex> lock(i.mu);
    if (std::any_of(i.given.begin(), i.given.end(), [&](const Choice& c) { return files::same_path(c.path, path); })) return refusal("command_line", path);
    const Places before = i.places;
    const bool chosen = std::erase_if(i.places.chosen, [&](const Choice& c) { return files::same_path(c.path, path); }) > 0;
    bool found = false;
    for (const auto& f : i.folders) {
        if (!f->deep || f->shelf.kind == Shelf::Program || !f->shelf.seen) continue;
        found = found || std::any_of(f->shelf.seen->files.begin(), f->shelf.seen->files.end(), [&](const SeenFile& s) { return files::same_path(s.path, path); }) ||
                std::any_of(f->shelf.seen->others.begin(), f->shelf.seen->others.end(), [&](const OtherFile& o) { return files::same_path(o.path, path); });
    }
    if (found && !contains(i.places.hidden, path)) i.places.hidden.push_back(path);
    if (!chosen && !found) return refusal("not_known", path);
    if (std::string err; !i.save_places(err)) { i.places = before; return {"cannot_save", err}; }
    i.rearranged(lock);
    return {};
}

Refusal Library::set_models_folder(const std::string& typed) {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    if (path.empty()) return refusal("no_path");
    if (!i.opt.models_folder.empty()) return refusal("command_line", i.opt.models_folder);
    struct Seen { Trouble trouble = Trouble::NoAnswer; Refusal why; };
    Seen s;
    const bool came = within<Seen>(i.opt.patience + 2.0, [path] {
        Seen r;
        files::Facts f;
        r.trouble = files::facts(path, f);
        if (r.trouble == Trouble::NotThere) r.trouble = files::make_folder(path);           // a name for a new one is as good
        if (r.trouble != Trouble::None) { r.why = refusal(r.trouble, path); return r; }
        if (f.file) { r.why = refusal("not_folder", path); return r; }
        files::Drive d;
        if (files::drive(path, d) == Trouble::None && d.largest && d.largest < 0x100000000ull) r.why = refusal("small_files", d.name, d.system);
        return r;
    }, s);
    if (!came) return refusal(Trouble::NoAnswer, path);
    if (s.why) return s.why;
    std::unique_lock<std::mutex> lock(i.mu);
    const std::string old = i.models_folder();
    if (files::same_path(old, path)) return {};
    const Places before = i.places;
    const bool own = !i.opt.own.empty() && files::same_path(path, i.opt.own[0]);
    i.places.models = own ? std::string() : path;
    take_out(i.places.folders, path);
    if (!old.empty() && !contains(i.opt.own, old) && !contains(i.places.folders, old)) i.places.folders.insert(i.places.folders.begin(), old);                  // what lies there stays usable
    if (std::string err; !i.save_places(err)) { i.places = before; return {"cannot_save", err}; }
    i.rearranged(lock);
    return {};
}

Refusal Library::remove_folder(const std::string& typed) {
    Impl& i = *p_;
    const std::string path = files::understood(typed);
    std::unique_lock<std::mutex> lock(i.mu);
    if (files::same_path(path, i.models_folder())) return refusal("models_folder");
    if (!contains(i.places.folders, path)) return contains(i.opt.own, path) ? refusal("own_folder") : refusal("not_listed", path);
    const Places before = i.places;
    take_out(i.places.folders, path);
    std::erase_if(i.places.hidden, [&](const std::string& h) { return files::inside(h, path); });
    if (std::string err; !i.save_places(err)) { i.places = before; return {"cannot_save", err}; }
    i.rearranged(lock);
    return {};
}

Refusal Library::set_folders(const std::vector<std::string>& paths) {
    Impl& i = *p_;
    std::unique_lock<std::mutex> lock(i.mu);
    std::vector<std::string> now;
    for (const std::string& typed : paths) {
        const std::string p = files::understood(typed);
        if (p.empty()) return refusal("no_path");
        if (!contains(now, p) && !files::same_path(p, i.models_folder()) && !contains(i.opt.own, p)) now.push_back(p);
    }
    if (now == i.places.folders) return {};
    const Places before = i.places;
    std::erase_if(i.places.hidden, [&](const std::string& h) { return std::any_of(before.folders.begin(), before.folders.end(), [&](const std::string& f) { return !contains(now, f) && files::inside(h, f); }); });
    i.places.folders = std::move(now);
    if (std::string err; !i.save_places(err)) { i.places = before; return {"cannot_save", err}; }
    i.rearranged(lock);
    return {};
}

std::string Library::models_folder() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    return p_->models_folder();
}

std::string Library::folder_for(const std::string& family) const {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    const std::string base = i.models_folder();
    std::map<std::string, uint64_t> bytes;                    // where the most of it lies already
    for (const auto& f : i.folders)
        if (f->shelf.kind == Shelf::Models && f->shelf.seen)
            for (const SeenFile& s : f->shelf.seen->files)
                if (s.head.family == family && !s.behind_link) bytes[files::folder_of(s.path)] += s.bytes;
    const auto best = std::max_element(bytes.begin(), bytes.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    if (best != bytes.end()) return best->first;
    const CatalogFamily* const f = i.catalog->family(family);
    return files::join(base, f && !f->folder.empty() ? f->folder : family);
}

// ---- the engine

EngineFiles Library::engine_files(const std::string& family, const std::string& level) const {
    static constexpr std::pair<const char*, const char*> kOptions[] = {{"model", "--model"}, {"ple", "--ple"}, {"tokenizer", "--tokenizer"}, {"drafter", "--model-draft"}};
    Impl& i = *p_;
    EngineFiles e;
    e.family = family;
    LevelInfo l;
    {
        const std::lock_guard<std::mutex> lock(i.mu);
        const LevelInfo* const x = i.picture->level(family, level);
        if (!x) { e.why = refusal("unknown", level_id(family, level)); return e; }
        l = *x;
    }
    e.level = l.id;
    if (!l.ready()) {
        e.why = {word(l.state), l.title + ": " + (l.text.empty() ? "not on this computer" : l.text) + "."};
        if (e.why.text.size() > 1 && e.why.text.compare(e.why.text.size() - 2, 2, "..") == 0) e.why.text.pop_back();
        return e;
    }
    // whether they are there at this moment
    std::vector<std::string> paths;
    for (const FileInfo& f : l.files)
        if (f.state == FileState::Here) paths.push_back(f.path);
    struct Gone { std::string path; Trouble trouble = Trouble::None; };
    Gone gone;
    const bool came = within<Gone>(i.opt.patience + 5.0, [paths] {                          // a drive that slept needs its time
        for (const std::string& p : paths) {
            files::Reader r;
            if (const Trouble t = r.open(p); t != Trouble::None) return Gone{p, t};
        }
        return Gone{};
    }, gone);
    if (!came) gone = {l.model().path, Trouble::NoAnswer};
    if (gone.trouble != Trouble::None) {
        e.why = refusal(gone.trouble, gone.path);
        const_cast<Library*>(this)->look(gone.path);
        const FileInfo* bad = nullptr;
        for (const FileInfo& f : l.files)
            if (f.path == gone.path) bad = &f;
        if (!bad || bad->needed) return e;
        e.why = {};
    }
    for (const auto& [role, option] : kOptions) {
        const FileInfo* const f = l.file(role);
        if (!f || f->state != FileState::Here || f->path == gone.path) continue;
        e.paths[role] = f->path;
        e.words.push_back(option);
        e.words.push_back(files::for_system(f->path));
    }
    const std::string id = level_id(family, l.id);
    const std::lock_guard<std::mutex> lock(i.mu);
    std::vector<std::string>& handed = i.handed[id];
    handed.clear();
    for (const auto& [role, path] : e.paths) handed.push_back(path);
    if (i.engine == id && i.held) i.in_use = handed;          // it is being started, with these
    return e;
}

std::string typed(const Picture& p, const std::string& title) {
    const auto as_word = [](std::string s) {                  // "Tokenizer" inside of a sentence; "PLE" and "DFlash2" are names
        if (s.size() > 1 && std::islower(static_cast<unsigned char>(s[1]))) s[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[0])));
        return s;
    };
    for (const ModelInfo& m : p.models) {
        if (title == m.title) return m.api;
        for (const LevelInfo& l : m.levels) {
            if (title == l.title) return l.api;
            for (const FileInfo& f : l.files)
                if (f.role != kRoleModel && as_word(title) == as_word(f.title) + " of " + m.title) return "the " + as_word(f.title) + " of " + m.api;
        }
    }
    return {};
}

std::vector<std::string> plain_names(const ModelInfo& m) {
    std::vector<std::string> all;
    const auto add = [&](const std::string& name) {
        const std::string n = names::plain(name);
        if (!n.empty() && std::find(all.begin(), all.end(), n) == all.end()) all.push_back(n);
    };
    for (const std::string& name : {m.api, m.title, m.id, m.folder}) add(name);
    for (const std::string& name : m.names) add(name);
    return all;
}

std::vector<Library::Named> Library::named(const std::string& name) const {
    std::shared_ptr<const Picture> p;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p = p_->picture;
    }
    std::vector<std::pair<const LevelInfo*, Named>> hits;
    std::string want = names::plain(name);
    if (const size_t at = name.rfind(':'); at != std::string::npos && names::plain(name.substr(at)) == "latest") want.resize(want.size() - 6);
    std::string file = want;
    if (const size_t at = file.rfind(".bfuzed"); at != std::string::npos && at + 7 == file.size()) file.resize(at);
    const std::string path = files::understood(name);
    if (want.empty()) return {};
    for (const ModelInfo& m : p->models) {
        const std::vector<std::string> ways = plain_names(m);
        for (const LevelInfo& l : m.levels) {
            const std::string level = names::plain(l.id), number = names::plain(names::number_of(l.id));
            std::string own = names::plain(files::name_of(l.model().path)), listed = names::plain(l.model().name);
            for (std::string* s : {&own, &listed})
                if (const size_t at = s->rfind(".bfuzed"); at != std::string::npos) s->resize(at);
            const bool hit = want == level || want == number || std::any_of(ways.begin(), ways.end(), [&](const std::string& w) { return want == w + level || want == w + number; }) || (!own.empty() && file == own) || (!listed.empty() && file == listed) || (!path.empty() && files::same_path(path, l.model().path)) || (l.lossless && want == "d16");
            if (hit) hits.push_back({&l, {m.id, l.id}});
        }
    }
    std::stable_sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return std::pair(a.first->ready(), a.first->here()) > std::pair(b.first->ready(), b.first->here()); });
    std::vector<Named> r;
    for (const auto& h : hits) r.push_back(h.second);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// A backup of the places
// ---------------------------------------------------------------------------------------------------------------------

namespace {
class PlacesInBackup : public BackupPart {
public:
    using Ask = std::function<Json(const Json* put, Fit* fit, std::string* err)>;
    explicit PlacesInBackup(Ask ask) : ask_(std::move(ask)) {}
    std::string key() const override { return "places"; }
    std::string title() const override { return "Folders and files"; }
    int version() const override { return 1; }
    Json give() const override { return ask_(nullptr, nullptr, nullptr); }
    Fit fit(const Json& data, int) const override {
        Fit f;
        ask_(&data, &f, nullptr);
        return f;
    }
    bool take(const Json& data, int, std::string& err) override {
        ask_(&data, nullptr, &err);
        return err.empty();
    }

private:
    const Ask ask_;
};

}  // namespace

BackupPart& Library::backup() {
    Impl& i = *p_;
    const std::lock_guard<std::mutex> lock(i.mu);
    if (!i.backup) {
        i.backup = std::make_unique<PlacesInBackup>([self = p_.get()](const Json* data, BackupPart::Fit* fit, std::string* err) {
            Impl& i = *self;
            std::unique_lock<std::mutex> lock(i.mu);
            const auto read = [&](const Json& j) {            // the form of places.json
                Places p;
                p.models = text_of(&j, "models_folder").empty() ? std::string() : restored(i.opt, text_of(&j, "models_folder"));
                for (const Json& x : list_of(&j, "folders"))
                    if (const std::string f = x.is_str() ? restored(i.opt, x.s) : std::string(); !f.empty() && !contains(p.folders, f)) p.folders.push_back(f);
                for (const Json& x : list_of(&j, "hidden"))
                    if (const std::string f = x.is_str() ? restored(i.opt, x.s) : std::string(); !f.empty()) p.hidden.push_back(f);
                for (const Json& x : list_of(&j, "chosen")) {
                    Choice c{text_of(&x, "model"), text_of(&x, "role"), static_cast<uint32_t>(number_of(&x, "level")), restored(i.opt, text_of(&x, "path")), number_of(&x, "bytes"), false};
                    if (!c.family.empty() && !c.role.empty() && !c.path.empty()) p.chosen.push_back(std::move(c));
                }
                return p;
            };
            if (!data) {
                Json j = object();
                const Places& p = i.places;
                if (p.models.empty() && p.folders.empty() && p.chosen.empty() && p.hidden.empty()) return Json{};
                Json folders = array(), chosen = array(), hidden = array();
                for (const std::string& f : p.folders) folders.a.push_back(text(saved(i.opt, f)));
                for (const std::string& f : p.hidden) hidden.a.push_back(text(saved(i.opt, f)));
                for (const Choice& c : p.chosen) {
                    Json x = object();
                    put(x, "model", text(c.family));
                    put(x, "role", text(c.role));
                    if (c.level) put(x, "level", number(c.level));
                    put(x, "path", text(saved(i.opt, c.path)));
                    put(x, "bytes", number(c.bytes));
                    chosen.a.push_back(std::move(x));
                }
                put(j, "models_folder", p.models.empty() ? Json{} : text(saved(i.opt, p.models)));
                put(j, "folders", std::move(folders));
                put(j, "chosen", std::move(chosen));
                put(j, "hidden", std::move(hidden));
                return j;
            }
            if (data->type != Json::Obj && data->type != Json::Null) {
                if (fit) fit->err = "This is not a list of folders and files.";
                if (err) *err = "This is not a list of folders and files.";
                return Json{};
            }
            const Places now = i.places, then = read(*data);
            if (fit) {
                const std::string own = i.opt.own.empty() ? std::string() : i.opt.own[0];
                const auto name = [&](const Places& p) { return p.models.empty() ? own : p.models; };
                if (!files::same_path(name(now), name(then))) fit->changes.push_back({"Models folder", name(now), name(then)});
                for (const std::string& f : then.folders)
                    if (!contains(now.folders, f)) fit->changes.push_back({"Folder", "", f});
                for (const std::string& f : now.folders)
                    if (!contains(then.folders, f)) fit->changes.push_back({"Folder", f, ""});
                const auto same = [](const Choice& a, const Choice& b) { return a.family == b.family && a.role == b.role && a.level == b.level; };
                for (const Choice& c : then.chosen) {
                    const auto it = std::find_if(now.chosen.begin(), now.chosen.end(), [&](const Choice& x) { return same(x, c); });
                    if (it == now.chosen.end() || !files::same_path(it->path, c.path)) fit->changes.push_back({title_of(*i.catalog, c.family, c.role, c.level), it == now.chosen.end() ? "" : it->path, c.path});
                }
                for (const Choice& c : now.chosen)
                    if (std::none_of(then.chosen.begin(), then.chosen.end(), [&](const Choice& x) { return same(x, c); })) fit->changes.push_back({title_of(*i.catalog, c.family, c.role, c.level), c.path, ""});
                std::vector<BackupPart::Path> paths;
                if (!then.models.empty()) paths.push_back({"Models folder", then.models});
                for (const std::string& f : then.folders) paths.push_back({"Folder", f});
                for (const Choice& c : then.chosen) paths.push_back({title_of(*i.catalog, c.family, c.role, c.level), c.path});
                const double patience = i.opt.patience;
                lock.unlock();
                std::vector<char> there;
                std::vector<std::string> ask;
                for (const auto& x : paths) ask.push_back(x.path);
                const bool came = within<std::vector<char>>(patience, [ask] {
                    std::vector<char> r;
                    files::Facts f;
                    for (const std::string& p : ask) r.push_back(files::facts(p, f) == Trouble::None);
                    return r;
                }, there);
                for (size_t k = 0; k < paths.size(); ++k)
                    if (!came || !there[k]) fit->missing.push_back(paths[k]);
                return Json{};
            }
            i.places = then;
            std::string why;
            if (!i.save_places(why)) {
                i.places = now;
                *err = why;
                return Json{};
            }
            i.arrange();
            i.silent = true;
            i.wake();
            return Json{};
        });
    }
    return *i.backup;
}

}  // namespace bfuzed
