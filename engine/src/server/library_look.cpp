// Looks through one folder: every file that belongs to a model, and what is wrong with those that do not.
#include "server/library_parts.hpp"

#include <algorithm>
#include <cctype>

namespace bfuzed::shelf {
namespace {
constexpr size_t kMostOthers = 200;                           // files of other formats that are named; somebody's whole collection helps nobody
constexpr double kStillWarm = 15.0;                           // seconds since the last write in which a short file counts as "on its way" where the system cannot say whether somebody writes

struct Place {
    std::string path;
    bool behind_link = false;
};

bool no_place_for_models(const std::string& name) {           // of the system, or of programs that keep thousands of small files
    static constexpr const char* kNames[] = {"$RECYCLE.BIN", "System Volume Information", "$WinREAgent", "$Windows.~WS", "$WINDOWS.~BT", "Config.Msi", "node_modules", ".git", "__pycache__", "lost+found"};
    return std::any_of(std::begin(kNames), std::end(kNames), [&](const char* n) { return files::same_path(name, n); }) || name.compare(0, 6, ".Trash") == 0;
}
bool of_the_system(const std::string& path) {
#ifdef _WIN32
    return path.size() > 3 && files::same_path(path.substr(1), ":\\Windows");
#else
    static constexpr const char* kPaths[] = {"/proc", "/sys", "/dev", "/run", "/boot", "/snap"};
    return std::any_of(std::begin(kPaths), std::end(kPaths), [&](const char* p) { return path == p; });
#endif
}

bool has(std::string text, const char* part) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text.find(part) != std::string::npos;
}

class Looker {
public:
    Looker(const Look& look, const std::atomic<bool>& stop) : look_(look), stop_(stop) {}

    Looked run() {
        const auto began = Clock::now();
        const auto spent = [&] { return std::chrono::duration<double>(Clock::now() - began).count(); };
        std::vector<files::Entry> all;
        if (files::drive(look_.folder, r_.drive) != Trouble::None) r_.drive = {};
        r_.trouble = files::list(look_.folder, all);
        const bool another = is_away(look_.mark, r_.drive);
        if (another && r_.trouble == Trouble::NotThere) away();
        if (r_.trouble != Trouble::None) {
            r_.words = files::last_words();
            find_elsewhere();
            return std::move(r_);
        }
        // Folders in which models were found last time come first, so that a limit in time never takes away what is known; hidden ones last.
        for (const auto& [path, x] : *look_.memory)
            if ((x.head.kind == FileHead::Model || x.head.kind == FileHead::Part) && files::inside(path, look_.folder)) known_.insert(files::folder_of(path));
        folder({look_.folder, false}, all);
        const double waited = spent();                        // for the first answer of a drive that slept
        while (!first_.empty() || !later_.empty() || !last_.empty()) {
            if (stop_) return std::move(r_);
            if (spent() - waited > look_.patience) { r_.stopped = true; break; }
            std::deque<Place>& from = !first_.empty() ? first_ : !later_.empty() ? later_ : last_;
            const Place p = std::move(from.front());
            from.pop_front();
            if (files::list(p.path, all) == Trouble::None) folder(p, all);                  // one that may not be read does not hide the others
        }
        if (another && (look_.wanted.empty() ? r_.files.empty() : std::none_of(look_.wanted.begin(), look_.wanted.end(), [&](const std::string& w) { return is_seen(w); }))) away();
        find_elsewhere();
        r_.seconds = spent();
        return std::move(r_);
    }

private:
    bool is_seen(const std::string& path) const { return std::any_of(r_.files.begin(), r_.files.end(), [&](const SeenFile& s) { return files::same_path(s.path, path); }); }

    void away() {
        r_.trouble = Trouble::Away;
        r_.files.clear(), r_.others.clear(), r_.learned.clear(), r_.open.clear();
        r_.at = missing_name(look_.mark, look_.folder);
#ifdef _WIN32
        r_.instead = r_.at + " is another drive now.";
#else
        r_.instead = r_.at + " is not mounted.";
#endif
    }

    void folder(const Place& at, const std::vector<files::Entry>& all) {
        for (const files::Entry& e : all) {
            if (stop_) return;
            const std::string path = files::join(at.path, e.name);
            if (e.link) {
                follow(path, e);
            } else if (e.folder) {
                if (look_.deep && !no_place_for_models(e.name) && !of_the_system(path)) (known_.count(path) ? first_ : e.hidden ? last_ : later_).push_back({path, at.behind_link});
            } else {
                file(path, e, at.behind_link, all);
            }
        }
    }

    // A link leads to a file, or to a folder: one that lies in this folder is looked through anyway, one that was followed already is not followed again. So there is no way in a circle.
    void follow(const std::string& path, const files::Entry& e) {
        files::Facts f;
        if (files::facts(path, f) != Trouble::None) return;
        if (f.file) {
            files::Entry target = e;
            target.bytes = f.bytes;
            return file(path, target, true, {});
        }
        if (!look_.deep || !f.folder) return;
        const std::string real = files::real_path(path);
        if (real.empty() || files::inside(real, look_.folder) || files::inside(look_.folder, real)) return;
        if (std::any_of(followed_.begin(), followed_.end(), [&](const std::string& x) { return files::inside(real, x) || files::inside(x, real); })) return;
        followed_.push_back(real);
        r_.links.push_back(path);
        later_.push_back({path, true});
    }

    void other(const std::string& path, const std::string& name, uint64_t bytes, const char* reason, const std::string& format = {}) {
        if (r_.others.size() >= kMostOthers) return;
        r_.others.push_back({path, name, look_.folder, bytes, reason, other_text(reason, format, {})});
    }

    void file(const std::string& path, const files::Entry& entry, bool behind_link, const std::vector<files::Entry>& beside) {
        const std::string& name = entry.name;
        const auto is_beside = [&](const char* ending) { return std::any_of(beside.begin(), beside.end(), [&](const files::Entry& e) { return e.name == name + ending; }); };
        const auto was = look_.memory->find(path);
        const bool ours = (was != look_.memory->end() && (was->second.head.kind == FileHead::Model || was->second.head.kind == FileHead::Part)) ||
                          std::any_of(look_.wanted.begin(), look_.wanted.end(), [&](const std::string& w) { return files::same_path(w, path); });          // whatever it is called, however small it is
        if (unfinished_name(name)) {                          // our own half files belong to the downloads
            if (has(name, ".bfuzed.") && !has(name, ".aria2") && !is_beside(".record")) other(path, name, entry.bytes, "unfinished");
            return;
        }
        if (!ours && !worth_a_look(name, entry.bytes)) return;                              // (the size in the folder may be an old one: it only decides whether to look closer)
        files::Facts f;
        const Trouble t = files::facts(path, f);
        if (t == Trouble::NotThere || (t == Trouble::None && !f.file)) return;
        if (t == Trouble::None && !ours && !worth_a_look(name, f.bytes)) return;
        const Catalog& catalog = *look_.catalog;
        if (f.cloud) {
            if (guess(f.bytes, name, catalog).kind != FileHead::Nothing) other(path, name, f.bytes, "cloud");
            return;
        }

        SeenFile s;
        s.path = path;
        s.bytes = f.bytes;
        s.data = f.data;
        s.names = f.names;
        s.read_only = f.read_only;
        s.behind_link = behind_link;
        if (was != look_.memory->end() && was->second.bytes == f.bytes && was->second.time == f.time) {
            r_.learned.emplace(path, was->second);
            s.head = was->second.head;
            s.damaged = was->second.damaged;
            s.weights = was->second.weights;
            return take(s, name, f, true);
        }
        files::Reader reader;
        const Trouble opened = t == Trouble::None ? reader.open(path) : t;
        const ReadAt read = [&](uint64_t at, void* to, size_t n) { return reader.read(at, to, n); };
        if (opened == Trouble::None) {
            s.head = recognise(read, f.bytes, name, catalog);
        } else if (opened == Trouble::Held || opened == Trouble::NoRight) {
            s.head = guess(f.bytes, name, catalog);
            s.state = opened == Trouble::Held ? FileState::Copying : FileState::NoRight;
        } else {
            return;
        }
        if (s.head.kind == FileHead::Model && s.head.ended) {
            const CatalogFamily* const family = catalog.family(s.head.family);
            if (!family || std::none_of(family->levels.begin(), family->levels.end(), [&](const CatalogLevel& l) { return level_number(l) == s.head.level; })) s.weights = weights_of(read, f.bytes);
        }
        reader.close();
        take(s, name, f, false, is_beside(".aria2"));
    }

    // `sure`: remembered as whole. `control`: a downloader has its notes beside it, so it is not done with it.
    void take(SeenFile& s, const std::string& name, const files::Facts& f, bool sure, bool control = false) {
        const bool held = s.state != FileState::Here;         // nobody could read it
        const auto remember = [&] { if (!sure) r_.learned[s.path] = {f.bytes, f.time, s.head, s.damaged, {}, s.weights}; };
        switch (s.head.kind) {
            case FileHead::Nothing:
                // one that is still too short to tell, or that somebody holds, is looked at again when it changes
                if (held || f.bytes < 4096 || (has(name, ".bfuzed") && !sure)) r_.open.insert(s.path);
                else remember();
                if (has(name, ".bfuzed")) other(s.path, name, f.bytes, held || (!sure && files::writer(s.path) == files::Writer::Somebody) ? "unfinished" : "damaged");
                return;
            case FileHead::Format: remember(); return other(s.path, name, f.bytes, "format", s.head.format);
            case FileHead::Newer: remember(); return other(s.path, name, f.bytes, "needs_update");
            case FileHead::Unknown: remember(); return other(s.path, name, f.bytes, "unknown_model");
            case FileHead::Damaged: r_.open.insert(s.path); return other(s.path, name, f.bytes, "damaged");
            case FileHead::Model: case FileHead::Part: break;
        }
        if (s.state == FileState::NoRight) return r_.files.push_back(std::move(s));
        if (sure) {
            s.have = f.bytes;
            if (s.damaged) s.state = FileState::Damaged;
            return r_.files.push_back(std::move(s));
        }
        const uint64_t whole = s.whole();
        s.have = std::min(held || s.bytes >= whole ? files::written(s.path, f.bytes) : f.bytes, whole);
        const files::Writer w = held ? files::Writer::Somebody : files::writer(s.path);
        const bool on_its_way = w == files::Writer::Somebody || control || (w == files::Writer::Unknown && files::seconds_since(f.time) < kStillWarm);
        if (!held && !control && s.head.ended && s.bytes == whole && s.have == whole && w != files::Writer::Somebody) {
            s.state = FileState::Here;
            remember();
        } else if (s.bytes > whole && !on_its_way) {
            s.state = FileState::Damaged;                     // longer than its head says: two files in one
            s.damaged = whole;
            r_.open.insert(s.path);
        } else {
            s.state = on_its_way ? FileState::Copying : FileState::Incomplete;
            r_.open.insert(s.path);
        }
        r_.files.push_back(std::move(s));
    }

    // A drive that has another letter today, a folder that was moved to another drive.
    void find_elsewhere() {
        if (r_.trouble != Trouble::None && r_.trouble != Trouble::Away && r_.trouble != Trouble::NotThere) return;
#ifdef _WIN32
        for (const std::string& path : look_.wanted) {
            files::Facts f;
            if (path.size() < 4 || path[1] != ':' || stop_ || is_seen(path)) continue;
            for (const std::string& root : files::drive_roots(true)) {
                if (root[0] == path[0]) continue;
                const std::string there = root + path.substr(3);
                if (files::facts(there, f) == Trouble::None && f.file) { r_.elsewhere[path] = there; break; }
            }
        }
#endif
    }

    const Look& look_;
    const std::atomic<bool>& stop_;
    Looked r_;
    std::set<std::string> known_;
    std::deque<Place> first_, later_, last_;
    std::vector<std::string> followed_;
};

}  // namespace

std::string mark_of(const files::Drive& d) {
#ifdef _WIN32
    return d.id;
#else
    return d.root;
#endif
}

bool is_away(const std::string& mark, const files::Drive& drive) {
    const std::string now = mark_of(drive);
    if (mark.empty() || now.empty() || now == mark) return false;
#ifdef _WIN32
    return true;
#else
    return files::inside(mark, now);                          // nothing is mounted there; else something was mounted over it
#endif
}

bool is_away(const std::string& mark, const std::string& path) {
    files::Drive d;
    const Trouble t = files::drive(path, d);
    return t == Trouble::Away || t == Trouble::NoAnswer || (t == Trouble::None && is_away(mark, d));
}

std::string missing_name([[maybe_unused]] const std::string& mark, const std::string& path) {
#ifndef _WIN32
    if (!mark.empty()) return mark;
#endif
    return drive_name(path);
}

bool Looked::copying() const {
    return std::any_of(files.begin(), files.end(), [](const SeenFile& s) { return s.state == FileState::Copying; });
}

Looked look_through(const Look& look, const std::atomic<bool>& stop) { return Looker(look, stop).run(); }

Refusal look_at(const std::string& path, Look look, std::shared_ptr<const std::atomic<bool>> stop, SeenFile& out) {
    if (!stop) stop = std::make_shared<const std::atomic<bool>>(false);
    const std::string folder = files::folder_of(path);
    look.deep = false;
    look.folder = folder;
    look.wanted = {path};
    struct Seen { Trouble trouble = Trouble::NoAnswer; files::Facts facts; std::string words; Looked look; };
    Seen s;
    const std::shared_ptr<const Catalog> catalog = look.catalog;
    const double patience = look.patience + 2.0;
    const bool came = within<Seen>(patience, [look = std::move(look), stop = std::move(stop), path] {
        Seen r;
        r.trouble = files::facts(path, r.facts);
        r.words = files::last_words();
        if (r.trouble == Trouble::None && r.facts.file) r.look = look_through(look, *stop);
        return r;
    }, s);
    if (!came || s.trouble != Trouble::None) return refusal(s.trouble, path, s.words);
    if (!s.facts.file) return refusal("not_file", path);
    if (s.look.trouble != Trouble::None) return refusal(s.look.trouble, folder, s.look.words);
    const auto same = [&](const auto& x) { return files::same_path(x.path, path); };
    const auto f = std::find_if(s.look.files.begin(), s.look.files.end(), same);
    if (f == s.look.files.end()) {
        const auto o = std::find_if(s.look.others.begin(), s.look.others.end(), same);
        return o != s.look.others.end() ? Refusal{o->reason, files::name_of(path) + ": " + o->text} : refusal("not_model", files::name_of(path));
    }
    out = *f;
    if (f->state == FileState::Incomplete) return refusal("incomplete", title_of(*catalog, f->head), part_words(f->have, f->whole()));
    if (f->state == FileState::Damaged) return refusal("damaged", files::name_of(path));
    if (f->state == FileState::NoRight) return refusal(Trouble::NoRight, path);
    return {};
}

}  // namespace bfuzed::shelf
