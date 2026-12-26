// Makes the picture of all models out of what was seen in the folders and what the user chose. Touches no drive: the same scene always gives the same picture.
#include "server/library_parts.hpp"
#include "server/model_names.hpp"

#include <algorithm>
#include <cctype>

#include "bfuzed_format.hpp"
#include "product.hpp"

namespace bfuzed::shelf {
namespace {
constexpr uint64_t kWorthRoom = 64u << 20;                    // a second copy of a smaller file is not worth a word

struct Found {                                                // a file, and the folder of the list it lies in
    const SeenFile* file;
    const Shelf* shelf;
};

FileState reach(const Shelf& s) {                             // of the folder: Here when its files can be used
    switch (s.state) {
        case FolderState::Away: return FileState::Away;
        case FolderState::NoAnswer: return FileState::NoAnswer;
        case FolderState::NoRight: return FileState::NoRight;
        case FolderState::Gone: return FileState::Gone;
        default: return FileState::Here;
    }
}
FileState state_of(const Found& f) { const FileState r = reach(*f.shelf); return r == FileState::Here ? f.file->state : r; }

int rank(FileState s) {                                       // of those that cannot be used: which one is told of
    static constexpr FileState kOrder[] = {FileState::Copying, FileState::Incomplete, FileState::Damaged, FileState::NoRight, FileState::NoAnswer, FileState::Away};
    return static_cast<int>(std::find(std::begin(kOrder), std::end(kOrder), s) - std::begin(kOrder));
}

FoundBy found_by(const Shelf& s) {
    return s.kind == Shelf::Models ? FoundBy::ModelsFolder : s.kind == Shelf::Other ? FoundBy::Folder : s.kind == Shelf::Program ? FoundBy::Program : FoundBy::Beside;
}

class Painter {
public:
    explicit Painter(const Scene& scene) : scene_(scene), catalog_(*scene.catalog) {
        for (const Choice& c : scene.given) choices_.push_back(&c);
        for (const Choice& c : scene.places->chosen) choices_.push_back(&c);
        // the folders of the list first: a file that lies in one of them is not told as "beside another one"
        for (const bool beside : {false, true})
            for (const Shelf* s : scene.shelves) {
                if ((s->kind == Shelf::Beside) != beside || !s->seen || s->state == FolderState::Gone) continue;
                for (const SeenFile& f : s->seen->files) {
                    if (beside && std::none_of(choices_.begin(), choices_.end(), [&](const Choice* c) { return c->family == f.head.family && files::same_path(files::folder_of(c->path), s->path); })) continue;
                    if (hidden(f.path) || std::any_of(all_.begin(), all_.end(), [&](const Found& x) { return files::same_path(x.file->path, f.path); })) continue;
                    all_.push_back({&f, s});
                }
            }
    }

    std::shared_ptr<Picture> run() {
        auto p = std::make_shared<Picture>();
        for (const CatalogFamily& f : catalog_.families) p->models.push_back(model(f));
        std::vector<const SeenFile*> counted;
        for (ModelInfo& m : p->models) {
            for (const Found& f : all_)
                if (f.file->head.family == m.id && f.shelf->kind != Shelf::Program && reach(*f.shelf) == FileState::Here && once(counted, *f.file)) m.bytes += f.file->state == FileState::Copying ? f.file->have : f.file->bytes;
            p->bytes += m.bytes;
            for (const LevelInfo& l : m.levels) p->levels += l.model().state == FileState::Here;
        }
        for (const Shelf* s : scene_.shelves) {
            if (s->kind == Shelf::Program || s->kind == Shelf::Beside) continue;
            p->folders.push_back(folder(*s));
            if (!s->seen || reach(*s) != FileState::Here) continue;
            for (const OtherFile& o : s->seen->others)
                if (!hidden(o.path) && std::none_of(p->others.begin(), p->others.end(), [&](const OtherFile& x) { return files::same_path(x.path, o.path); })) p->others.push_back(o);
        }
        for (const Choice* c : choices_) p->chosen.push_back(chosen(*c));
        p->looked = scene_.looked;
        return p;
    }

private:
    static bool once(std::vector<const SeenFile*>& counted, const SeenFile& f) {            // the same data under two names is one file
        if (f.data && std::any_of(counted.begin(), counted.end(), [&](const SeenFile* x) { return x->data == f.data; })) return false;
        counted.push_back(&f);
        return true;
    }
    bool hidden(const std::string& path) const {
        const auto& h = scene_.places->hidden;
        return std::any_of(h.begin(), h.end(), [&](const std::string& x) { return files::same_path(x, path); }) && std::none_of(choices_.begin(), choices_.end(), [&](const Choice* c) { return files::same_path(c->path, path); });
    }

    struct Judged {                                           // a choice, as it is now
        FileState state = FileState::Gone;
        const SeenFile* file = nullptr;                       // when it is the file that was meant
        const Shelf* shelf = nullptr;
        std::string found, other, instead;
        bool known = true;                                    // false: nobody has looked yet
    };
    Judged judge(const Choice& c) const {
        Judged j;
        const std::string folder = files::folder_of(c.path);
        for (const Shelf* s : scene_.shelves)
            if (s->kind == Shelf::Beside && files::same_path(s->path, folder)) j.shelf = s;
        if (!j.shelf || !j.shelf->seen) {
            j.known = j.shelf && j.shelf->state != FolderState::Looking;
            j.state = j.shelf ? reach(*j.shelf) : FileState::Gone;
            if (j.state == FileState::Here) j.known = false;
            return j;
        }
        if (const auto it = j.shelf->seen->elsewhere.find(c.path); it != j.shelf->seen->elsewhere.end()) j.found = it->second;
        j.instead = j.shelf->seen->instead;
        for (const SeenFile& f : j.shelf->seen->files)
            if (files::same_path(f.path, c.path)) {
                if (f.head.family == c.family && f.head.role == c.role && (c.role != kRoleModel || f.head.level == c.level)) j.file = &f;
                else j.other = title_of(catalog_, f.head);
                j.state = j.file ? f.state : FileState::Other;
            }
        for (const OtherFile& o : j.shelf->seen->others)
            if (files::same_path(o.path, c.path)) j.state = FileState::Other;
        if (const FileState r = reach(*j.shelf); r != FileState::Here) j.state = r;
        return j;
    }

    // Which file is taken for this part of a model, and what is told of it. `model_file`: of the level it is for.
    FileInfo pick(const CatalogFamily& family, const std::string& role, uint32_t level, const std::string& model_file) const {
        struct Candidate { Found f; FoundBy by; };
        std::vector<Candidate> line;                          // in the order of the search
        const auto fits = [&](const SeenFile& f) { return f.head.family == family.id && f.head.role == role && (role != kRoleModel || f.head.level == level); };
        const auto put = [&](const Found& f, FoundBy by) {
            if (fits(*f.file) && std::none_of(line.begin(), line.end(), [&](const Candidate& c) { return files::same_path(c.f.file->path, f.file->path); })) line.push_back({f, by});
        };
        const Choice* choice = nullptr;
        Judged judged;
        for (const Choice* c : choices_) {
            if (c->family != family.id || c->role != role || (role == kRoleModel && c->level != level)) continue;
            if (!choice) choice = c, judged = judge(*c);
            if (c == choice && judged.file) put({judged.file, judged.shelf}, c->given ? FoundBy::CommandLine : FoundBy::Chosen);
        }
        const auto folder_of = [&](const std::string& path) {
            for (const Found& f : all_)
                if (files::same_path(files::folder_of(f.file->path), path)) put(f, found_by(*f.shelf));
        };
        if (role != kRoleModel && !model_file.empty()) folder_of(files::folder_of(model_file));
        for (const Choice* c : choices_)
            if (c->family == family.id) folder_of(files::folder_of(c->path));
        for (const Shelf* s : scene_.shelves)
            for (const Found& f : all_)
                if (f.shelf == s) put(f, found_by(*s));

        const Candidate* used = nullptr;
        for (const Candidate& c : line)
            if (state_of(c.f) == FileState::Here) { used = &c; break; }
        if (!used)
            for (const Candidate& c : line)
                if (!used || rank(state_of(c.f)) < rank(state_of(used->f))) used = &c;

        FileInfo i;
        i.role = role;
        // what the catalogue has for it: several files may fill the same part of a model
        struct Entry { const std::string *name, *mark, *sha; uint64_t bytes; };
        std::vector<Entry> listed;
        if (role == kRoleModel) {
            i.title = level_name(level);
            i.about = "This level";
            for (const CatalogLevel& l : family.levels)
                if (level_number(l) == level) listed.push_back({&l.file, &l.mark, &l.sha256, l.bytes});
        } else {
            i.title = role_title(&family, role);
            i.needed = false;
            for (const CatalogFile& f : family.files) {
                if (f.role != role) continue;
                if (listed.empty()) i.about = f.about, i.help = f.help;
                i.needed = i.needed || f.need == CatalogFile::Need::Always;
                listed.push_back({&f.name, &f.mark, &f.sha256, f.bytes});
            }
        }
        if (!listed.empty()) i.name = *listed[0].name, i.bytes = listed[0].bytes;
        if (used) {
            const SeenFile& f = *used->f.file;
            i.state = state_of(used->f);
            i.by = used->by;
            i.path = f.path;
            if (used->f.shelf->kind != Shelf::Beside) i.folder = used->f.shelf->path;
            i.bytes = f.whole();
            if (i.state == FileState::Copying || i.state == FileState::Incomplete) i.have = f.have;
            if (i.state == FileState::Damaged) i.damaged = f.damaged;
            const auto same = [&](const Entry& e) {           // by the mark; a file without one by its length
                const std::string& mark = e.mark->empty() ? *e.sha : *e.mark;
                return f.head.mark.empty() || mark.empty() || (e.mark->empty() && f.bytes > kWorthRoom) ? e.bytes == i.bytes : mark == f.head.mark;
            };
            const auto entry = std::find_if(listed.begin(), listed.end(), same);
            if (entry != listed.end()) i.name = *entry->name;
            i.newer = !listed.empty() && entry == listed.end() && i.state == FileState::Here && f.bytes > kWorthRoom;
            for (const Candidate& c : line) {
                const SeenFile& x = *c.f.file;
                if (&c == used || state_of(c.f) != FileState::Here || x.bytes < kWorthRoom || c.f.shelf->kind == Shelf::Program || (x.data && x.data == f.data)) continue;
                if (x.data && std::any_of(i.copies.begin(), i.copies.end(), [&](const OtherCopy& o) { return same_data(o.path, x); })) continue;
                i.copies.push_back({x.path, c.f.shelf->kind == Shelf::Beside ? files::folder_of(x.path) : c.f.shelf->path, x.bytes});
            }
        }
        if (choice && judged.known && (!used || used->f.file != judged.file || i.state != FileState::Here)) {
            i.chosen = ChosenPath{choice->path, judged.state, chosen_text(judged.state, choice->path, judged.other, judged.instead), judged.found};
            if (!used) i.state = judged.state, i.path = choice->path, i.by = choice->given ? FoundBy::CommandLine : FoundBy::Chosen, i.bytes = i.bytes ? i.bytes : choice->bytes;
        }
        if (role == "ple" && i.state == FileState::Here)      // the only one that is read all the time
            if (const auto it = scene_.speeds.find(files::drive_root(i.path)); it != scene_.speeds.end()) i.slow = slow_text(i.path, it->second);
        i.text = file_text(i, used ? used->f.shelf->seen->instead : judged.instead);
        return i;
    }
    bool same_data(const std::string& path, const SeenFile& x) const {
        return std::any_of(all_.begin(), all_.end(), [&](const Found& f) { return f.file->path == path && f.file->data == x.data; });
    }

    ModelInfo model(const CatalogFamily& family) const {
        ModelInfo m;
        m.id = family.id;
        m.title = family.title;
        m.api = names::of_model(family.id, family.api);
        m.names = {family.name, family.maker + "/" + family.name, family.repository};
        m.folder = family.folder;
        m.runs = family.runs;
        if (!family.runs) m.needs = family.needs;
        std::set<uint32_t, std::greater<>> numbers;           // the closest to the original first
        for (const CatalogLevel& l : family.levels) numbers.insert(level_number(l));
        for (const Found& f : all_)
            if (f.file->head.family == family.id && f.file->head.role == kRoleModel) numbers.insert(f.file->head.level);
        for (const Choice* c : choices_)
            if (c->family == family.id && c->role == kRoleModel) numbers.insert(c->level);
        std::vector<std::string> roles;
        for (const CatalogFile& f : family.files)
            if (f.need != CatalogFile::Need::WithFirst && std::find(roles.begin(), roles.end(), f.role) == roles.end()) roles.push_back(f.role);

        static const bool any_version = !std::isdigit(static_cast<unsigned char>(kProductVersion[0]));
        for (const uint32_t n : numbers) {
            LevelInfo l;
            l.number = n;
            l.id = level_name(n);
            l.title = family.title + " " + l.id;
            l.api = names::of_level(m.api, l.id);
            l.lossless = n == kLevelLossless;
            l.files.push_back(pick(family, kRoleModel, n, {}));
            const FileInfo file = l.files[0];
            bool runs = family.runs;
            for (const CatalogLevel& c : family.levels)
                if (level_number(c) == n) {
                    l.listed = true;
                    l.weights = {c.weights.dense, c.weights.experts, c.weights.ram};
                    runs = runs && (any_version || c.needs.empty() || compare_versions(kProductVersion, c.needs) >= 0);
                }
            if (!l.weights.dense && !l.weights.experts)
                for (const Found& f : all_)
                    if (f.file->path == file.path) l.weights = f.file->weights;
            for (const std::string& role : roles) l.files.push_back(pick(family, role, 0, file.path));
            for (const FileInfo& f : l.files)
                if (f.role != kRoleModel && f.needed && f.state != FileState::Here) l.missing.push_back(f.role), l.missing_bytes += f.bytes - std::min(f.bytes, f.have);
            switch (file.state) {
                case FileState::Here: l.state = l.missing.empty() ? LevelState::Ready : LevelState::PartMissing; break;
                case FileState::Copying: l.state = LevelState::Copying; break;
                case FileState::Incomplete: l.state = LevelState::Incomplete; break;
                case FileState::Damaged: l.state = LevelState::Damaged; break;
                case FileState::Away: l.state = LevelState::Away; break;
                case FileState::NoAnswer: l.state = LevelState::NoAnswer; break;
                case FileState::NoRight: l.state = LevelState::NoRight; break;
                case FileState::Gone: case FileState::Other: l.state = LevelState::Gone; break;
                case FileState::Missing: l.state = LevelState::Available; break;
            }
            if (!runs) l.state = LevelState::NeedsUpdate;
            l.text = level_text(l);
            m.levels.push_back(std::move(l));
        }
        return m;
    }

    FolderInfo folder(const Shelf& s) const {
        FolderInfo i;
        i.path = s.path;
        i.models = s.kind == Shelf::Models;
        i.fixed = s.fixed;
        i.state = s.state;
        i.watched = s.watched;
        i.drive = s.seen && !s.seen->at.empty() ? s.seen->at : drive_name(s.path);
        if (s.seen) i.instead = s.seen->instead;
        std::vector<std::string> parts;
        int off = 0;
        if (s.seen) {
            if (reach(s) == FileState::Here) i.free = s.seen->drive.free;
            std::set<std::string> levels;
            std::vector<const SeenFile*> counted;
            for (const SeenFile& f : s.seen->files) {
                if (hidden(f.path)) { ++off; continue; }
                if (!once(counted, f)) continue;
                i.bytes += f.bytes;
                if (f.state != FileState::Here) continue;
                if (f.head.role == kRoleModel) levels.insert(f.head.family + "/" + std::to_string(f.head.level));
                else if (f.head.role != "tokenizer") {
                    ++i.parts;
                    const std::string title = role_title(catalog_.family(f.head.family), f.head.role);
                    if (std::find(parts.begin(), parts.end(), title) == parts.end()) parts.push_back(title);
                }
            }
            i.levels = static_cast<int>(levels.size());
        }
        i.text = folder_text(i, parts, off);
        return i;
    }

    ChosenFile chosen(const Choice& c) const {
        const Judged j = judge(c);
        ChosenFile f;
        f.path = c.path;
        f.family = c.family;
        f.role = c.role;
        if (c.role == kRoleModel) f.level = level_name(c.level);
        f.title = title_of(catalog_, c.family, c.role, c.level);
        f.fixed = c.given;
        f.state = j.known ? j.state : FileState::Here;
        if (f.state != FileState::Here) f.text = chosen_text(f.state, c.path, j.other, j.instead);
        return f;
    }

    const Scene& scene_;
    const Catalog& catalog_;
    std::vector<const Choice*> choices_;                      // those of the command line first
    std::vector<Found> all_;                                  // every file once
};

}  // namespace

uint32_t level_number(const CatalogLevel& l) { return l.lossless ? kLevelLossless : static_cast<uint32_t>(l.bits * 100.0 + 0.5); }

std::string level_id(const std::string& family, const std::string& level) { return family + "/" + level; }

bool split_id(const std::string& id, std::string& family, std::string& level) {
    const size_t at = id.find('/');
    if (at == std::string::npos || !at || at + 1 == id.size()) return false;
    family = id.substr(0, at);
    level = id.substr(at + 1);
    return true;
}

std::shared_ptr<const Catalog> complete(std::shared_ptr<const Catalog> catalog) {
    auto c = std::make_shared<Catalog>(catalog ? *catalog : Catalog{});
    const auto add = [&](uint32_t arch, const char* id, const char* name, std::vector<CatalogFile> files) {
        if (std::any_of(c->families.begin(), c->families.end(), [&](const CatalogFamily& f) { return f.arch == arch; })) return;
        CatalogFamily f;
        f.id = id;
        f.title = api_model_id(arch);
        f.name = name;
        f.folder = f.name + "-" + kProductName;
        f.arch = arch;
        f.runs = true;
        f.files = std::move(files);
        c->families.push_back(std::move(f));
    };
    const auto file = [](const char* role, const char* title, CatalogFile::Need need, const char* name) {
        CatalogFile f;
        f.role = role;
        f.title = title;
        f.need = need;
        f.name = name;
        return f;
    };
    using Need = CatalogFile::Need;
    add(kArchQwen4Moe35b, "qwen4-35b", "Qwen4-35B-A3B", {file("ple", "PLE", Need::Always, "Qwen4-35B-A3B-BFuzed-PLE.bfuzed"), file("drafter", "DFlash2 draft model", Need::Optional, "Qwen4-35B-A3B-DFlash2.safetensors"), file("tokenizer", "Tokenizer", Need::Always, "tiktoken.model")});
    add(kArchMuseGlimmer30b, "muse-30b", "Muse-Glimmer-1.5-30B", {file("drafter", "DFlash2 draft model", Need::Optional, "Muse-Glimmer-1.5-30B-DFlash2.bfuzed"), file("tokenizer", "Tokenizer", Need::Always, "tokenizer.json")});
    return c;
}

std::shared_ptr<Picture> paint(const Scene& scene) { return Painter(scene).run(); }

}  // namespace bfuzed::shelf
