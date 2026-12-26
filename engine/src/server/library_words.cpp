// Every sentence of the library (server/library.hpp), and its fixed words.
#include "server/library_parts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "bfuzed_format.hpp"
#include "product.hpp"

namespace bfuzed {
const char* word(FileState s) {
    static constexpr const char* k[] = {"here", "copying", "incomplete", "damaged", "missing", "away", "no_answer", "no_right", "gone", "other"};
    return k[static_cast<int>(s)];
}
const char* word(FoundBy b) {
    static constexpr const char* k[] = {"nowhere", "command_line", "chosen", "beside", "models_folder", "folder", "program"};
    return k[static_cast<int>(b)];
}
const char* word(LevelState s) {
    static constexpr const char* k[] = {"available", "needs_update", "copying", "incomplete", "damaged", "away", "no_answer", "no_right", "gone", "part_missing", "ready"};
    return k[static_cast<int>(s)];
}
const char* word(FolderState s) {
    static constexpr const char* k[] = {"here", "looking", "away", "gone", "no_answer", "no_right", "too_much"};
    return k[static_cast<int>(s)];
}
const char* word(JobState s) {
    static constexpr const char* k[] = {"queued", "running", "checking", "waiting", "done", "failed"};
    return k[static_cast<int>(s)];
}

namespace shelf {
namespace {
std::string number(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}
bool ends(const std::string& s, const char* with) { const size_t n = std::strlen(with); return s.size() >= n && s.compare(s.size() - n, n, with) == 0; }

}  // namespace

// ---- sizes: of files, as the model pages count them (1 GB = 10^9 bytes)

std::string size_words(uint64_t bytes) {
    const double b = static_cast<double>(bytes);
    if (bytes >= 999'950'000) return number(b / 1e9) + " GB";
    if (bytes >= 9'950'000) return std::to_string(static_cast<int>(b / 1e6 + 0.5)) + " MB";
    if (bytes >= 100'000) return number(b / 1e6) + " MB";
    return std::to_string(bytes / 1000 + (bytes % 1000 ? 1 : 0)) + " KB";
}

std::string part_words(uint64_t have, uint64_t bytes) {
    std::string whole = size_words(bytes);
    if (!bytes) return size_words(have);
    if (ends(whole, " GB")) return number(static_cast<double>(have) / 1e9) + " of " + whole;
    return size_words(have) + " of " + whole;
}

std::string list_words(const std::vector<std::string>& what) {
    std::string s;
    for (size_t i = 0; i < what.size(); ++i) s += (i == 0 ? "" : i + 1 == what.size() ? " and " : ", ") + what[i];
    return s;
}

// ---- names

std::string role_title(const CatalogFamily* f, const std::string& role) {
    if (f)
        for (const CatalogFile& x : f->files)
            if (x.role == role && !x.title.empty()) return x.title;
    return role == "ple" ? "PLE" : role == "drafter" ? "Draft model" : role == "tokenizer" ? "Tokenizer" : role == kRoleModel ? "Model" : role;
}

std::string title_of(const Catalog& c, const std::string& family, const std::string& role, uint32_t level) {
    const CatalogFamily* const f = c.family(family);
    const std::string title = f ? f->title : family;
    return role == kRoleModel ? title + " " + level_name(level) : role_title(f, role) + " of " + title;
}
std::string title_of(const Catalog& c, const FileHead& h) {
    if (h.kind == FileHead::Format) return h.format + " file";
    return title_of(c, h.family, h.role, h.level);
}

std::string drive_name(const std::string& path) {
    std::string s = files::drive_root(path);
    while (s.size() > 1 && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return s;
}

// ---- a file

std::string chosen_text(FileState s, const std::string& path, const std::string& other, const std::string& instead) {
    const std::string drive = drive_name(path);
    switch (s) {
        case FileState::Away: return (instead.empty() ? "On " + drive + ", not connected." : instead) + " The path is kept.";
        case FileState::NoAnswer: return drive + " does not answer. The path is kept.";
        case FileState::NoRight: return "This file cannot be read: access is denied.";
        case FileState::Gone: return "Not there any more: " + path;
        case FileState::Other: return other.empty() ? "Something else lies there now: " + path : "Something else lies there now: " + other + ".";
        case FileState::Copying: return "Still being copied.";
        case FileState::Incomplete: return "Incomplete.";
        case FileState::Damaged: return "Damaged.";
        default: return {};
    }
}

std::string file_text(const FileInfo& f, const std::string& instead) {
    switch (f.state) {
        case FileState::Here:
            switch (f.by) {
                case FoundBy::ModelsFolder: return "Models folder";
                case FoundBy::Folder: return f.folder;
                case FoundBy::Program: return "Comes with BFuzed";
                case FoundBy::CommandLine: return f.path + ", from the command line";
                case FoundBy::Chosen: return f.path + ", chosen by you";
                default: return files::folder_of(f.path);
            }
        case FileState::Copying: return "Copying, " + part_words(f.have, f.bytes);
        case FileState::Incomplete: return "Incomplete: " + part_words(f.have, f.bytes);
        case FileState::Damaged: return f.damaged ? "Damaged: " + size_words(f.damaged) : "Damaged";
        case FileState::Missing: return "Not found";
        case FileState::NoRight: return "Cannot be read: access is denied";
        default: return f.chosen ? f.chosen->text : chosen_text(f.state, f.path, {}, instead);
    }
}

// ---- a level, a model

std::string level_text(const LevelInfo& l) {
    const FileInfo& f = l.model();
    switch (l.state) {
        case LevelState::Ready: return "Downloaded";
        case LevelState::PartMissing: {
            std::vector<std::string> what;
            for (const FileInfo& x : l.files)
                if (std::find(l.missing.begin(), l.missing.end(), x.role) != l.missing.end()) what.push_back(x.title);
            const FileInfo* const one = l.missing.size() == 1 ? l.file(l.missing[0]) : nullptr;
            if (one && one->state == FileState::Copying) return one->title + " is being copied, " + part_words(one->have, one->bytes);
            if (one && one->state == FileState::Incomplete) return one->title + " incomplete";
            if (one && one->state == FileState::Damaged) return one->title + " damaged";
            if (one && (one->state == FileState::Away || one->state == FileState::NoAnswer)) return one->title + " not connected";
            return list_words(what) + " missing";
        }
        case LevelState::Available: return {};
        case LevelState::NeedsUpdate: return "Requires a newer BFuzed";
        default: return f.text;
    }
}

std::string model_text(const ModelInfo& m) {
    // what is missing for the levels that are here
    const LevelInfo* l = nullptr;
    for (const LevelInfo& x : m.levels)
        if (x.state == LevelState::Ready) return "Complete.";
        else if (x.state == LevelState::PartMissing && !l) l = &x;
    if (!l) return {};
    std::vector<std::string> what;
    bool shared = true;
    for (const std::string& role : l->missing) {
        const FileInfo* const f = l->file(role);
        what.push_back(f->title + (f->bytes ? " (" + size_words(f->bytes) + ")" : ""));
        shared = shared && f->state == FileState::Missing;
    }
    if (what.size() == 1 && !shared) return l->file(l->missing[0])->title + ": " + l->file(l->missing[0])->text;
    return (what.size() == 1 ? "1 file is missing: " : std::to_string(what.size()) + " files are missing: ") + list_words(what) + ". Every level needs " + (what.size() == 1 ? "it." : "them.");
}

std::string added_text(const LevelInfo& l) {
    if (l.state == LevelState::Ready) return l.title + " is complete.";
    if (l.state == LevelState::PartMissing) {
        std::vector<std::string> what;
        for (const std::string& role : l.missing)
            if (const FileInfo* const f = l.file(role)) what.push_back(f->title + (f->bytes ? " (" + size_words(f->bytes) + ")" : ""));
        return l.title + ": " + list_words(what) + (what.size() == 1 ? " is missing." : " are missing.");
    }
    const FileInfo& f = l.model();
    if (l.state == LevelState::Incomplete) return l.title + " is incomplete: " + part_words(f.have, f.bytes) + ".";
    if (l.state == LevelState::Copying) return l.title + " is still being copied: " + part_words(f.have, f.bytes) + ".";
    if (l.state == LevelState::Damaged) return l.title + " is damaged.";
    if (l.state == LevelState::NeedsUpdate) return l.title + " requires a newer BFuzed.";
    return l.title + ": " + l.text + (!l.text.empty() && l.text.back() == '.' ? "" : ".");
}

std::string slow_text(const std::string& path, double speed) {
    if (speed <= 0.0 || speed >= 4.5e8) return {};            // an SSD of the older kind is fast enough
    return "On " + drive_name(path) + " it is read at " + std::to_string(static_cast<int>(speed / 1e6 + 0.5)) + " MB/s. On a fast SSD this model is faster.";
}

std::string job_text(const JobStatus& j, const std::string& more) {
    const bool move = j.kind == JobStatus::Move;
    switch (j.state) {
        case JobState::Queued: return "Queued";
        case JobState::Running: return move ? "Copying to " + j.to : "Verifying";
        case JobState::Checking: return "Verifying the copy";
        case JobState::Waiting:
            if (j.reason == "loading") return "Continues when the model is loaded.";
            if (j.reason == "in_use") return "Waits until the model is unloaded.";
            if (j.reason == "away") return more + " Continues when it is back.";
            return drive_name(j.to) + " is full, " + size_words(j.bytes - std::min(j.done, j.bytes)) + " are needed. Continues when there is room.";
        case JobState::Done:
            if (move) return "Moved to " + j.to + "." + (more.empty() ? "" : " The old file is deleted when the model is unloaded.");
            return j.damaged ? "Damaged: " + size_words(j.damaged) : "No errors.";
        case JobState::Failed: return more.empty() ? "It did not work." : more;
    }
    return {};
}

// ---- a folder, a file that cannot be used

std::string folder_text(const FolderInfo& f, const std::vector<std::string>& parts, int hidden) {
    switch (f.state) {
        case FolderState::Looking: return "Looking ...";
        case FolderState::Away: return (f.instead.empty() ? "Not connected." : f.instead) + " The path is kept.";
        case FolderState::Gone: return "Not there any more.";
        case FolderState::NoAnswer: return "Does not answer.";
        case FolderState::NoRight: return "BFuzed may not read this folder.";
        case FolderState::Here: case FolderState::TooMuch: break;
    }
    std::vector<std::string> what;
    if (f.levels) what.push_back(f.levels == 1 ? "1 level" : std::to_string(f.levels) + " levels");
    what.insert(what.end(), parts.begin(), parts.end());
    std::string s;
    for (const std::string& w : what) s += (s.empty() ? "" : ", ") + w;
    if (s.empty()) s = f.models ? "No models yet" : "No models in it";
    if (hidden) s += hidden == 1 ? ". 1 file is taken off the list" : ". " + std::to_string(hidden) + " files are taken off the list";
    if (f.state == FolderState::TooMuch) s += ". Too much to look through: choose a folder deeper down.";
    return s;
}

std::string other_text(const std::string& reason, const std::string& format, const std::string& needs) {
    if (reason == "format") return "Another format" + (format.empty() ? "" : " (" + format + ")") + ". BFuzed runs .bfuzed files.";
    if (reason == "needs_update") return needs.empty() ? "Requires a newer BFuzed." : "Requires BFuzed " + needs + ".";
    if (reason == "unknown_model") return "Belongs to a model this version does not know.";
    if (reason == "damaged") return "This is not a BFuzed file, or its beginning is damaged.";
    if (reason == "unfinished") return "Not finished: it is still being downloaded or copied, or that was broken off.";
    if (reason == "cloud") return "Only in the cloud. Make it available on this computer first.";
    return {};
}

// ---- why something was not done

Refusal refusal(Trouble t, const std::string& path, const std::string& words) {
    switch (t) {
        case Trouble::None: return {};
        case Trouble::NotThere: return {"not_there", "Not found: " + path};
        case Trouble::Away: return {"away", drive_name(path) + " is not connected."};
        case Trouble::NoAnswer: return {"no_answer", drive_name(path) + " does not answer."};
        case Trouble::NoRight: return {"no_right", "Access is denied: " + path};
        case Trouble::Held: return {"held", files::name_of(path) + " is open in another program."};
        case Trouble::Full: return {"full", drive_name(path) + " is full."};
        case Trouble::Other: break;
    }
    return {"system", path + ": " + (words.empty() ? files::last_words() : words)};
}

Refusal refusal(const char* reason, const std::string& what, const std::string& more) {
    static const std::map<std::string, std::string> kText = {                              // $: what, #: more
        {"no_path", "This is not a whole path. It begins with a drive or a network name, for example "
#ifdef _WIN32
                    "D:\\Models."
#else
                    "/home/me/models."
#endif
        },
        {"nothing", "No BFuzed model in $."},
        {"too_much", "Too much to look through. Choose a folder deeper down."},
        {"not_folder", "This is not a folder: $"},
        {"not_file", "This is a folder. Choose a file: $"},
        {"format", "$: another format (#). BFuzed runs .bfuzed files."},
        {"needs_update", "$ requires a newer BFuzed."},
        {"unknown_model", "$ belongs to a model this version does not know."},
        {"damaged", "$ is not a BFuzed file, or its beginning is damaged."},
        {"not_model", "$ is not a file of a BFuzed model."},
        {"incomplete", "$ is incomplete: #."},
        {"other_file", "This is $, not #."},
        {"unknown", "There is no model $."},
        {"command_line", "It was named on the command line, for as long as BFuzed runs: $"},
        {"models_folder", "Downloads go to this folder. Choose another models folder instead of removing it."},
        {"own_folder", "This folder belongs to BFuzed. It is always looked through."},
        {"not_listed", "This folder is not on the list: $"},
        {"not_known", "BFuzed does not know this file: $"},
        {"small_files", "$ is formatted as #, which cannot hold files above 4 GB."},
        {"same", "It is there already."},
        {"exists", "Another file of this name is there already: $"},
        {"loaded", "$ is in use by the loaded model. Unload it first."},
        {"download", "$ is in use by a download."},
        {"job", "$ is being moved or checked."},
        {"held", "$ is open in another program. Nothing was changed."},
        {"link", "$ lies behind a link (#). BFuzed deletes nothing through a link."},
        {"read_only", "$ is write-protected. Nothing was changed."},
        {"full", "#"},
        {"cannot_save", "The list of your folders and files could not be saved: $"},
        {"no_checksums", "Nothing is known to compare it with: $ carries no checksums, and the catalog does not have it."},
        {"changed", "$ has changed in the meantime. Nothing was deleted."},
        {"stopped", "BFuzed is ending."},
        {"nothing_to_do", "There is nothing to do."},
    };
    Refusal r;
    r.reason = reason;
    const auto it = kText.find(reason);
    for (const char c : it == kText.end() ? std::string(reason) : it->second) r.text += c == '$' ? what : c == '#' ? more : std::string(1, c);
    return r;
}

}  // namespace shelf
}  // namespace bfuzed
