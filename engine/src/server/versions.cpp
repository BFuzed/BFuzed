#include "server/versions.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>

#include "chat_format.hpp"
#include "platform/file_facts.hpp"
#include "product.hpp"
#include "server/download_sum.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr int kMostTries = 2;                                 // a new version that did not come up so often is taken back
constexpr const char *kTop = "top", *kList = "package.json";
constexpr const char* kSteps[] = {"none", "fetching", "ready", "changing", "trying", "returning", "back", "refused"};   // in the order of VersionChange::Step

fs::path path_of(std::string_view text) { return fs::path(std::u8string(text.begin(), text.end())); }

std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

bool is_version(const std::string& s) {
    return !s.empty() && s.size() < 24 && s[0] >= '0' && s[0] <= '9' && s.find_first_not_of("0123456789.") == std::string::npos && s.find("..") == std::string::npos && s.back() != '.';
}

// A path of a list: below the root, and nothing that leads out of it.
bool is_inside(const std::string& path) {
    if (path.empty() || path.front() == '/' || path.find_first_of("\\:") != std::string::npos) return false;
    for (const fs::path& part : path_of(path))
        if (part == ".." || part == "." || part.empty()) return false;
    return true;
}

// A link to somewhere else, of any kind: nothing is ever done through one.
bool is_link(const fs::path& p) {
#ifdef _WIN32
    const DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT);
#else
    std::error_code ec;
    return fs::is_symlink(fs::symlink_status(p, ec));
#endif
}

std::string system_words(const std::error_code& ec) { return files::system_error(ec); }

std::error_code last_error() {
#ifdef _WIN32
    return std::error_code(static_cast<int>(GetLastError()), std::system_category());
#else
    return std::error_code(errno, std::generic_category());
#endif
}

// What was written has reached the drive.
bool flush(const fs::path& p) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h);
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

// The name `to` belongs to the file `from` afterwards, in one step, whatever had it before. A virus scanner may hold a new file for a moment.
std::error_code take_name(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    for (int i = 0; i < 40; ++i) {
        if (i) std::this_thread::sleep_for(std::chrono::milliseconds(i < 10 ? 25 : 100));
#ifdef _WIN32
        if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return {};
        ec = last_error();
        if (ec.value() != ERROR_ACCESS_DENIED && ec.value() != ERROR_SHARING_VIOLATION && ec.value() != ERROR_LOCK_VIOLATION) return ec;
        BY_HANDLE_FILE_INFORMATION about{};
        const HANDLE h = CreateFileW(to.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        const bool alone = h != INVALID_HANDLE_VALUE && GetFileInformationByHandle(h, &about) && about.nNumberOfLinks < 2;
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (alone && i >= 10) {                               // a program that runs, on a drive that knows no second names: it can only be moved out of the way
            const fs::path aside = to.parent_path() / (to.filename().native() + L".old");
            DeleteFileW(aside.c_str());
            if (MoveFileExW(to.c_str(), aside.c_str(), MOVEFILE_WRITE_THROUGH)) {
                if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH)) return {};
                ec = last_error();
                MoveFileExW(aside.c_str(), to.c_str(), 0);
                return ec;
            }
        }
#else
        if (::rename(from.c_str(), to.c_str()) == 0) {
            flush(to.parent_path());
            return {};
        }
        return last_error();
#endif
    }
    return ec;
}

// `to` is the same file as `from` afterwards, or, where the drive knows no second names, a copy of it. In one step, by way of <to>.new.
std::error_code second_name(const fs::path& from, const fs::path& to) {
    std::error_code ec, none;
    fs::create_directories(to.parent_path(), ec);
    const fs::path fresh = to.parent_path() / (to.filename().native() + fs::path(".new").native());
    fs::remove(fresh, ec);
    fs::create_hard_link(from, fresh, ec);
    if (ec) {
        ec.clear();
        if (fs::copy_file(from, fresh, fs::copy_options::overwrite_existing, ec); !ec) flush(fresh);
    }
    if (!ec) ec = take_name(fresh, to);
    if (ec) fs::remove(fresh, none);
    return ec;
}

// A program that runs, or a library that one has loaded (Linux: only the program): the system lets nobody write into it.
bool runs_somewhere(const fs::path& p) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_SHARING_VIOLATION;
    CloseHandle(h);
#else
    const int fd = ::open(p.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) return errno == ETXTBSY;
    ::close(fd);
#endif
    return false;
}

bool same_content(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec)) return true;
    return !ec && fs::file_size(a, ec) == fs::file_size(b, ec) && !ec && sha256_of(text_of(a)) == sha256_of(text_of(b));
}

bool write_whole(const fs::path& path, const std::string& text, std::string& err) {
    const fs::path fresh = path.parent_path() / (path.filename().native() + fs::path(".new").native());
    std::ofstream f(fresh, std::ios::binary | std::ios::trunc);
    f << text;
    f.close();
    std::error_code ec = f ? std::error_code() : last_error();
    if (f && flush(fresh)) ec = take_name(fresh, path);
    else if (!ec) ec = last_error();
    if (!ec) return true;
    err = "'" + text_of(path) + "' cannot be written: " + system_words(ec);
    std::error_code none;
    fs::remove(fresh, none);
    return false;
}

std::string read_whole(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return f ? s.str() : std::string();
}

// Every file below `folder`, never through a link. `links`: there was one.
void walk(const fs::path& folder, const std::function<void(const fs::path&)>& file, bool& links) {
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        if (is_link(it->path())) links = true;
        else if (std::error_code e; fs::is_directory(it->symlink_status(e))) walk(it->path(), file, links);
        else file(it->path());
    }
}

// The folders below `folder` that are empty, and itself when it is.
void remove_empty(const fs::path& folder) {
    std::error_code ec;
    std::vector<fs::path> below;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
        if (!is_link(it->path()) && fs::is_directory(it->symlink_status(ec))) below.push_back(it->path());
    for (const fs::path& p : below) remove_empty(p);
    fs::remove(folder, ec);                                   // refused when something is in it
}

}  // namespace

std::string sha256_of(const std::string& path) {
    std::ifstream f(path_of(path), std::ios::binary);
    if (!f) return "";
    Sha256 s;
    std::vector<char> part(1 << 20);
    while (f.read(part.data(), static_cast<std::streamsize>(part.size())), f.gcount() > 0) s.add(part.data(), static_cast<size_t>(f.gcount()));
    return f.bad() ? "" : s.hex();
}

Versions::Versions(std::string root, std::string own) : root_(std::move(root)), own_(std::move(own)) {}

std::string Versions::folder(const std::string& version) const { return text_of((path_of(root_) / "Program" / version).make_preferred()); }

// ---- how far a change has come ----

VersionChange Versions::change() const {
    VersionChange c;
    Json j;
    std::string err;
    const std::string text = read_whole(path_of(root_) / "Program" / "update.json");
    if (text.empty() || !json_parse(text, j, err)) return c;
    const auto word = [&j](const char* key) { const Json* v = j.get(key); return v && v->is_str() ? v->s : std::string(); };
    const std::string step = word("step");
    c.from = word("from"), c.to = word("to"), c.why = word("why"), c.package = word("package");
    const auto s = std::find(std::begin(kSteps), std::end(kSteps), step);
    if (s == std::end(kSteps) || !is_version(c.from) || !is_version(c.to)) return VersionChange();
    c.step = static_cast<VersionChange::Step>(s - std::begin(kSteps));
    if (const Json* v = j.get("at_start")) c.at_start = v->b;
    if (const Json* v = j.get("tries"); v && v->type == Json::Num) c.tries = std::atoi(v->s.c_str());
    return c;
}

bool Versions::note(const VersionChange& c, std::string& err) {
    const fs::path p = path_of(root_) / "Program" / "update.json";
    if (c.step == VersionChange::None) {
        std::error_code ec;
        fs::remove(p, ec);
        if (ec) err = "'" + text_of(p) + "' cannot be deleted: " + system_words(ec);
        return !ec;
    }
    return write_whole(p, "{ \"version\": 1, \"step\": \"" + std::string(kSteps[c.step]) + "\", \"from\": " + json_quote(c.from) + ", \"to\": " + json_quote(c.to) + ", \"at_start\": " + (c.at_start ? "true" : "false") +
                              ", \"tries\": " + std::to_string(c.tries) + ", \"why\": " + json_quote(c.why) + ", \"package\": " + json_quote(c.package) + " }\n", err);
}

// ---- what belongs to a version ----

std::vector<Versions::Listed> Versions::list(const std::string& version) const { return is_version(version) ? list_in(folder(version)) : std::vector<Listed>(); }

std::vector<Versions::Listed> Versions::list_in(const std::string& folder) {
    std::vector<Listed> all;
    Json j;
    std::string err;
    if (!json_parse(read_whole(path_of(folder) / kList), j, err)) return all;
    const Json* const text = j.get("signed");
    const Json* const files = text ? text->get("files") : nullptr;
    if (!files || files->type != Json::Arr) return all;
    for (const Json& f : files->a) {
        const Json *path = f.get("path"), *sum = f.get("sha256");
        if (path && path->is_str() && sum && sum->is_str() && is_inside(path->s)) all.push_back({sum->s, path->s});
    }
    return all;
}

std::vector<std::string> Versions::top_files(const std::string& version) const {
    std::vector<std::string> names;
    for (const Listed& l : list(version))
        if (l.path.find('/') == std::string::npos) names.push_back(l.path);
    return names;
}

bool Versions::complete(const std::string& version, bool deep, std::string& err) const {
    const std::vector<Listed> all = list(version);
    const std::string mine = "Program/" + version + "/";
    bool programs = false;
    for (const Listed& l : all) {
        const bool top = l.path.find('/') == std::string::npos, inside = l.path.rfind(mine, 0) == 0;
        if (!top && !inside) continue;                        // Models/README.txt: it lies with the user's files
        const fs::path p = top && version != own_ ? path_of(folder(version)) / kTop / path_of(l.path) : path_of(root_) / path_of(l.path);
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) { err = "'" + text_of(p) + "' is missing."; return false; }
        // the files of the page, and texts, may be changed by whoever wants to
        const bool free = l.path.rfind(mine + "web/", 0) == 0 || l.path.ends_with(".txt") || l.path.ends_with(".md");
        if (deep && !free && sha256_of(text_of(p)) != l.sha256) { err = "'" + text_of(p) + "' is not the file that belongs to version " + version + "."; return false; }
        programs = programs || top;
    }
    if (!programs) err = "'" + folder(version) + "' holds no version of the program.";
    return programs;
}

std::string Versions::previous() const {
    std::string v = read_whole(path_of(root_) / "Program" / "previous"), err;
    v.erase(std::find_if(v.begin(), v.end(), [](char c) { return (c < '0' || c > '9') && c != '.'; }), v.end());
    return is_version(v) && v != own_ && complete(v, false, err) ? v : "";
}

std::map<std::string, std::string> Versions::contents(Read read) const {
    std::map<std::string, std::string> all;
    std::error_code ec;
    const std::lock_guard<std::mutex> lock(mu_);
    if (read == Read::Anew) seen_.clear();
    for (const Listed& l : list(own_)) {
        const fs::path p = path_of(root_) / path_of(l.path);
        if (l.path.rfind("Models/", 0) == 0 || all.count(l.sha256) || !fs::is_regular_file(p, ec)) continue;
        if (read != Read::No) {
            const uint64_t bytes = fs::file_size(p, ec);
            const int64_t time = static_cast<int64_t>(fs::last_write_time(p, ec).time_since_epoch().count());
            Seen& s = seen_[l.path];
            if (s.sha256.empty() || s.bytes != bytes || s.time != time) s = {bytes, time, sha256_of(text_of(p))};
            if (s.sha256 != l.sha256) continue;
        }
        all.emplace(l.sha256, text_of(p));
    }
    return all;
}

// ---- the change ----

// Brings the files at the top from those of `from` to those of `to`. Every step can be done again, so a change that was cut off is simply made once more.
bool Versions::swap(const std::string& from, const std::string& to, std::string& err) {
    const fs::path root = path_of(root_), old_top = path_of(folder(from)) / kTop, new_top = path_of(folder(to)) / kTop;
    const std::vector<std::string> a = top_files(from), b = top_files(to);
    std::vector<std::string> names = b;
    for (const std::string& n : a)
        if (std::find(b.begin(), b.end(), n) == b.end()) names.push_back(n);
    // the program itself changes last: while the old one lies there it is the one that starts next, and finishes this
    std::stable_partition(names.begin(), names.end(), [](const std::string& n) { return path_of(n).stem() != path_of(product_slug()); });
    std::error_code ec;
    const auto failed = [&](const std::string& n) { err = "'" + text_of(root / path_of(n)) + "' cannot be changed: " + system_words(ec); return false; };
    for (const std::string& n : names) {
        const fs::path here = root / path_of(n), kept = old_top / path_of(n), fresh = new_top / path_of(n);
        std::error_code none;
        const bool is_there = fs::is_regular_file(here, none), is_new = fs::is_regular_file(fresh, none), is_kept = fs::is_regular_file(kept, none);
        const bool done = is_there && is_new && same_content(here, fresh);                     // changed already, or the same in both versions
        const bool keep = done ? !is_kept && std::find(a.begin(), a.end(), n) != a.end() : is_there && !(is_kept && same_content(here, kept));
        if (keep && (ec = second_name(here, kept))) return failed(n);
        if (done) continue;
        if (is_new) {
            if ((ec = second_name(fresh, here))) return failed(n);
        } else if (is_there) {
            fs::remove(here, ec);
            if (ec) return failed(n);
        }
    }
    for (const std::string& n : names)                        // what a change that was cut off has left behind
        for (const fs::path& at : {root, old_top, new_top}) fs::remove(at / path_of(n + ".new"), ec);
    return true;
}

bool Versions::put_in_place(const std::string& to, std::string& err) {
    if (to == own_ || !complete(to, true, err)) return false;
    VersionChange c;
    c.step = VersionChange::Changing;
    c.from = own_, c.to = to;
    if (!note(c, err)) return false;
    if (swap(own_, to, err)) {
        c.step = VersionChange::Trying;
        if (note(c, err)) return true;
    }
    std::string again;
    give_back(c, err, again);
    return false;
}

bool Versions::give_back(VersionChange c, const std::string& why, std::string& err) {
    c.step = VersionChange::Returning;                        // whoever starts when this is cut off goes on with it
    c.why = why;
    note(c, err);
    if (!swap(c.to, c.from, err)) return false;
    c.step = VersionChange::Back;
    return note(c, err);
}

bool Versions::put_back(const std::string& why, std::string& err) {
    const VersionChange c = change();
    if (c.step == VersionChange::Changing || c.step == VersionChange::Trying || c.step == VersionChange::Returning) return give_back(c, why, err);
    err = "There is nothing to put back.";
    return false;
}

Versions::Start Versions::at_start() {
    VersionChange c = change();
    std::string err;
    const bool old_one = own_ == c.from, new_one = own_ == c.to;
    if (c.step != VersionChange::None && !old_one && !new_one) {                               // somebody has unpacked a third version over this folder
        note(VersionChange(), err);
        return Start::GoOn;
    }
    switch (c.step) {
        case VersionChange::Ready:
            if (!old_one || !c.at_start) break;
            return put_in_place(c.to, err) ? Start::StartAgain : Start::GoOn;
        case VersionChange::Changing:                         // cut off in the middle
            if (complete(c.to, true, err) && swap(c.from, c.to, err)) {
                c.step = VersionChange::Trying;
                c.tries = new_one;
                note(c, err);
                return new_one ? Start::GoOn : Start::StartAgain;
            }
            c.why = err;
            give_back(c, c.why, err);
            return new_one ? Start::StartAgain : Start::GoOn;
        case VersionChange::Returning:
            return give_back(c, c.why, err) && new_one ? Start::StartAgain : Start::GoOn;
        case VersionChange::Trying:
            if (old_one) { note(VersionChange(), err); break; }                                // somebody has put the old one back by hand
            if (c.tries >= kMostTries && put_back("It did not start.", err)) return Start::StartAgain;
            ++c.tries;
            note(c, err);
            break;
        default: break;
    }
    return Start::GoOn;
}

bool Versions::came_up() {
    const VersionChange c = change();
    std::string err;
    if (c.step != VersionChange::Trying || c.to != own_) return false;
    write_whole(path_of(root_) / "Program" / "previous", c.from + "\n", err);
    note(VersionChange(), err);
    return true;
}

// ---- what is left over ----

int Versions::keep_edited(const std::string& version, const std::string& folder_to) const {
    std::map<std::string, std::string> known;
    for (Listed& l : list(version)) known[l.path] = l.sha256;
    if (known.empty()) return 0;
    const fs::path from = path_of(folder(version));
    int n = 0;
    bool links = false;
    walk(from / "web", [&](const fs::path& p) {
        const std::string rel = text_of(fs::path(p.lexically_relative(from).generic_u8string()));
        const auto k = known.find("Program/" + version + "/" + rel);
        if (k != known.end() && sha256_of(text_of(p)) == k->second) return;
        const fs::path to = path_of(folder_to) / path_of(rel);
        std::error_code ec;
        fs::create_directories(to.parent_path(), ec);
        fs::copy_file(p, to, fs::copy_options::overwrite_existing, ec);
        n += !ec;
    }, links);
    return n;
}

int Versions::clear_away(const std::string& edited) const {
    const fs::path program = path_of(root_) / "Program";
    const VersionChange c = change();
    const std::string before = previous();
    std::set<std::string> stay{own_, before};
    if (c.step != VersionChange::None && c.step != VersionChange::Back && c.step != VersionChange::Refused) stay.insert({c.from, c.to});
    // three kinds of folders: a version, one that is being deleted (.old), one that was being fetched (.new)
    struct Going { std::string version, ending; };
    std::vector<Going> go;
    std::error_code ec;
    for (fs::directory_iterator it(program, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (is_link(it->path()) || !fs::is_directory(it->symlink_status(e))) continue;
        Going g{text_of(it->path().filename()), ""};
        if (g.version.size() > 4 && (g.version.ends_with(".new") || g.version.ends_with(".old"))) g.ending = g.version.substr(g.version.size() - 4), g.version.resize(g.version.size() - 4);
        if (!is_version(g.version) || (g.ending == ".new" && c.step == VersionChange::Fetching && c.to == g.version) || (g.ending.empty() && stay.count(g.version))) continue;
        go.push_back(std::move(g));
    }
    int gone = 0;
    for (const Going& g : go) {
        fs::path at = program / (g.version + g.ending);
        std::map<std::string, std::string> known;
        for (Listed& l : list_in(text_of(at))) known[l.path] = l.sha256;
        bool stays = false;                                   // it is in use, there is a link in it, or something that cannot be kept elsewhere
        if (g.ending.empty()) {
            if (known.empty()) continue;                      // it has no list: not one of ours
            walk(at, [&](const fs::path& p) { stays = stays || runs_somewhere(p); }, stays);
            if (stays) continue;
            const fs::path old = program / (g.version + ".old");
            fs::rename(at, old, ec);
            if (ec) continue;
            at = old;
        }
        const auto rel = [&at](const fs::path& p) { return text_of(fs::path(p.lexically_relative(at).generic_u8string())); };
        if (g.ending != ".new" && !known.empty())
            walk(at, [&](const fs::path& p) {
                const std::string name = rel(p);
                const auto k = known.find("Program/" + g.version + "/" + name);
                if (name.rfind("top/", 0) == 0 || name == kList || (k != known.end() && sha256_of(text_of(p)) == k->second)) return;
                const fs::path to = path_of(edited) / g.version / path_of(name);
                std::error_code e;
                fs::create_directories(to.parent_path(), e);
                fs::copy_file(p, to, fs::copy_options::overwrite_existing, e);
                stays = stays || e;
            }, stays);
        if (stays) continue;
        const auto remove = [](const fs::path& p) { std::error_code e; fs::remove(p, e); };
        walk(at, [&](const fs::path& p) { if (rel(p) != kList) remove(p); }, stays);
        remove(at / kList);                                   // the list goes last: until then it is known what the user has changed
        remove_empty(at);
        gone += !fs::exists(at, ec);
    }
    for (const std::string& n : top_files(own_)) fs::remove(path_of(root_) / path_of(n + ".old"), ec);     // see take_name
    return gone;
}

}  // namespace bfuzed
