// The queue: who fetches, who waits, what is kept for the next start (server/downloads.hpp). One file at a time is brought by a Carrier (server/download_carry.hpp), on a thread of its download.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include "server/downloads.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

#include "chat_format.hpp"
#include "platform/disk.hpp"
#include "server/download_carry.hpp"
#include "util/console.hpp"
#include "util/folders.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
std::string Downloads::size_text(uint64_t bytes) {
    char b[32];
    const double n = static_cast<double>(bytes);
    if (n >= 999.95e9) std::snprintf(b, sizeof(b), "%.1f TB", n / 1e12);
    else if (n >= 1e9) std::snprintf(b, sizeof(b), "%.1f GB", n / 1e9);
    else if (n >= 1e6) std::snprintf(b, sizeof(b), "%.0f MB", n / 1e6);
    else std::snprintf(b, sizeof(b), "%.1f KB", n / 1e3);
    return b;
}

namespace {
std::string size_text(uint64_t bytes) { return Downloads::size_text(bytes); }

using Clock = std::chrono::steady_clock;
using State = DownloadState;
using Reason = DownloadReason;

constexpr uint64_t kLittleRoom = 5'000'000'000;               // less than this left on a drive is worth a word
constexpr double kSpeedOfOne = 6e6;                           // bytes a second of a limit for which one connection is enough
constexpr auto kSaveEach = std::chrono::seconds(15);          // while something runs, so that the list knows about how far it was when its drive is away the next time

double now_epoch() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
Clock::duration after(double seconds) { return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)); }

bool unfinished(State s) { return s != State::Done && s != State::Failed; }

// ---- words ----

std::string clock_text(double epoch) {                        // 16:20, on the clock of the wall
    const std::time_t t = static_cast<std::time_t>(epoch);
    std::tm wall{};
#ifdef _WIN32
    localtime_s(&wall, &t);
#else
    localtime_r(&t, &wall);
#endif
    char b[16];
    std::snprintf(b, sizeof(b), "%02d:%02d", wall.tm_hour, wall.tm_min);
    return b;
}

std::string server_name(const std::string& url) {
    https::Url u;
    if (!https::split_url(url, u)) return "The server";
    if (u.host == "huggingface.co") return "Hugging Face";
    if (u.host == "github.com" || u.host.find("githubusercontent.com") != std::string::npos) return "GitHub";
    return u.host;
}

std::string part_name(const WantedFile& f) {
    if (f.role == "ple") return "the PLE";
    if (f.role == "drafter") return "the draft model";
    if (f.role == "tokenizer") return "the tokenizer";
    if (f.role == "model") return "the model file";
    return f.name;
}

std::string without_end(std::string root) {                   // "D:\" -> "D:"
    while (root.size() > 1 && (root.back() == '\\' || root.back() == '/')) root.pop_back();
    return root;
}

// "D:", "/mnt/models"; of a path whose drive is not there, what the path says. It asks the drive, so it may take its time.
std::string drive_name(const std::string& path) {
    disk::Drive d;
    disk::Error e;
    const std::string s = without_end(disk::drive_of(path, d, e) ? d.root : std::filesystem::path(std::u8string(path.begin(), path.end())).root_name().string());
    return s.empty() ? path : s;
}

std::string status_code(const std::string& detail) {          // "HTTP 401: Invalid ..." -> " (401)"
    if (detail.compare(0, 5, "HTTP ") != 0 || detail.size() < 8) return "";
    return " (" + detail.substr(5, 3) + ")";
}

constexpr const char* kAnotherDrive = "another drive is there now";

// Every sentence about a download that the user sees.
std::string sentence(const DownloadStatus& s, const Wanted& w) {
    const std::string server = w.files.empty() || w.files[0].urls.empty() ? "The server" : server_name(w.files[static_cast<size_t>(std::max(0, s.file))].urls[0]);
    switch (s.state) {
        case State::Queued: return "Queued";
        case State::Running: return "Downloading";
        case State::Checking: return s.left ? "Verifying, about " + std::to_string(std::max(1, static_cast<int>(*s.left + 0.5))) + " s" : "Verifying";
        case State::Paused: return "Paused, " + size_text(s.done) + " of " + size_text(s.bytes);
        case State::Done: return s.title + " is downloaded.";
        default: break;
    }
    switch (s.reason) {
        case Reason::Offline: return "No connection. Resumes by itself.";
        case Reason::Server: return server + " has a problem. Tries again by itself.";
        case Reason::Limit: return server + " asks for a pause. Continues at " + clock_text(now_epoch() + s.retry.value_or(0.0) + 30.0) + ".";
        case Reason::Shared:
            for (const FileStatus& f : s.files)
                if (!f.by.empty() && f.state != State::Done) return "Waits for " + part_name(w.files[static_cast<size_t>(&f - s.files.data())]) + ".";
            return "Waits for another download.";
        case Reason::Loading: return "Continues when the model is loaded.";
        case Reason::Held: return "Continues when the game is closed.";
        case Reason::Full: return s.drive + " is full, " + size_text(std::max<uint64_t>(s.missing, 1'000'000)) + " are missing. Continues when there is room.";
        case Reason::DriveGone: return s.detail == kAnotherDrive ? s.drive + " is another drive now. Continues when the one from before is back." : s.drive + " is not connected. Continues when it is back.";
        case Reason::InUse: return s.done >= s.bytes && s.bytes ? "Complete. Takes the place of the old file when the model is unloaded." : "Another program is writing this file. Continues when it is done.";
        case Reason::Damaged: return "Arrived damaged twice. The disk or the RAM of this computer may be at fault.";
        case Reason::DamagedThere: return "The file on the server is damaged. Your computer is fine.";
        case Reason::Changed: return "The server has a newer file now.";
        case Reason::Gone: return "The server no longer has this file.";
        case Reason::Refused: return "The server does not give out this file" + status_code(s.detail) + ".";
        case Reason::Certificate: return "The server could not prove its identity. Check the date and time of this computer.";
        case Reason::Proxy: return "The proxy did not let the download through.";
        case Reason::NoLibrary: return "libcurl is missing. Install it: " + s.detail;
        case Reason::Address: return "This address is not one that downloads may come from.";
        case Reason::NoRight: return "No permission to write to this folder.";
        case Reason::TooLarge: return s.drive + " is formatted as FAT32, which cannot hold files above 4 GB.";
        case Reason::Name: return "The path is too long, or has characters that this system does not allow.";
        case Reason::Exists: return "Another file has this name already: " + s.detail;
        default: return s.detail.empty() ? "It did not work." : "It did not work: " + s.detail;
    }
}

// ---- small things ----

bool metered_connection() {
#ifdef _WIN32
    struct Hint { int level, cost; BOOLEAN approaching, over, roaming; };                      // NL_NETWORK_CONNECTIVITY_HINT, Windows 10 2004
    using Get = DWORD(WINAPI*)(Hint*);
    const HMODULE lib = GetModuleHandleW(L"iphlpapi.dll") ? GetModuleHandleW(L"iphlpapi.dll") : LoadLibraryW(L"iphlpapi.dll");
    const auto get = lib ? reinterpret_cast<Get>(reinterpret_cast<void*>(GetProcAddress(lib, "GetNetworkConnectivityHint"))) : nullptr;
    Hint h{};
    return get && get(&h) == NO_ERROR && (h.cost == 2 || h.cost == 3);                         // a fixed amount, or paid by the byte
#else
    return false;
#endif
}

bool may_write_in(std::string folder, disk::Error& e) {       // tried with a file, in the nearest folder that is there
    while (!disk::there(folder)) {
        const std::string up = disk::parent(folder);
        if (up == folder || up.empty()) break;
        folder = up;
    }
    const std::string path = disk::join(folder, ".bfuzed-" + std::to_string(Clock::now().time_since_epoch().count()));
    disk::Error none;
    const bool ok = disk::save(path, "x", e);
    disk::remove(path, none);
    return ok;
}

bool hexadecimal(const std::string& s, size_t n) { return s.size() == n && s.find_first_not_of("0123456789abcdef") == std::string::npos; }

std::string joined(const std::vector<std::string>& v) {
    std::string s = "[";
    for (const std::string& x : v) s += (s.size() > 1 ? "," : "") + json_quote(x);
    return s + "]";
}

// ---- the list on the drive ----

struct Job {
    struct FileNow {
        std::string path;
        uint64_t have = 0;                                    // safe on the drive
        bool done = false, before = false;                    // before: it was there already, so it is not counted
        bool left_out = false;                                // done without it: the server does not give it out
        std::string root, mark;                               // the drive on which it began (disk::Drive). Empty: it goes wherever its folder goes
    };
    Wanted w;
    std::vector<FileNow> files;
    State state = State::Queued;                              // while its thread runs: see now_of()
    Reason reason = Reason::None;
    std::string detail;
    uint64_t missing = 0;
    double added = 0.0, ended = 0.0;
    int file = -1;
    Clock::time_point again{};                                // Waiting without a place: when it is worth another look
    Clock::time_point since{};                                // has its place
    Reason waited = Reason::None;                             // what it waited for before it got it: stays its state until it is clear that this is over
    bool eager = false;                                       // "start now"
    bool alone = false;                                       // until it is done nobody else runs

    std::thread thread;
    bool busy = false;                                        // it has a place, and its thread runs
    std::atomic<bool> stop{false};
    std::shared_ptr<Carrier> carrier;
    std::string drive, drive_name;                            // id and name of the drive it writes to
    State told_state = State::Queued;                         // what the last event was about
    Reason told_reason = Reason::None;
};

const char* truth(bool b) { return b ? "true" : "false"; }

std::string text_of(const Job& j) {
    std::string s = "{\"id\":" + json_quote(j.w.id) + ",\"title\":" + json_quote(j.w.title) + ",\"note\":" + json_quote(j.w.note) + ",\"repair\":" + truth(j.w.repair) + ",\"state\":\"" +
                    word(j.state == State::Paused || !unfinished(j.state) ? j.state : State::Queued) + "\",\"reason\":\"" + (j.state == State::Failed ? word(j.reason) : "") + "\",\"detail\":" +
                    json_quote(j.state == State::Failed ? j.detail : "") + ",\"added\":" + std::to_string(j.added) + ",\"ended\":" + std::to_string(j.ended) + ",\"files\":[";
    for (size_t i = 0; i < j.w.files.size(); ++i) {
        const WantedFile& f = j.w.files[i];
        const Job::FileNow& n = j.files[i];
        s += (i ? "," : "") + std::string("{\"urls\":") + joined(f.urls) + ",\"folder\":" + json_quote(folders::to_saved(f.folder)) + ",\"name\":" + json_quote(f.name) + ",\"from\":" + std::to_string(f.from) + ",\"bytes\":" +
             std::to_string(f.bytes) + ",\"sha256\":" + json_quote(f.sha256) + ",\"git_id\":" + json_quote(f.git_id) + ",\"role\":" + json_quote(f.role) + ",\"title\":" + json_quote(f.title) + ",\"replace\":" + truth(f.replace) +
             ",\"optional\":" + truth(f.optional) + ",\"have\":" + std::to_string(n.have) + ",\"done\":" + truth(n.done) + ",\"before\":" + truth(n.before) + ",\"left_out\":" + truth(n.left_out) + ",\"root\":" +
             json_quote(folders::to_saved(n.root)) + ",\"mark\":" + json_quote(n.mark) + ",\"damaged\":[";
        for (size_t k = 0; k < f.damaged.size(); ++k) s += (k ? "," : "") + std::string("[") + std::to_string(f.damaged[k].first) + "," + std::to_string(f.damaged[k].second) + "]";
        s += "]}";
    }
    return s + "]}";
}

std::string str(const Json& v, const char* key) {
    const Json* x = v.get(key);
    return x && x->is_str() ? x->s : "";
}
uint64_t num(const Json* x) {
    uint64_t n = 0;
    if (x && x->type == Json::Num) std::from_chars(x->s.data(), x->s.data() + x->s.size(), n);
    return n;
}
double real(const Json* x) { return x && x->type == Json::Num ? std::strtod(x->s.c_str(), nullptr) : 0.0; }
bool yes(const Json& v, const char* key) {
    const Json* x = v.get(key);
    return x && x->type == Json::Bool && x->b;
}

bool read_job(const Json& v, Job& j) {
    j.w.id = str(v, "id"), j.w.title = str(v, "title"), j.w.note = str(v, "note");
    j.w.repair = yes(v, "repair");
    j.added = real(v.get("added")), j.ended = real(v.get("ended"));
    const std::string state = str(v, "state");
    j.state = state == "paused" ? State::Paused : state == "done" ? State::Done : state == "failed" ? State::Failed : State::Queued;
    for (int r = 0; r <= static_cast<int>(Reason::System); ++r)
        if (j.state == State::Failed && str(v, "reason") == word(static_cast<Reason>(r))) j.reason = static_cast<Reason>(r);
    j.detail = str(v, "detail");
    const Json* files = v.get("files");
    if (j.w.id.empty() || !files || files->a.empty()) return false;
    for (const Json& x : files->a) {
        WantedFile f;
        if (const Json* u = x.get("urls"))
            for (const Json& y : u->a) f.urls.push_back(y.s);
        f.folder = folders::from_saved(str(x, "folder")), f.name = str(x, "name"), f.sha256 = str(x, "sha256"), f.git_id = str(x, "git_id"), f.role = str(x, "role"), f.title = str(x, "title");
        f.from = num(x.get("from")), f.bytes = num(x.get("bytes"));
        f.replace = yes(x, "replace"), f.optional = yes(x, "optional");
        if (const Json* d = x.get("damaged"))
            for (const Json& y : d->a)
                if (y.a.size() == 2) f.damaged.push_back({num(&y.a[0]), num(&y.a[1])});
        if (f.urls.empty() || f.folder.empty() || !safe_name(f.name)) return false;
        Job::FileNow n;
        n.path = disk::full_path(disk::join(f.folder, f.name));
        n.done = yes(x, "done"), n.before = yes(x, "before"), n.left_out = yes(x, "left_out");
        n.have = std::min(num(x.get("have")), f.bytes);
        n.root = folders::from_saved(str(x, "root")), n.mark = str(x, "mark");
        j.w.files.push_back(std::move(f));
        j.files.push_back(std::move(n));
    }
    return true;
}

// Remembers on which drive a file begins. What lies below the folder of the program goes wherever that folder goes: only a drive that begins inside it is one to be remembered.
void begins_on(Job::FileNow& f, const disk::Drive& d) {
    const auto inside = [](const std::string& path) { return folders::to_saved(path) != path; };
    const bool known = !inside(f.path) || inside(d.root);
    f.root = known ? d.root : "", f.mark = known ? d.mark : "";
}

// The server does not give a file out, or not this one: nothing that this computer could do about it.
bool of_the_server(Reason r) { return r == Reason::Gone || r == Reason::Refused || r == Reason::Changed || r == Reason::DamagedThere || r == Reason::Address; }

HalfFile::Wants wants_of(const WantedFile& f) { return {"", "", f.name, f.role, f.urls, f.from, f.bytes, f.sha256, f.git_id}; }

bool same_files(const Wanted& a, const Wanted& b) {
    return std::equal(a.files.begin(), a.files.end(), b.files.begin(), b.files.end(), [](const WantedFile& x, const WantedFile& y) {
        return x.folder == y.folder && x.name == y.name && x.bytes == y.bytes && x.sha256 == y.sha256 && x.git_id == y.git_id;
    });
}

}  // namespace

const char* word(DownloadState s) {
    static constexpr const char* words[] = {"queued", "running", "checking", "waiting", "paused", "done", "failed"};
    return words[static_cast<size_t>(s)];
}
bool is_fault(DownloadReason r) { return (r >= DownloadReason::Damaged && r <= DownloadReason::Address) || r == DownloadReason::System; }

const char* word(DownloadReason r) {
    static constexpr const char* words[] = {"",        "offline",       "server",  "limit", "certificate", "proxy",   "shared",     "loading",  "held",      "full", "drive_gone", "in_use",
                                            "damaged", "damaged_there", "changed", "gone",  "refused",     "address", "no_library", "no_right", "too_large", "name", "exists",     "system"};
    static_assert(std::size(words) == static_cast<size_t>(DownloadReason::System) + 1);
    return words[static_cast<size_t>(r)];
}

bool safe_name(std::string_view name) {
    if (name.empty() || name.size() > 400) return false;
    for (size_t at = 0; at <= name.size();) {
        const size_t end = std::min(name.find('/', at), name.size());
        const std::string_view part = name.substr(at, end - at);
        at = end + 1;
        if (part.empty() || part.size() > 200 || part.back() == '.' || part.back() == ' ' || part.front() == ' ') return false;                       // "." and ".." are among them
        for (const char c : part)
            if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F || std::string_view("\\:*?\"<>|").find(c) != std::string_view::npos) return false;
        std::string stem(part.substr(0, part.find('.')));     // CON, com1.txt: devices of Windows
        for (char& c : stem) c = static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
        while (!stem.empty() && stem.back() == ' ') stem.pop_back();
        for (const char* device : {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"})
            if (stem == device) return false;
        if ((stem.rfind("COM", 0) == 0 || stem.rfind("LPT", 0) == 0) && stem.size() == 4 && stem[3] >= '0' && stem[3] <= '9') return false;
        for (const char* port : {"COM\xC2\xB9", "COM\xC2\xB2", "COM\xC2\xB3", "LPT\xC2\xB9", "LPT\xC2\xB2", "LPT\xC2\xB3"})
            if (stem == port) return false;
        if (end == name.size()) break;
    }
    return true;
}

std::string by_hand(const WantedFile& w) {
    const std::string url = w.urls.empty() ? "" : w.urls[0], path = disk::join(w.folder, w.name);
#ifdef _WIN32
    return "curl.exe -L -C - --create-dirs -o \"" + path + "\" \"" + url + "\"";
#else
    const auto quoted = [](const std::string& s) {
        std::string q = "'";
        for (const char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
        return q + "'";
    };
    return "mkdir -p " + quoted(disk::parent(path)) + " && wget -c -O " + quoted(path) + " " + quoted(url);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// The queue
// ---------------------------------------------------------------------------------------------------------------------

struct Downloads::Impl {
    using JobPtr = std::shared_ptr<Job>;

    DownloadOptions opt;
    const std::function<void(const DownloadEvent&)> heard;

    mutable std::mutex mu;                                    // everything below
    std::condition_variable news;
    std::vector<JobPtr> jobs, leaving;                        // leaving: thrown away, its thread has not ended yet
    std::map<std::string, const Job*> fetching;               // a file on its way: who brings it
    std::map<std::string, std::string> busy_files;            // read by others at the moment: path and drive (disk::Drive::id)
    std::deque<DownloadEvent> events;
    bool held = false, stopping = false, to_save = false, to_look = false, runs = false;
    bool poked = false;                                       // something is different: the keeper looks at everything again
    std::thread keeper;                                       // while there is something to do
    std::shared_ptr<https::Session> session;                  // while something is fetched
    Clock::time_point saved{};
    Throttle throttle;
    std::mutex saving;                                        // one writes the list at a time

    Impl(DownloadOptions o, std::function<void(const DownloadEvent&)> h) : opt(std::move(o)), heard(std::move(h)) {
        throttle.set(opt.limit);
        throttle.set_seats(opt.connections);
    }

    std::string list_path() const { return disk::join(opt.dir, "downloads.json"); }
    JobPtr find(const std::string& id) const {
        for (const JobPtr& j : jobs)
            if (j->w.id == id) return j;
        return nullptr;
    }
    void tell(DownloadEvent::Kind kind, const std::string& id, const std::string& path = {}) { events.push_back({kind, id, path}); }

    // ---- how it is ----
    bool stands_still(const Job& j, Reason& why) const {
        if (held) return why = Reason::Held, true;
        if (!j.drive.empty() && std::any_of(busy_files.begin(), busy_files.end(), [&](const auto& f) { return f.second == j.drive; })) return why = Reason::Loading, true;
        return false;
    }
    void now_of(const Job& j, State& state, Reason& reason, Carrier::View& v) const;
    const Job* owner(const std::string& path) const;
    DownloadStatus status_of(const Job& j) const;

    // ---- the thread that keeps the queue ----
    void poke() {                                             // mu is held, as for all of these
        poked = true;
        news.notify_all();
    }
    void wake();                                              // the same, and there is a keeper
    void keep();
    bool ready(const Job& j, Clock::time_point now) const;
    bool choose(Job& j, size_t& file) const;
    void begin_ready();
    void share_out();
    void look_for_changes();
    void look_at_halves(std::unique_lock<std::mutex>& lock);
    void save_list(std::unique_lock<std::mutex>& lock);
    void carry(const JobPtr& j);

    void halt(Job& j) {                                       // its thread ends soon
        j.stop = true;
        if (j.carrier) j.carrier->stop();
    }
    void drop_halves(const Job& j);
};

void Downloads::Impl::now_of(const Job& j, State& state, Reason& reason, Carrier::View& v) const {
    state = j.state, reason = j.reason;
    if (!j.busy || j.state != State::Running) return;
    if (j.carrier) v = j.carrier->view();
    Reason why = Reason::None;
    if (stands_still(j, why)) state = State::Waiting, reason = why;
    else if (v.phase == Carrier::Phase::Checking) state = State::Checking, reason = Reason::None;
    else if (v.phase == Carrier::Phase::Coming && v.line.waits != Reason::None) state = State::Waiting, reason = v.line.waits;
    else if (v.phase == Carrier::Phase::Looking && j.waited != Reason::None) state = State::Waiting, reason = j.waited;
}

// Who counts a file that several want: the one that brings it, else the first in the queue that would.
const Job* Downloads::Impl::owner(const std::string& path) const {
    const auto f = fetching.find(path);
    if (f != fetching.end()) return f->second;
    const Job* any = nullptr;
    for (const JobPtr& j : jobs)
        for (const Job::FileNow& x : j->files) {
            if (x.path != path || x.done) continue;
            if (unfinished(j->state) && j->state != State::Paused) return j.get();
            if (!any) any = j.get();
        }
    return any;
}

DownloadStatus Downloads::Impl::status_of(const Job& j) const {
    DownloadStatus s;
    Carrier::View v;
    s.id = j.w.id, s.title = j.w.title, s.note = j.w.note;
    s.detail = j.detail, s.missing = j.missing;
    s.added = j.added, s.ended = j.ended;
    now_of(j, s.state, s.reason, v);
    if (j.busy && j.carrier && s.state == State::Waiting && v.line.waits != Reason::None) s.detail = v.line.detail, s.retry = v.line.retry;
    s.file = j.file;
    bool all_here = true;
    for (size_t i = 0; i < j.files.size(); ++i) {
        const Job::FileNow& f = j.files[i];
        FileStatus x;
        x.name = j.w.files[i].name, x.title = j.w.files[i].title, x.path = f.path, x.role = j.w.files[i].role;
        x.bytes = j.w.files[i].bytes;
        x.done = f.left_out ? 0 : f.done ? x.bytes : static_cast<int>(i) == j.file && j.busy && j.carrier ? std::max(f.have, v.kept) : f.have;
        x.state = f.left_out ? State::Failed : f.done ? State::Done : static_cast<int>(i) == j.file && j.busy ? s.state : s.state == State::Failed && static_cast<int>(i) == j.file ? State::Failed : State::Queued;
        if (!f.done)
            if (const Job* o = owner(f.path); o && o != &j) x.by = o->w.id;
        if (x.by.empty() && !f.before && !f.left_out) s.bytes += x.bytes, s.done += x.done;
        all_here = all_here && f.done;
        s.files.push_back(std::move(x));
    }
    if (all_here && !s.bytes)                                 // everything was there before
        for (const FileStatus& x : s.files) s.bytes += x.bytes, s.done += x.bytes;
    if (s.state == State::Running) {
        s.speed = v.line.speed;
        if (v.line.steady > 1000.0 && s.bytes > s.done) s.left = static_cast<double>(s.bytes - s.done) / v.line.steady + 1.0;
    }
    if (s.state == State::Checking) s.checked = v.checked, s.left = v.check_left;
    s.drive = j.drive_name;
    s.text = sentence(s, j.w);
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------

void Downloads::Impl::wake() {
    poke();
    if (runs) return;
    if (keeper.joinable()) keeper.join();                     // it has said that it ends, under the lock that is held here: this takes no time
    runs = true;
    keeper = std::thread([this] { keep(); });
}

void Downloads::Impl::keep() {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
        poked = false;
        // threads that have ended
        for (auto* list : {&jobs, &leaving})
            for (size_t i = 0; i < list->size(); ++i) {
                const JobPtr j = (*list)[i];
                if (j->busy || !j->thread.joinable()) continue;
                std::thread t = std::move(j->thread);
                lock.unlock();
                t.join();
                lock.lock();
                i = static_cast<size_t>(-1);                  // the list may be another one
            }
        for (size_t i = 0; i < leaving.size();) {
            if (leaving[i]->busy) {
                ++i;
                continue;
            }
            const JobPtr j = leaving[i];
            leaving.erase(leaving.begin() + static_cast<std::ptrdiff_t>(i));
            drop_halves(*j);
        }
        if (!stopping) begin_ready();
        share_out();
        look_for_changes();
        if (to_look) {
            look_at_halves(lock);
            continue;
        }
        if (to_save) {
            save_list(lock);
            continue;
        }
        if (!events.empty()) {
            const DownloadEvent e = events.front();
            events.pop_front();
            lock.unlock();
            if (heard) heard(e);
            lock.lock();
            continue;
        }
        const auto now = Clock::now();
        bool busy = !leaving.empty(), later = false;
        auto next = now + std::chrono::hours(1);
        for (const JobPtr& j : jobs) {
            busy = busy || j->busy || j->thread.joinable();
            if (j->busy && !stopping) next = std::min(next, saved + kSaveEach);
            if (!j->busy && (j->state == State::Queued || j->state == State::Waiting)) {
                later = true;
                if (j->state == State::Waiting && j->reason != Reason::Shared) next = std::min(next, j->again);
            }
        }
        if (!busy) session.reset();
        if (!busy && (stopping || !later)) {
            runs = false;
            return;
        }
        if (busy && !stopping && now >= saved + kSaveEach) {
            to_save = true;
            continue;
        }
        news.wait_until(lock, next, [this] { return poked; });
    }
}

// The next file of a download that nobody else brings.
bool Downloads::Impl::choose(Job& j, size_t& file) const {
    for (size_t i = 0; i < j.files.size(); ++i)
        if (!j.files[i].done && !fetching.count(j.files[i].path)) return file = i, true;
    return false;
}

bool Downloads::Impl::ready(const Job& j, Clock::time_point now) const {
    if (j.busy || j.thread.joinable()) return false;
    return j.state == State::Queued || (j.state == State::Waiting && (j.reason == Reason::Shared || now >= j.again));
}

void Downloads::Impl::begin_ready() {
    const auto now = Clock::now();
    int places = opt.files;
    for (const JobPtr& j : jobs) places -= j->busy;
    const auto only = std::find_if(jobs.begin(), jobs.end(), [](const JobPtr& j) { return j->alone && (j->state == State::Queued || j->state == State::Running); });
    std::vector<JobPtr> order;
    for (const JobPtr& j : jobs)
        if (j->eager) order.push_back(j);
    for (const JobPtr& j : jobs)
        if (!j->eager) order.push_back(j);
    for (const JobPtr& j : order) {
        if (!ready(*j, now)) continue;
        size_t file = 0;
        const bool open = std::any_of(j->files.begin(), j->files.end(), [](const Job::FileNow& f) { return !f.done; });
        if (open && !choose(*j, file)) {                      // others bring what is missing
            j->state = State::Waiting, j->reason = Reason::Shared, j->detail.clear();
            continue;
        }
        if (j->reason == Reason::Shared) j->state = State::Queued, j->reason = Reason::None;
        if (places <= 0 || (only != jobs.end() && j != *only)) continue;
        --places;
        if (!session) session = std::make_shared<https::Session>(opt.agent, opt.hosts);
        j->waited = j->state == State::Waiting ? j->reason : Reason::None;
        j->state = State::Running, j->reason = Reason::None;
        j->busy = true, j->stop = false, j->eager = false;
        j->since = now;
        j->thread = std::thread([this, j] { carry(j); });
    }
}

// The connections are divided among those that fetch; with a limit for the speed there are fewer.
void Downloads::Impl::share_out() {
    int n = 0;
    for (const JobPtr& j : jobs) n += j->busy;
    if (!n) return;
    int all = opt.connections;
    if (const uint64_t limit = throttle.rate()) all = std::min(all, static_cast<int>(static_cast<double>(limit) / kSpeedOfOne) + 1);
    const int each = std::clamp(all / n, 1, opt.connections_file);
    Reason why = Reason::None;
    for (const JobPtr& j : jobs)
        if (j->busy && j->carrier) j->carrier->set_connections(each), j->carrier->hold(stands_still(*j, why));
}

void Downloads::Impl::look_for_changes() {
    for (const JobPtr& j : jobs) {
        State s;
        Reason r;
        Carrier::View v;
        now_of(*j, s, r, v);
        if (s == j->told_state && r == j->told_reason) continue;
        j->told_state = s, j->told_reason = r;
        tell(DownloadEvent::Changed, j->w.id);
    }
}

// How much of the files is there, for those that do not run. A drive can take its time to answer, so the start of the program does not wait for it.
void Downloads::Impl::look_at_halves(std::unique_lock<std::mutex>& lock) {
    to_look = false;
    for (const JobPtr& j : std::vector<JobPtr>(jobs)) {
        bool different = false;
        for (size_t i = 0; i < j->files.size() && !stopping; ++i) {
            Job::FileNow& f = j->files[i];
            if (j->busy || f.done) continue;
            lock.unlock();                                    // the path and what is wanted stay as they are
            const bool reached = disk::there(disk::parent(f.path));
            const uint64_t have = reached ? HalfFile::have(f.path, wants_of(j->w.files[i])) : 0;
            const std::string name = drive_name(f.path);
            lock.lock();
            if (j->busy) break;
            if (j->drive_name.empty()) j->drive_name = name, different = true;
            if (reached && f.have != have) f.have = have, different = true;
        }
        if (different) tell(DownloadEvent::Changed, j->w.id);
    }
}

void Downloads::Impl::save_list(std::unique_lock<std::mutex>& lock) {
    to_save = false;
    saved = Clock::now();
    if (opt.dir.empty()) return;
    for (const JobPtr& j : jobs)
        if (j->busy && j->carrier && j->file >= 0) {
            uint64_t& have = j->files[static_cast<size_t>(j->file)].have;
            have = std::max(have, j->carrier->view().kept);
        }
    std::string s = "{\"what\":\"BFuzed downloads\",\"version\":1,\"downloads\":[";
    for (size_t i = 0; i < jobs.size(); ++i) s += (i ? ",\n" : "\n") + text_of(*jobs[i]);
    s += "\n]}\n";
    lock.unlock();
    {
        const std::lock_guard<std::mutex> one(saving);
        std::string err;                                      // when it cannot be written the half files still tell what they are (left_behind)
        if (!write_whole(list_path(), s, err)) console::warn("list of downloads not saved: %s\n", console::reason(err));
    }
    lock.lock();
}

void Downloads::Impl::drop_halves(const Job& j) {
    for (const Job::FileNow& f : j.files) {
        if (f.done || fetching.count(f.path)) continue;
        if (std::any_of(jobs.begin(), jobs.end(), [&](const JobPtr& o) { return o->state != State::Done && std::any_of(o->files.begin(), o->files.end(), [&](const Job::FileNow& x) { return x.path == f.path && !x.done; }); })) continue;
        HalfFile::Wants w;
        uint64_t written = 0;
        disk::Error e;
        if (HalfFile::read_wants(f.path, w, written) || !disk::there(HalfFile::part_of(f.path))) HalfFile::discard(f.path, e);                         // only what has our record
    }
}

// The thread of a download: one file after the other.
void Downloads::Impl::carry(const JobPtr& p) {
    Job& j = *p;
    std::unique_lock<std::mutex> lock(mu);
    while (!j.stop) {
        size_t i = 0;
        if (!choose(j, i)) break;
        Job::FileNow& f = j.files[i];
        fetching[f.path] = &j;
        j.file = static_cast<int>(i);
        const auto line = session;
        lock.unlock();
        disk::Drive d;
        disk::Error none;
        const bool there = disk::drive_of(f.path, d, none);
        const std::string name = there ? without_end(d.root) : drive_name(f.path);
        const bool elsewhere = there && !f.root.empty() && d.root != f.root;                    // where a drive was is an ordinary folder now
        if (elsewhere || (there && !f.mark.empty() && !d.mark.empty() && d.mark != f.mark)) {
            lock.lock();
            fetching.erase(f.path);
            j.drive_name = without_end(f.root);
            if (j.state == State::Running) j.state = State::Waiting, j.reason = Reason::DriveGone, j.detail = elsewhere ? "nothing is mounted there" : kAnotherDrive, j.again = Clock::now() + after(5.0);
            break;
        }
        const auto carrier = std::make_shared<Carrier>(j.w, i, f.path, opt.dir, *line, throttle, [this] {
            const std::lock_guard<std::mutex> l(mu);
            poke();
        });
        lock.lock();
        if (there) begins_on(f, d);
        j.drive = d.id, j.drive_name = name;
        j.carrier = carrier;
        Reason why = Reason::None;
        carrier->hold(stands_still(j, why));
        if (j.stop) carrier->stop();
        poke();                                               // its share of the connections
        lock.unlock();
        const Carrier::Outcome o = carrier->run();
        lock.lock();
        if (const uint64_t kept = carrier->view().kept; kept || o.reason != Reason::DriveGone) f.have = kept;
        j.carrier.reset();
        fetching.erase(f.path);
        if (o.end == Carrier::Outcome::Done) {
            f.done = true, f.before = !o.fetched;
            f.have = j.w.files[i].bytes;
            to_save = true;
            tell(DownloadEvent::FileDone, j.w.id, f.path);
            j.waited = Reason::None;
            poke();                                           // others may have waited for it
            continue;
        }
        if (o.end == Carrier::Outcome::Stopped) break;
        if (o.end == Carrier::Outcome::Failed && j.w.files[i].optional && of_the_server(o.reason)) {
            f.done = f.left_out = true;
            to_save = true;
            lock.unlock();
            console::detail("The download of %s goes on without '%s' (%s): %s\n", console::ours(j.w.title), j.w.files[i].name.c_str(), word(o.reason), o.detail.c_str());
            lock.lock();
            continue;
        }
        if (j.state == State::Running) {                      // else it was paused or is to begin again in this very moment
            j.reason = o.reason, j.detail = o.detail, j.missing = o.missing;
            if (o.end == Carrier::Outcome::Waits) {
                j.state = State::Waiting;
                j.again = Clock::now() + after(o.reason == Reason::Full ? 10.0 : o.reason == Reason::InUse ? 3.0 : 5.0);
            } else {
                j.state = State::Failed;
                j.ended = now_epoch();
                tell(DownloadEvent::Failed, j.w.id);
            }
        }
        to_save = true;
        break;
    }
    if (j.state == State::Running || j.state == State::Queued) {
        j.reason = Reason::None, j.detail.clear();
        if (std::all_of(j.files.begin(), j.files.end(), [](const Job::FileNow& f) { return f.done; })) {
            j.state = State::Done;
            j.ended = now_epoch();
            tell(DownloadEvent::Done, j.w.id);
            to_save = true;
        } else {
            j.state = State::Queued;                          // back to the queue, or others bring the rest
        }
    }
    j.busy = false;
    poke();
}

// ---------------------------------------------------------------------------------------------------------------------
// From outside
// ---------------------------------------------------------------------------------------------------------------------

Downloads::Downloads(DownloadOptions opt, std::function<void(const DownloadEvent&)> heard) : p_(std::make_unique<Impl>(std::move(opt), std::move(heard))) {}
Downloads::~Downloads() { stop(); }

void Downloads::start() {
    std::vector<std::shared_ptr<Job>> found;
    std::string note;
    const Json list = p_->opt.dir.empty() ? Json{} : read_own_json(p_->list_path(), note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    if (list.type == Json::Obj)
        if (const Json* all = list.get("downloads"))
            for (const Json& v : all->a) {
                auto j = std::make_shared<Job>();
                if (!read_job(v, *j)) continue;
                j->drive_name = without_end(j->files[0].root);
                j->told_state = j->state, j->told_reason = j->reason;
                found.push_back(std::move(j));
            }
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->stopping = false;
    for (auto& j : found)
        if (!p_->find(j->w.id)) p_->jobs.push_back(std::move(j));
    p_->to_look = std::any_of(p_->jobs.begin(), p_->jobs.end(), [](const auto& j) { return j->state != State::Done; });
    if (p_->to_look) p_->wake();
}

void Downloads::stop() {
    std::unique_lock<std::mutex> lock(p_->mu);
    p_->stopping = true;
    for (auto* all : {&p_->jobs, &p_->leaving})
        for (const auto& j : *all) p_->halt(*j);
    p_->poke();
    if (!p_->keeper.joinable()) return;
    std::thread t = std::move(p_->keeper);
    lock.unlock();
    t.join();
}

DownloadPlan Downloads::plan(const Wanted& w) const {
    DownloadPlan p;
    const auto problem = [&](Reason r, std::string text, int file, std::string detail = {}) { p.problems.push_back({r, std::move(text), std::move(detail), file}); };
    if (w.id.empty() || w.id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-_/") != std::string::npos || w.files.empty()) problem(Reason::Name, "This download has no name or no files.", -1);
    https::Answer why;
    if (!https::available(why)) problem(Reason::NoLibrary, "libcurl is missing. Install it: " + why.detail, -1, why.detail);

    struct Place { DownloadPlan::Drive drive; std::string id; };
    std::vector<Place> places;
    const auto place_of = [&](const std::string& path, disk::Error& e, uint64_t* largest) -> Place* {
        disk::Drive d;
        if (!disk::drive_of(path, d, e)) return nullptr;
        if (largest) *largest = d.largest_file;
        for (Place& x : places)
            if (x.id == d.id) return &x;
        places.push_back({{d.root, d.system, d.network, d.total, d.free, 0, 0, 0}, d.id});
        return &places.back();
    };
    const auto room_for = [](const WantedFile& f, const std::string& path) {                  // that has not been taken yet
        uint64_t bytes = 0, changed = 0;
        disk::Error e;
        return disk::file_info(HalfFile::part_of(path), bytes, changed, e) && bytes >= f.bytes ? 0 : f.bytes;
    };

    std::vector<std::string> folders;
    for (size_t i = 0; i < w.files.size(); ++i) {
        const WantedFile& f = w.files[i];
        const int n = static_cast<int>(i);
        DownloadPlan::File x;
        x.name = f.name, x.role = f.role, x.bytes = f.bytes;
        if (!safe_name(f.name) || f.folder.empty()) {
            problem(Reason::Name, "The file name '" + f.name + "' is not allowed.", n);
            p.files.push_back(std::move(x));
            continue;
        }
        x.path = disk::full_path(disk::join(f.folder, f.name));
        if (x.path.size() > disk::longest_path()) problem(Reason::Name, "The path is too long for this system: " + std::to_string(x.path.size()) + " characters, " + std::to_string(disk::longest_path()) + " are allowed.", n, x.path);
        if (!hexadecimal(f.sha256, 64) && !hexadecimal(f.git_id, 40)) problem(Reason::System, "The catalog has no checksum for '" + f.name + "'.", n);
        for (const std::string& url : f.urls)
            if (!https::may_ask(p_->opt.hosts, url)) problem(Reason::Address, "This address is not one that downloads may come from.", n, url);
        if (f.urls.empty()) problem(Reason::Address, "There is no address for '" + f.name + "'.", n);
        uint64_t bytes = 0, changed = 0;
        disk::Error e;
        if (disk::file_info(x.path, bytes, changed, e)) {
            if (bytes == f.bytes && !w.repair) x.there = true;
            else if (!f.replace && !w.repair) problem(Reason::Exists, "Another file has this name already: " + x.path, n);
        }
        if (!x.there) x.have = HalfFile::have(x.path, wants_of(f));
        p.files.push_back(std::move(x));
    }

    {   // what others are doing: a file is fetched once
        const std::lock_guard<std::mutex> lock(p_->mu);
        for (DownloadPlan::File& x : p.files) {
            if (x.there || x.path.empty()) continue;
            const Job* o = p_->owner(x.path);
            if (o && o->w.id != w.id && unfinished(o->state) && o->state != State::Paused) x.by = o->w.id;                    // one that has stopped brings nothing
        }
    }
    std::vector<std::pair<WantedFile, std::string>> promised;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        std::vector<std::string> counted;
        for (const auto& j : p_->jobs) {
            if (j->w.id == w.id || !unfinished(j->state)) continue;
            for (size_t i = 0; i < j->files.size(); ++i) {
                if (j->files[i].done || std::find(counted.begin(), counted.end(), j->files[i].path) != counted.end()) continue;
                counted.push_back(j->files[i].path);
                promised.emplace_back(j->w.files[i], j->files[i].path);
            }
        }
    }
    for (size_t i = 0; i < p.files.size(); ++i) {
        const DownloadPlan::File& x = p.files[i];
        p.bytes += x.bytes;
        if (x.path.empty()) continue;
        disk::Error e;
        uint64_t largest = 0;
        Place* const at = place_of(x.path, e, &largest);
        if (!at) {
            DownloadStatus s;
            s.state = State::Failed, s.reason = reason_of(e.trouble), s.detail = e.detail, s.drive = drive_name(x.path);
            problem(s.reason, s.reason == Reason::DriveGone ? s.drive + " is not connected." : sentence(s, w), static_cast<int>(i), e.detail);
            continue;
        }
        if (x.bytes > largest) problem(Reason::TooLarge, drive_name(x.path) + " is formatted as FAT32, which cannot hold files above 4 GB.", static_cast<int>(i));
        const std::string folder = disk::parent(x.path);
        if (std::find(folders.begin(), folders.end(), folder) == folders.end()) {
            folders.push_back(folder);
            if (!x.there && !may_write_in(folder, e)) problem(e.trouble == disk::Trouble::Full ? Reason::Full : Reason::NoRight, e.trouble == disk::Trouble::Full ? drive_name(x.path) + " is full." : "No permission to write to this folder.", static_cast<int>(i), e.detail);
        }
        if (x.there || !x.by.empty()) continue;
        p.to_fetch += x.bytes - std::min(x.bytes, x.have);
        at->drive.needs += room_for(w.files[i], x.path);
    }
    for (const auto& [f, path] : promised) {
        disk::Error e;
        disk::Drive d;
        if (!disk::drive_of(path, d, e)) continue;
        for (Place& x : places)
            if (x.id == d.id) x.drive.promised += room_for(f, path);
    }
    for (Place& x : places) {
        DownloadPlan::Drive& d = x.drive;
        d.after = static_cast<int64_t>(d.free) - static_cast<int64_t>(d.promised) - static_cast<int64_t>(d.needs);
        const std::string name = without_end(d.root);
        if (d.needs && d.after < 0) problem(Reason::Full, size_text(d.needs) + " are needed, " + size_text(d.free > d.promised ? d.free - d.promised : 0) + " are free on " + name + ".", -1);
        else if (d.needs && static_cast<uint64_t>(d.after) < kLittleRoom) p.notes.push_back({Reason::Full, "Only " + size_text(static_cast<uint64_t>(d.after)) + " will be left on " + name + ".", "", -1});
        p.drives.push_back(d);
    }
    p.metered = metered_connection();
    return p;
}

bool Downloads::add(const Wanted& w, DownloadProblem& why, bool paused) {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (const auto j = p_->find(w.id); j && j->state != State::Done && same_files(j->w, w)) {
            if (j->state == State::Paused || j->state == State::Failed) j->state = State::Queued, j->reason = Reason::None, j->detail.clear();
            j->w.note = w.note;
            p_->to_save = true;
            p_->wake();
            return true;
        }
    }
    const DownloadPlan p = plan(w);
    if (!p.problems.empty()) {
        why = p.problems[0];
        return false;
    }
    auto j = std::make_shared<Job>();
    j->w = w;
    j->added = now_epoch();
    if (paused) j->state = State::Paused;
    for (const DownloadPlan::File& f : p.files) {
        Job::FileNow n;
        n.path = f.path, n.have = f.have;
        disk::Drive d;
        disk::Error none;
        if (disk::drive_of(f.path, d, none)) begins_on(n, d), j->drive_name = without_end(d.root);
        j->files.push_back(std::move(n));
    }
    const std::lock_guard<std::mutex> lock(p_->mu);
    for (size_t i = 0; i < p_->jobs.size(); ++i)
        if (p_->jobs[i]->w.id == w.id) {                      // the same thing with other files: the old one makes room
            p_->halt(*p_->jobs[i]);
            p_->leaving.push_back(p_->jobs[i]);
            p_->jobs.erase(p_->jobs.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    p_->jobs.push_back(j);
    p_->tell(DownloadEvent::Changed, w.id);
    p_->to_save = true;
    p_->wake();
    return true;
}

bool Downloads::pause(const std::string& id) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    if (!j || !unfinished(j->state)) return false;
    j->state = State::Paused, j->reason = Reason::None, j->detail.clear();
    p_->halt(*j);
    p_->to_save = true;
    p_->wake();
    return true;
}

bool Downloads::resume(const std::string& id) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    if (!j || j->state == State::Done) return false;
    if (j->state == State::Paused || j->state == State::Failed) {
        j->state = State::Queued, j->reason = Reason::None, j->detail.clear();
        j->ended = 0.0;
        p_->to_save = true;
    }
    j->again = {};
    if (j->carrier && !j->stop) j->carrier->try_now();
    p_->wake();
    return true;
}

bool Downloads::set_note(const std::string& id, const std::string& note) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    if (!j) return false;
    if (j->w.note == note) return true;
    j->w.note = note;
    p_->tell(DownloadEvent::Changed, id);
    p_->to_save = true;
    p_->wake();
    return true;
}

bool Downloads::first(const std::string& id, bool alone) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    if (!j || !unfinished(j->state)) return false;
    if (j->state == State::Paused) j->state = State::Queued, j->reason = Reason::None;
    j->again = {};
    p_->jobs.erase(std::find(p_->jobs.begin(), p_->jobs.end(), j));
    const auto open = std::find_if(p_->jobs.begin(), p_->jobs.end(), [](const auto& x) { return unfinished(x->state); });
    p_->jobs.insert(open, j);
    if (alone) {
        for (const auto& x : p_->jobs) {
            x->alone = x == j;
            if (x != j && x->busy) p_->halt(*x);              // back into the queue, until this one is done
        }
    } else if (!j->busy || j->stop) {
        for (const auto& x : p_->jobs) x->alone = false;
        int busy = 0;
        std::shared_ptr<Job> youngest;
        for (const auto& x : p_->jobs)
            if (x->busy && !x->stop) {
                ++busy;
                if (!youngest || x->since > youngest->since) youngest = x;
            }
        if (busy >= p_->opt.files && youngest) p_->halt(*youngest);                           // it goes back into the queue
    }
    if (!j->busy || j->stop) j->eager = true;
    p_->to_save = true;
    p_->wake();
    return true;
}

bool Downloads::discard(const std::string& id) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    if (!j) return false;
    p_->jobs.erase(std::find(p_->jobs.begin(), p_->jobs.end(), j));
    p_->halt(*j);
    p_->leaving.push_back(j);
    p_->tell(DownloadEvent::Changed, id);
    p_->to_save = true;
    p_->wake();
    return true;
}

void Downloads::pause_all() {
    std::vector<std::string> ids;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        for (const auto& j : p_->jobs)
            if (unfinished(j->state) && j->state != State::Paused) ids.push_back(j->w.id);
    }
    for (const std::string& id : ids) pause(id);
}

void Downloads::resume_all() {
    std::vector<std::string> ids;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        for (const auto& j : p_->jobs)
            if (j->state == State::Paused) ids.push_back(j->w.id);
    }
    for (const std::string& id : ids) resume(id);
}

void Downloads::set_limit(uint64_t bytes_per_second) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->throttle.set(bytes_per_second);
    p_->poke();
}
uint64_t Downloads::limit() const { return p_->throttle.rate(); }

void Downloads::set_files(int at_once) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->opt.files = std::clamp(at_once, 1, 12);
    p_->poke();                                               // more begin at once; when there are fewer, those that run come to their end
}

void Downloads::drive_busy(const std::string& path, bool busy) {
    disk::Drive d;
    disk::Error e;
    if (busy && !disk::drive_of(path, d, e)) return;
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (busy) p_->busy_files[path] = d.id;
    else p_->busy_files.erase(path);
    p_->share_out();                                          // before this returns: whoever is about to read a model need not wait
    p_->poke();
}

void Downloads::hold(bool on) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->held = on;
    p_->share_out();
    p_->poke();
}

std::vector<DownloadStatus> Downloads::status() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    std::vector<DownloadStatus> all;
    for (const auto& j : p_->jobs) all.push_back(p_->status_of(*j));
    return all;
}

std::optional<DownloadStatus> Downloads::status(const std::string& id) const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const auto j = p_->find(id);
    return j ? std::optional<DownloadStatus>(p_->status_of(*j)) : std::nullopt;
}

bool Downloads::active() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    return std::any_of(p_->jobs.begin(), p_->jobs.end(), [](const auto& j) { return unfinished(j->state) && j->state != State::Paused; });
}

bool Downloads::wants(const std::string& path) const {
    const std::string full = disk::full_path(path);
    const std::lock_guard<std::mutex> lock(p_->mu);
    return std::any_of(p_->jobs.begin(), p_->jobs.end(), [&](const auto& j) { return j->state != State::Done && std::any_of(j->files.begin(), j->files.end(), [&](const Job::FileNow& f) { return !f.done && f.path == full; }); });
}

std::vector<Wanted> Downloads::left_behind(const std::string& folder) const {
    namespace fs = std::filesystem;
    std::vector<Wanted> found;
    std::error_code ec;
    const std::string mark = ".part";
    for (fs::recursive_directory_iterator it(fs::path(std::u8string(folder.begin(), folder.end())), fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (it.depth() > 4) it.disable_recursion_pending();
        if (it->is_directory(e) || it->path().extension() != mark) continue;
        const std::u8string u = it->path().u8string();
        const std::string path(u.begin(), u.end() - static_cast<std::ptrdiff_t>(mark.size()));
        HalfFile::Wants h;
        uint64_t written = 0;
        if (wants(path) || !HalfFile::read_wants(path, h, written)) continue;
        Wanted w;
        w.id = h.id.empty() ? "half" : h.id;
        w.title = h.title.empty() ? h.name : h.title;
        WantedFile f;
        f.urls = h.urls, f.folder = disk::parent(path), f.name = path.substr(f.folder.size() + (f.folder.back() == '/' || f.folder.back() == '\\' ? 0 : 1));
        f.from = h.from, f.bytes = h.bytes, f.sha256 = h.sha256, f.git_id = h.git_id, f.role = h.role;
        if (!safe_name(f.name)) continue;
        w.files.push_back(std::move(f));
        found.push_back(std::move(w));
    }
    return found;
}

bool Downloads::remove_half(const std::string& path) {
    HalfFile::Wants h;
    uint64_t written = 0;
    disk::Error e;
    return !wants(path) && HalfFile::read_wants(path, h, written) && HalfFile::discard(path, e);
}

}  // namespace bfuzed
