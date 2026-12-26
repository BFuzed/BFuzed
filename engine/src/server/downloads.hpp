#pragma once
// Fetches files: those a model consists of, and those of a new version of the program. A download is one thing that somebody asked for; it has one or several files. A file that several downloads want is
// fetched once.
//
// While a file is on its way it lies beside its place as `<name>.part`, at its full size from its first bytes on, and `<name>.part.record` tells how far it has come. It is written from its first byte to its last, in
// order, whatever number of connections bring it: so the record is one number, the drive writes every byte once, and the SHA-256 grows with it. The record is written after the data is on the drive. What a
// crash, a power cut or a computer that goes to sleep can cost is what was under way at that moment.
// At the end the file is read back from the drive and compared with what came in; what came in is compared with the SHA-256 that was announced. Only then it gets its name. A file that has its name is never
// written into: a repair makes a new file from its healthy parts, which then takes its place.
//
// Without a download that runs or waits there is no thread, no timer and no open file.
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "platform/https.hpp"

namespace bfuzed {
// ---- what is asked for ----

struct WantedFile {
    std::vector<std::string> urls;                            // where its bytes are: the first that has them is taken. An address that names a version (a commit) cannot change under a download
    std::string folder;                                       // made when it is not there
    std::string name;                                         // in that folder; may hold folders of its own ("web/index.html"), never one that leads out (safe_name)
    uint64_t from = 0;                                        // above 0: only a piece of the remote file is wanted, the bytes [from, from + bytes); `bytes` and the checksum are those of the piece
    uint64_t bytes = 0;                                       // as announced; not a byte more is taken
    std::string sha256;                                       // of the whole file, 64 hexadecimal digits; or, for small files that the hub keeps in Git,
    std::string git_id;                                       // the 40 digits of the Git object. One of the two has to be there
    std::string role;                                         // for the caller: "ple", "model", "drafter", ...
    std::string title;                                        // for people: "PLE"
    bool replace = false;                                     // a file of this name with other content gives way when the new one is complete; else it is in the way
    bool optional = false;                                    // the download goes on without it when the server does not give it out
    std::vector<std::pair<uint64_t, uint64_t>> damaged;       // Wanted::repair: {place, bytes} of what is known to be wrong in the file that is there; empty: not known
};

struct Wanted {
    std::string id;                                           // names the download everywhere: "qwen4-35b/BFuzed6.59"; letters, digits, '.', '-', '_', '/'
    std::string title;                                        // for people: "BFuzed6.59"
    std::vector<WantedFile> files;                            // in the order in which they are wanted: shared ones first
    std::string note;                                         // the caller's own, given back as it is
    bool repair = false;                                      // the files are there, damaged or too short: what is healthy is taken from them, the rest is fetched
};

// ---- how it is ----

// Who has to do something: nobody (Queued, Running, Checking, Waiting: it goes on by itself), or the user (Paused, Failed).
enum class DownloadState {
    Queued,                                                   // others are first
    Running,                                                  // it comes in
    Checking,                                                 // it is compared: the end of a file, a file that is there already
    Waiting,                                                  // something from outside stops it (`reason`)
    Paused,                                                   // by the user
    Done,
    Failed,                                                   // `reason` says why
};

enum class DownloadReason {
    None,
    // Waiting
    Offline,                                                  // no connection to the server
    Server,                                                   // the server has trouble of its own (HTTP 5xx, it breaks off again and again)
    Limit,                                                    // the server asks for a break (HTTP 429, 503 with a time)
    Certificate,                                              // the server could not prove who it is
    Proxy,                                                    // the proxy does not let it through
    Shared,                                                   // all that is missing is being fetched by another download
    Loading,                                                  // a model is being read from the same drive
    Held,                                                     // something that has the right of way: a game (hold)
    Full,                                                     // no room on the drive: `missing` bytes
    DriveGone,                                                // the drive or the folder is not there
    InUse,                                                    // the file that is to be replaced, or the half one, is held by a program
    // Failed
    Damaged,                                                  // came in wrong again and again: the drive or the RAM of this computer
    DamagedThere,                                             // came in the same way twice, and wrong: the copy on the server
    Changed,                                                  // the server has another file now
    Gone,                                                     // the server does not have it any more (HTTP 404, 410)
    Refused,                                                  // the server does not give it (HTTP 401, 403)
    Address,                                                  // not https, or a host that is not one of ours
    NoLibrary,                                                // Linux without libcurl
    NoRight,                                                  // the folder may not be written
    TooLarge,                                                 // for the file system (FAT32: 4 GB)
    Name,                                                     // a name or a path that this system does not take
    Exists,                                                   // another file has the name
    System,                                                   // anything else; `detail` has the system's words
};

// Whether something of ours is to blame, the program or what it fetches; else it is the connection, the drive or a folder of the user, and he can do something about it.
bool is_fault(DownloadReason r);

const char* word(DownloadState s);                            // "queued", "running", "checking", "waiting", "paused", "done", "failed"
const char* word(DownloadReason r);                           // "", "offline", "server", "limit", "certificate", "proxy", "shared", "loading", "held", "full", "drive_gone", "in_use", "damaged", "damaged_there", ...

struct FileStatus {
    std::string name, title, path, role;
    DownloadState state = DownloadState::Queued;
    uint64_t bytes = 0, done = 0;
    std::string by;                                           // the download that fetches it, when it is another one
};

struct DownloadStatus {
    std::string id, title, note;
    DownloadState state = DownloadState::Queued;
    DownloadReason reason = DownloadReason::None;
    std::string text;                                         // the state in a sentence for the user, reason included
    std::string detail;                                       // the words of the system or of the server, for the log and for whoever looks closer
    uint64_t bytes = 0, done = 0;                             // of its files, without those that another download fetches. `done` is safe on the drive: it goes back only when a damaged part comes again
    double speed = 0.0;                                       // bytes a second, calm
    std::optional<double> left;                               // seconds; empty: not known (yet)
    double checked = 0.0;                                     // Checking: how far, 0 to 1
    std::optional<double> retry;                              // Waiting: seconds until it tries again by itself
    uint64_t missing = 0;                                     // Full: bytes
    std::string drive;                                        // it writes to: "D:", "/home"
    int file = -1;                                            // the one it is busy with
    std::vector<FileStatus> files;
    double added = 0.0, ended = 0.0;                          // seconds since 1970; 0: not yet
};

// ---- before it begins ----

struct DownloadProblem {
    DownloadReason reason = DownloadReason::None;
    std::string text;                                         // a sentence for the user
    std::string detail;
    int file = -1;                                            // which of the files
};

struct DownloadPlan {
    struct File {
        std::string name, path, role;
        uint64_t bytes = 0, have = 0;                         // `have`: of a half one that is there
        bool there = false;                                   // a file of this name and size is there: it is compared, not fetched
        std::string by;                                       // the download that fetches it already
    };
    struct Drive {
        std::string root;                                     // "D:\", "/home"
        std::string system;                                   // "NTFS", "ext4"
        bool network = false;
        uint64_t total = 0, free = 0;
        uint64_t promised = 0;                                // to downloads that run or wait and have not taken their room yet
        uint64_t needs = 0;                                   // for this one
        int64_t after = 0;                                    // what is left then; negative: so much is missing
    };
    std::vector<File> files;
    std::vector<Drive> drives;
    uint64_t bytes = 0, to_fetch = 0;                         // of all files; what still has to come over the line for this download
    bool metered = false;                                     // the system says that this connection costs by the byte
    std::vector<DownloadProblem> problems;                    // with one of these it does not begin
    std::vector<DownloadProblem> notes;                       // worth a word: little room left on the drive
};

// ---- the downloads ----

struct DownloadOptions {
    std::string dir;                                          // where the list of the downloads is kept (downloads.json), and what is known of finished files (sums/)
    std::vector<https::Host> hosts = https::Sources{}.hosts;  // who may be asked, and where they may lead
    std::string agent;                                        // User-Agent; the same for everybody: product and version
    int files = 3;                                            // at once; the others wait in order
    int connections = 12;                                     // together
    int connections_file = 8;                                 // of one file
    uint64_t limit = 0;                                       // bytes a second for all together; 0: none
};

struct DownloadEvent {
    enum Kind {
        Changed,                                              // of `id`: its state or reason, or it came, or it went. Never for mere progress
        FileDone,                                             // `path` is complete and has its name
        Done,                                                 // all files of `id` are there
        Failed,
    } kind = Changed;
    std::string id, path;
};

class Downloads {
public:
    // `heard`: told of what happens, on a thread of the downloads and one at a time, no lock held: it may call back, but it should be quick.
    Downloads(DownloadOptions opt, std::function<void(const DownloadEvent&)> heard);
    ~Downloads();                                             // stop()
    Downloads(const Downloads&) = delete;
    Downloads& operator=(const Downloads&) = delete;

    void start();                                             // what was under way when the program ended goes on; what was paused stays paused
    void stop();                                              // ends every connection within a moment; everything is kept for the next start

    // What it would take, and what is in the way. Looks at the drives, asks nobody outside.
    DownloadPlan plan(const Wanted& w) const;
    // False with the first problem of the plan. An id that is there already with the same files: that download goes on (as resume does); with other files: this one takes its place.
    // `paused`: it is on the list and waits for the user.
    bool add(const Wanted& w, DownloadProblem& why, bool paused = false);
    bool pause(const std::string& id);
    bool resume(const std::string& id);                       // Paused, Failed: again; Waiting: tries at once
    // "Start now": the youngest one that runs goes back into the queue when all places are taken. `alone`: all others wait until this one is done, so that it has the whole line.
    bool first(const std::string& id, bool alone = false);
    bool set_note(const std::string& id, const std::string& note);
    // Its half files are deleted, except those that another download wants; what is complete stays. One that is done only leaves the list.
    bool discard(const std::string& id);
    void pause_all();
    void resume_all();

    void set_limit(uint64_t bytes_per_second);                // 0: none
    uint64_t limit() const;
    void set_files(int at_once);                              // DownloadOptions::files
    // `path`, a file of a model, is being read: downloads to its drive hold still until it is told that this is over.
    void drive_busy(const std::string& path, bool busy);
    void hold(bool on);                                       // all of them hold still, for something that has the right of way; what is paused by hand stays paused afterwards

    std::vector<DownloadStatus> status() const;               // in the order of the queue; made when asked, nothing runs for it
    std::optional<DownloadStatus> status(const std::string& id) const;
    bool active() const;                                      // one runs, or goes on by itself: the computer should stay awake
    bool wants(const std::string& path) const;                // one that is not done has to do with this file

    // Half files in `folder` that belong to no download of the list (a folder that was brought from elsewhere, a lost list): as downloads that can be added, or thrown away with remove_half().
    std::vector<Wanted> left_behind(const std::string& folder) const;
    bool remove_half(const std::string& path);                // of the file `path`, when no download of the list wants it
    static std::string size_text(uint64_t bytes);             // "41.0 GB", "48 MB": files and drives are counted in powers of ten

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Whether a name from outside may become a file below a folder: no way out, no device, no stream, nothing that Windows would change, on either system.
bool safe_name(std::string_view name);
// The command with which a person fetches the file without this program, in the terminal of this system.
std::string by_hand(const WantedFile& w);

}  // namespace bfuzed
