#pragma once
// What the files of the library (server/library.hpp) share among themselves. Nobody else includes this.
//
//   library_look.cpp      looks through one folder; knows nothing of the others
//   library_picture.cpp   makes the picture out of what was seen and what the user chose; touches no drive
//   library.cpp           the places, when a folder is looked at, what is told
//   library_files.cpp     deletes, moves and checks files, shows folders
//   library_words.cpp     every sentence
//   library_json.cpp      the forms for the page
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "chat_format.hpp"
#include "platform/file_facts.hpp"
#include "platform/folder_watch.hpp"
#include "server/backup.hpp"
#include "server/library.hpp"

namespace bfuzed::shelf {
using Clock = std::chrono::steady_clock;
using files::Trouble;

// ---------------------------------------------------------------------------------------------------------------------
// One folder (library_look.cpp)
// ---------------------------------------------------------------------------------------------------------------------

struct Remembered {                                           // what was read once holds as long as the file has this size and time
    uint64_t bytes = 0, time = 0;
    FileHead head;
    uint64_t damaged = 0;                                     // bytes, when a check has found it out,
    std::vector<Stretch> wrong;                               // and where; empty: nobody can say
    Weights weights;                                          // only of a level that the catalogue does not have
};
using Memory = std::map<std::string, Remembered>;             // by path

struct SeenFile {                                             // a file of a model that the catalogue knows
    std::string path;
    FileHead head;
    FileState state = FileState::Here;                        // Here, Copying, Incomplete, Damaged, NoRight
    uint64_t bytes = 0;                                       // that it has now
    uint64_t have = 0, damaged = 0;
    files::DataId data;
    uint32_t names = 1;
    bool behind_link = false, read_only = false;
    Weights weights;                                          // only of a level that the catalogue does not have
    uint64_t whole() const { return head.bytes ? head.bytes : bytes; }
};

struct Look {                                                 // what is asked for
    std::string folder;
    bool deep = true;
    double patience = 5.0;                                    // seconds
    std::shared_ptr<const Catalog> catalog;
    std::shared_ptr<const Memory> memory;
    std::string mark;                                         // mark_of() the drive on which something was found in this folder last; empty: not known
    std::vector<std::string> wanted;                          // files that were chosen in this folder: looked at whatever they are called; when one is not there, the same path is tried on the other drives
};

struct Looked {                                               // and the answer
    Trouble trouble = Trouble::None;                          // of the folder itself: then nothing else is told
    std::string words;                                        // of the system
    std::string instead, at;                                  // Away although the path leads somewhere: why ("E: is another drive now."), and the name of the drive that is missing
    bool stopped = false;                                     // too much to look through
    std::vector<SeenFile> files;
    std::vector<OtherFile> others;
    std::set<std::string> open;                               // files that cannot be told yet: too short, or somebody holds them
    std::vector<std::string> links;                           // folders behind links, looked through as well
    std::map<std::string, std::string> elsewhere;             // a wanted file that is not there, and where it lies instead
    Memory learned;
    files::Drive drive;
    double seconds = 0.0;
    bool copying() const;
};
Looked look_through(const Look& look, const std::atomic<bool>& stop);
// What tells a drive from another one at the same place. On Windows a letter goes to whichever drive comes: the number of the volume. On Linux the folder in which a drive is mounted stays, and is empty, while the drive is
// away: where it is mounted.
std::string mark_of(const files::Drive& d);
bool is_away(const std::string& mark, const files::Drive& now);                             // the drive with this mark is not where the path to it leads now
bool is_away(const std::string& mark, const std::string& path);                             // asks the drive
std::string missing_name(const std::string& mark, const std::string& path);                 // of that drive, for people: "E:", "/mnt/nas"
// One file that somebody names, by what it holds, whatever it is called. Waits for its drive as long as `look` has patience, and a little. `stop`: null: nobody ends it. Refused: it is not there, or no whole file of a model.
Refusal look_at(const std::string& path, Look look, std::shared_ptr<const std::atomic<bool>> stop, SeenFile& out);

// ---------------------------------------------------------------------------------------------------------------------
// The picture (library_picture.cpp)
// ---------------------------------------------------------------------------------------------------------------------

struct Choice {                                               // of the user, or named on the command line
    std::string family, role;
    uint32_t level = 0;                                       // of the model file
    std::string path;
    uint64_t bytes = 0;                                       // when it was chosen; for its row while the drive is away
    bool given = false;                                       // on the command line: for this run, not saved
};

struct Places {                                               // places.json
    std::string models;                                       // the models folder; empty: the program's own one
    std::vector<std::string> folders;                         // the other ones
    std::vector<Choice> chosen;
    std::vector<std::string> hidden;                          // files in one of the folders that the user has taken off the list
};

struct Shelf {                                                // a folder as it was found last
    enum Kind { Beside, Models, Other, Program } kind = Other;                              // Beside: only because a file in it was chosen
    std::string path;
    bool fixed = false, watched = false;
    FolderState state = FolderState::Looking;
    std::shared_ptr<const Looked> seen;                       // null: never yet
};

struct Scene {
    std::shared_ptr<const Catalog> catalog;                   // complete: every model that this program runs is in it
    const Places* places = nullptr;
    std::vector<Choice> given;
    std::vector<const Shelf*> shelves;                        // in the order of the search
    std::map<std::string, double> speeds;                     // of drives that somebody has measured, by drive_root: bytes a second
    double looked = 0.0;
};
std::shared_ptr<Picture> paint(const Scene& scene);

std::shared_ptr<const Catalog> complete(std::shared_ptr<const Catalog> catalog);           // with the models that this program runs and the catalogue does not have
uint32_t level_number(const CatalogLevel& l);
std::string level_id(const std::string& family, const std::string& level);                  // "qwen4-35b/BFuzed6.59"
bool split_id(const std::string& id, std::string& family, std::string& level);

// ---------------------------------------------------------------------------------------------------------------------
// Words (library_words.cpp)
// ---------------------------------------------------------------------------------------------------------------------

std::string size_words(uint64_t bytes);                       // "41.0 GB", "4.8 MB"
std::string part_words(uint64_t have, uint64_t bytes);        // "12.1 of 30.5 GB"
std::string title_of(const Catalog& c, const FileHead& h);    // "Qwen 4 35B BFuzed6.59", "PLE of Qwen 4 35B"
std::string title_of(const Catalog& c, const std::string& family, const std::string& role, uint32_t level);
std::string role_title(const CatalogFamily* f, const std::string& role);                    // "PLE", "DFlash2 draft model"
std::string drive_name(const std::string& path);              // "E:", "\\nas\ai", "/media/x"

std::string file_text(const FileInfo& f, const std::string& instead);                       // `instead`: Looked::instead of its folder
std::string chosen_text(FileState s, const std::string& path, const std::string& other, const std::string& instead);     // `other`: what lies there now
std::string level_text(const LevelInfo& l);
std::string model_text(const ModelInfo& m);
std::string folder_text(const FolderInfo& f, const std::vector<std::string>& parts, int hidden);
std::string other_text(const std::string& reason, const std::string& format, const std::string& needs);
std::string list_words(const std::vector<std::string>& what); // "a, b and c"
std::string added_text(const LevelInfo& l);                   // "Qwen 4 35B BFuzed6.59 is complete."
std::string slow_text(const std::string& path, double bytes_per_second);                    // empty: fast enough
std::string job_text(const JobStatus& j, const std::string& more);                          // `more`: what the state alone does not say
Refusal refusal(const char* reason, const std::string& what = {}, const std::string& more = {});
Refusal refusal(Trouble t, const std::string& path, const std::string& words = {});         // `words`: those of the system, when it was another thread that heard them

}  // namespace bfuzed::shelf

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------
// The library itself (library.cpp, library_files.cpp)
// ---------------------------------------------------------------------------------------------------------------------

struct Library::Impl : std::enable_shared_from_this<Library::Impl> {
    using Clock = shelf::Clock;
    using When = Clock::time_point;

    struct Folder {                                           // of the list, or that of a chosen file
        shelf::Shelf shelf;
        bool deep = true;
        std::optional<When> due;                              // it is to be looked at then
        bool looking = false, again = false, late = false;    // a look is under way; another one is wanted after it; it takes so long that nobody waits for it any more
        bool at_once = false;                                 // the next one, because somebody waits for its answer
        std::vector<std::string> hush;                        // what the next look finds new or gone below these paths was asked for: nobody has to be told
        When began{}, ended{};
        double took = 0.0;                                    // seconds, the last one
        uint64_t round = 0, looks = 0;                        // begun, ended
        int tries = 0;                                        // looks that were made only because a file is nearly there, or a drive has just come
        std::vector<std::string> links;                       // watched as well
    };

    struct Job {                                              // library_files.cpp
        struct File {
            std::string from, to;
            shelf::Choice what;                               // which part of which model it is
            uint64_t bytes = 0, time = 0;                     // of the file as it was when it began
            uint64_t done = 0;                                // that lie safely in <to>.moving
            std::vector<uint32_t> sums;                       // of every piece that was copied
            bool moved = false;
            std::string from_mark, to_mark;                   // of the drives: nothing is made where one of them is mounted otherwise
        };
        JobStatus status;
        std::vector<File> files;
        std::string more;
        uint64_t before = 0;                                  // bytes of the files that are done
        std::atomic<bool> cancelled{false};
        Clock::time_point since{};                            // for the speed: from then on, and
        uint64_t since_done = 0;                              // what was done at that moment
    };

    const LibraryOptions opt;
    const std::function<void(const LibraryEvent&)> heard;
    std::atomic<bool> stop{false};                            // whoever looks through a folder ends

    mutable std::mutex mu;                                    // everything below; never held while a drive is asked, the watch is spoken to or somebody is told
    std::condition_variable news;
    std::shared_ptr<const Catalog> catalog;
    shelf::Places places;
    Json places_file;                                         // as it was read: what this version does not know stays in it
    std::vector<shelf::Choice> given;                         // of the command line
    std::shared_ptr<const shelf::Memory> memory = std::make_shared<shelf::Memory>();
    bool memory_changed = false, saving = false;
    std::vector<std::unique_ptr<Folder>> folders;             // in the order of the search
    std::vector<std::string> unwatch;
    std::shared_ptr<const Picture> picture = std::make_shared<Picture>();
    std::string told;                                         // the picture as text: only another one is news
    bool dirty = false;                                       // something was seen that is not in the picture yet
    bool silent = false;                                      // the same for all of the next picture,
    std::set<std::string> silent_paths;                       // or for these files and folders in it
    std::map<std::string, std::string> marks;                 // of the drives, by folder: Look::mark
    std::map<std::string, std::pair<LibraryEvent, When>> going;                             // files that are not there any more, by title: told when they have not turned up elsewhere a moment later
    std::deque<LibraryEvent> events;
    bool started = false, stopping = false, attending = false;
    int threads = 0;                                          // that look at folders
    double looked = 0.0;
    When grown{};                                             // when files on their way were measured last
    std::shared_ptr<FolderWatch> watch;

    struct Checked { uint64_t bytes = 0, time = 0, damaged = 0; std::vector<Stretch> wrong; };
    std::map<std::string, Checked> checked;                   // by path: what a check has found; a look that began before knows nothing of it
    std::string engine;                                       // the level that an engine has in its hands,
    std::vector<std::string> in_use;                          // and its files, as they were given to it
    std::map<std::string, std::vector<std::string>> handed;   // the files that were given for each level, last
    std::deque<std::shared_ptr<Job>> jobs;                    // in their order; those that have ended stay until somebody takes them off
    std::map<std::string, std::string> leftovers;             // old files of moves that are done, with the marks of their drives; the engine still used them
    bool working = false, held = false;
    uint64_t job_number = 0;
    std::map<std::string, double> speeds;
    std::unique_ptr<BackupPart> backup;

    Impl(LibraryOptions o, std::function<void(const LibraryEvent&)> h);

    // library.cpp. Those marked with * want mu to be held
    void load_places(std::string& note);
    bool save_places(std::string& err);                       // *
    void load_memory();
    void save_memory();
    void arrange();                                           // * the folders that follow from the places
    Folder* find(const std::string& path, bool deep);         // *
    std::vector<const shelf::Choice*> choices() const;        // * those of the command line first
    void begin_look(Folder& f);                               // *
    void seen(const std::string& path, bool deep, uint64_t round, bool watched, shelf::Looked r);
    void take(Folder& f, bool watched, shelf::Looked r);      // *
    void on_news(const FolderNews& n);
    void wake();                                              // * there is something to do
    void attend();                                            // does it, and ends when nothing is left
    void repaint();                                           // *
    void settle_given();                                      // * which model the files of the command line belong to
    uint64_t ask(Folder& f, const std::string& path);         // * look at it now, because of this path; the answer is there when Folder::looks has come so far
    bool holds(const Folder& f, const std::string& path) const { return f.deep ? files::inside(path, f.shelf.path) : files::same_path(files::folder_of(path), f.shelf.path); }
    void ask_all(const std::string& path);                    // * all folders in which it lies
    struct Answer { std::string folder; bool deep; uint64_t looks; };
    bool wait_for(std::unique_lock<std::mutex>& lock, const std::vector<Answer>& all, double seconds);                   // * those that are late are not waited for
    bool wait_for_looks(std::unique_lock<std::mutex>& lock, double seconds, const std::function<bool()>& done);              // *
    void rearranged(std::unique_lock<std::mutex>& lock);      // * the places were changed by the user: the picture shows it when this returns
    void put_choice(shelf::Choice c);                         // *
    Added answer(const std::string& path, bool folder) const; // * what lies there, in the picture as it is
    std::string models_folder() const;                        // *

    // library_files.cpp
    struct Known { std::string path, title, role, root; uint64_t bytes = 0, time = 0; uint32_t names = 1; bool read_only = false, link = false; files::DataId data; shelf::Choice what; };
    bool known(const std::string& path, Known& k) const;      // * a file that lies in one of the folders
    std::vector<std::string> texts_of(const std::string& family) const;                     // * licences and the like that came with the first level
    DeletePlan plan(const std::vector<std::string>& paths, std::vector<Known>* all) const;
    LibraryOptions::Use use(const std::string& path) const;
    void work();                                              // the jobs, one after the other; ends when there is none
    void start_work();                                        // *
    void move_now(Job& j);
    bool waits_for_drive(Job& j, const Job::File& f);         // one of its drives is not connected, and the job waits for it now
    bool copy(Job& j, Job::File& f);                          // false: the job has another state now, or is over
    void switch_over(Job& j, Job::File& f);
    void verify_now(Job& j);
    void set(Job& j, JobState s, const std::string& reason = {}, const std::string& more = {});                           // and tells it
    void progress(Job& j, uint64_t done);
    bool go_on(Job& j);                                       // waits while the engine reads; false: it is to end
    void again(const char* reason);                           // * jobs that wait for this are tried once more
    void sweep();                                             // the leftovers that nobody uses any more
    void load_moves();
    void save_moves();
};

// Runs `f` on a thread of its own and waits so many seconds for it. False: it has not come back; it goes on by itself, so it must hold everything it needs.
template <class T>
bool within(double seconds, std::function<T()> f, T& out) {
    struct Shared { std::mutex mu; std::condition_variable cv; std::optional<T> r; };
    const auto s = std::make_shared<Shared>();
    std::thread([s, f = std::move(f)] {
        T r = f();
        const std::lock_guard<std::mutex> lock(s->mu);
        s->r = std::move(r);
        s->cv.notify_all();
    }).detach();
    std::unique_lock<std::mutex> lock(s->mu);
    if (!s->cv.wait_for(lock, std::chrono::duration<double>(seconds), [&] { return s->r.has_value(); })) return false;
    out = std::move(*s->r);
    return true;
}

}  // namespace bfuzed
