#pragma once
// The model files of this computer: which models and levels there are, which files each of them needs, where these lie, and what is missing.
//
// A file is known by what it holds: its first page says to which model it belongs, which part of it it is, and how long it has to be (server/model_files.hpp). Names and folders do not matter. What was read
// once is remembered by path, size and time, so looking again costs nothing.
//
// Where a file is taken from: the first of these places that has a whole one.
//   1. named on the command line, for this run
//   2. chosen by the user
//   3. the folder of the model file, then the folders of the other files that were chosen for this model
//   4. the models folder
//   5. the other folders, from top to bottom
//   6. the program itself (tokenizers)
// So three files that were chosen and two in the models folder are a whole model. What was chosen stays chosen until the user changes it, also while its drive is away; another copy is used meanwhile, and the
// answer says so.
//
// The system tells when something changes in the folders (platform/folder_watch.hpp). While nothing changes nothing runs: no timer, no thread that wakes up. A drive that sleeps or a computer in the network
// that is gone never holds up the others: every folder is looked through by a thread of its own, which is left behind when it does not come back.
//
// Model files are read, moved and deleted as a whole. Nothing here writes into one or changes its dates, rights or attributes: the same data may have other names.
//
// All paths are UTF-8 with the separators of the system.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "server/catalog.hpp"
#include "server/model_files.hpp"
#include "server/model_fit.hpp"
#include "util/json_out.hpp"

namespace bfuzed {
class BackupPart;                                             // server/backup.hpp

// ---------------------------------------------------------------------------------------------------------------------
// What there is
// ---------------------------------------------------------------------------------------------------------------------

enum class FileState {
    Here,                                                     // whole
    Copying,                                                  // on its way: some program writes it (`have` of `bytes`); it becomes Here by itself
    Incomplete,                                               // a part of it is not there, and nobody writes
    Damaged,                                                  // its head contradicts itself, or a check has found bad bytes (`damaged`)
    Missing,                                                  // in none of the places
    Away,                                                     // its drive is not connected
    NoAnswer,                                                 // its computer in the network does not answer
    NoRight,                                                  // this user may not read it
    Gone,                                                     // chosen: the drive is there, the file is not any more
    Other,                                                    // chosen: something else lies under this path now
};
enum class FoundBy { Nowhere, CommandLine, Chosen, Beside, ModelsFolder, Folder, Program };        // in the order in which the places are asked

const char* word(FileState s);                                // "here", "copying", "incomplete", "damaged", "missing", "away", "no_answer", "no_right", "gone", "other"
const char* word(FoundBy b);                                  // "nowhere", "command_line", "chosen", "beside", "models_folder", "folder", "program"

struct OtherCopy {                                            // the same file once more, with room of its own (a second name of the same data is no copy)
    std::string path, folder;
    uint64_t bytes = 0;
};

struct ChosenPath {                                           // what the user chose, when something else is used at the moment
    std::string path;
    FileState state = FileState::Away;
    std::string text;                                         // "On F:, not connected. The path is kept."
    std::string found;                                        // the same file under another drive letter or in another folder: a proposal
};

// A file that a level needs, as it is now.
struct FileInfo {
    std::string role, title, about, help;                     // "ple", "PLE", "Needed once by every level of this model.", the longer words behind the question mark
    bool needed = true;                                       // false: it runs without
    FileState state = FileState::Missing;
    FoundBy by = FoundBy::Nowhere;
    std::string path;                                         // of the one that is used; empty: there is none
    std::string folder;                                       // the folder of the list it was found in (`Folder`, `ModelsFolder`)
    std::string name;                                         // as the catalogue calls it: under this name it is fetched
    uint64_t bytes = 0;                                       // of the whole file
    uint64_t have = 0;                                        // Copying, Incomplete: so much of it is there
    uint64_t damaged = 0;                                     // Damaged: bytes that a repair has to fetch
    bool newer = false;                                       // the catalogue has a newer one; this one goes on working
    std::string slow;                                         // for a file that is read all the time and lies on a slow drive: "On D: it is read at 180 MB/s. ..."
    std::optional<ChosenPath> chosen;
    std::vector<OtherCopy> copies;
    std::string text;                                         // the state in a few words: "Models folder", "Not found", "Copying, 12.1 of 30.5 GB"
};

enum class LevelState {
    Available,                                                // only in the catalogue
    NeedsUpdate,                                              // this version of the program cannot run it
    Copying, Incomplete, Damaged, Away, NoAnswer, NoRight, Gone,                            // what is so is the model file; Gone: a chosen one that is not there any more, or is another file now
    PartMissing,                                              // the model file is here; one of the others that it needs is not (`missing`)
    Ready,                                                    // everything it needs is here
};
const char* word(LevelState s);                               // "available", "needs_update", "copying", "incomplete", "damaged", "away", "no_answer", "no_right", "gone", "part_missing", "ready"

struct LevelInfo {
    std::string id;                                           // "BFuzed6.59"
    std::string title;                                        // "Qwen 4 35B BFuzed6.59"
    std::string api;                                          // in the API: "qwen4-35b:6.59"
    uint32_t number = 0;                                      // 659; as in the head of the file
    bool lossless = false;
    bool listed = false;                                      // the catalogue knows it
    LevelState state = LevelState::Available;
    std::string text;                                         // for its row: "Downloaded", "PLE missing", "Copying, 12.1 of 30.5 GB"; empty when there is nothing to say
    std::vector<FileInfo> files;                              // the model file first, then the parts, as this level finds them
    std::vector<std::string> missing;                         // roles that it needs and that are not whole
    uint64_t missing_bytes = 0;                               // of these
    Weights weights;                                          // from the catalogue, or from the file
    const FileInfo& model() const { return files.front(); }
    const FileInfo* file(const std::string& role) const;
    bool here() const { return state != LevelState::Available && state != LevelState::NeedsUpdate; }
    bool ready() const { return state == LevelState::Ready; }
};

struct ModelInfo {                                            // a family with everything of it
    std::string id, title;                                    // "qwen4-35b", "Qwen 4 35B"
    std::string api;                                          // in the API: "qwen4-35b"
    std::vector<std::string> names;                           // how else it is called elsewhere: "Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B", its repository
    std::string folder;                                       // the name of its folder in the models folder
    bool runs = true;                                         // with this version of the program
    std::string needs;                                        // else: the version that can
    std::vector<LevelInfo> levels;                            // the closest to the original first
    std::string text;                                         // the line above its files: "Complete.", "1 file is missing: PLE (41.0 GB). Every level needs it."
    uint64_t bytes = 0;                                       // of all its files that are here, the same data counted once
    bool here() const;                                        // something of it lies on this computer
    const LevelInfo* level(const std::string& id) const;      // "BFuzed6.59" or "6.59"
};

struct Picture;
// How somebody types what a title of ours says: "qwen4-35b:6.59" for "Qwen 4 35B BFuzed6.59", "the PLE of qwen4-35b" for "PLE of Qwen 4 35B". Empty: it is no title of a model that is known (the name of a file).
std::string typed(const Picture& p, const std::string& title);
// Every way in which this model is written, in plain letters (names::plain): the official name, the title, the name inside of this program, those of its makers and of the hub.
std::vector<std::string> plain_names(const ModelInfo& m);

struct OtherFile {                                            // lies in one of the folders and cannot be used
    std::string path, name, folder;
    uint64_t bytes = 0;
    std::string reason;                                       // "format", "needs_update", "unknown_model", "damaged", "cloud", "unfinished"
    std::string text;                                         // "Another format. BFuzed runs .bfuzed files."
};

enum class FolderState { Here, Looking, Away, Gone, NoAnswer, NoRight, TooMuch };
const char* word(FolderState s);                              // "here", "looking", "away", "gone", "no_answer", "no_right", "too_much"

struct FolderInfo {
    std::string path;
    bool models = false;                                      // the models folder: downloads go there
    bool fixed = false;                                       // named on the command line for this run: it cannot be changed here
    FolderState state = FolderState::Here;
    std::string text;                                         // "3 levels, PLE", "Not connected. The path is kept."
    std::string instead;                                      // Away although its path leads somewhere: "E: is another drive now.", "/mnt/nas is not mounted."
    int levels = 0, parts = 0;                                // whole files in it
    uint64_t bytes = 0;                                       // of all model files in it
    std::string drive;                                        // "D:", "\\\\NAS\\ai", "/mnt/data"
    std::optional<uint64_t> free;                             // bytes on its drive
    bool watched = false;                                     // the system tells of changes there; else it is looked at when somebody looks
};

struct ChosenFile {                                           // for the list of single files
    std::string path, family, role, level, title;             // "PLE of Qwen 4 35B"
    bool fixed = false;                                       // named on the command line for this run
    FileState state = FileState::Here;
    std::string text;
};

// Everything, at one moment. It never changes: a change makes a new one.
struct Picture {
    uint64_t serial = 0;                                      // counts them
    std::vector<ModelInfo> models;                            // in the order of the catalogue, then those that only lie here
    std::vector<OtherFile> others;
    std::vector<FolderInfo> folders;                          // the models folder first
    std::vector<ChosenFile> chosen;
    int levels = 0;                                           // that are here
    uint64_t bytes = 0;                                       // of all model files that are here
    double looked = 0.0;                                      // when everything was last looked at; seconds since 1970, 0: the first look is under way
    bool copying = false;                                     // a file is on its way: whoever shows how far asks again in a second
    const ModelInfo* model(const std::string& family) const;
    const LevelInfo* level(const std::string& family, const std::string& level) const;
};

// ---------------------------------------------------------------------------------------------------------------------
// What is asked for, and the answers
// ---------------------------------------------------------------------------------------------------------------------

struct Refusal {                                              // why something was not done
    std::string reason;
    std::string text;                                         // a sentence for the user
    explicit operator bool() const { return !reason.empty(); }
};

struct Refreshed {
    std::vector<std::string> came, gone;                      // "Muse Glimmer 1.5 30B BFuzed8.19", "PLE of Qwen 4 35B"
    std::vector<std::string> silent;                          // folders that have not answered yet: their answer comes later, as an event
    std::string text;                                         // "New: ... Gone: ...", "Nothing changed."
};

struct Added {                                                // the answer to "Add from disk"
    Refusal why;                                              // nothing was added
    std::string path;                                         // as it was understood
    bool folder = false;
    std::vector<std::string> listed;                          // folders that are on the list now and were not before: remove_folder() takes them off again
    struct Level {
        std::string family, id, title;
        LevelState state = LevelState::Ready;
        std::vector<FileInfo> files;                          // where each one is
        std::vector<std::string> now;                         // roles that this has brought
        std::string text;                                     // "Qwen 4 35B BFuzed6.59 is complete.", "... is incomplete: 12.1 of 30.5 GB."
    };
    std::vector<Level> levels;                                // that this has to do with, those that can be loaded first
    std::vector<FileInfo> parts;                              // found, and no level is here that needs them
    std::vector<OtherFile> others;
    bool stopped = false;                                     // too much to look through: only what was found until then
    std::string text;                                         // the whole answer in a sentence
};

struct DeletePlan {                                           // what would happen
    struct File { std::string path, title, role; uint64_t bytes = 0; bool outside = false; };                             // outside: not in the models folder
    std::vector<File> files;
    std::string drive;                                        // "D:", of the first one
    uint64_t bytes = 0;                                       // of these files
    uint64_t frees = 0;                                       // less than `bytes` when the data has other names that stay
    bool loaded = false;                                      // the engine uses one of them: it has to be unloaded first
    std::vector<std::string> breaks;                          // levels that do not run any more afterwards
    std::vector<File> spare;                                  // what no level needs any more then
    Refusal why;                                              // it cannot be done
};

struct MovePlan {
    std::vector<DeletePlan::File> files;                      // `path`: where it lies now
    std::string folder;                                       // where they go
    uint64_t bytes = 0;                                       // to copy; 0: the same drive, it takes a moment
    std::optional<double> seconds;                            // about
    uint64_t free = 0;                                        // there, before
    bool loaded = false;                                      // the engine uses one of them: the old one is deleted when it is unloaded
    Refusal why;
};

enum class JobState { Queued, Running, Checking, Waiting, Done, Failed };
struct JobStatus {                                            // work on files that takes its time: a move, a check
    std::string id;
    enum Kind { Move, Verify } kind = Move;
    std::string title;                                        // "PLE of Qwen 4 35B"
    std::string path, to;                                     // the file it is busy with; Move: the folder
    JobState state = JobState::Queued;
    std::string reason;                                       // Waiting: "loading", "in_use", "away", "full"; Failed: as in Refusal
    std::string text;                                         // the state in a sentence
    uint64_t bytes = 0, done = 0;
    double speed = 0.0;                                       // bytes a second
    std::optional<double> left;                               // seconds
    uint64_t damaged = 0;                                     // Verify: bytes that are wrong
    double added = 0.0, ended = 0.0;                          // seconds since 1970
};
const char* word(JobState s);                                 // "queued", "running", "checking", "waiting", "done", "failed"

struct EngineFiles {                                          // what an engine is started with
    Refusal why;                                              // it cannot be started: what is missing
    std::string family, level;
    std::map<std::string, std::string> paths;                 // by role: "model", "ple", "tokenizer", "drafter"
    std::vector<std::string> words;                           // for its command line: --model <path> --ple <path> ...
};

struct Browsed {                                              // a folder, for choosing a file in a browser
    Refusal why;
    std::string path, up;                                     // `up`: the folder above; empty: there is none
    std::string picked;                                       // the path that was asked for is this file in it
    std::vector<std::string> folders;                         // names
    struct File { std::string name; uint64_t bytes = 0; std::string text; bool fits = true; };                            // "PLE of Qwen 4 35B"; fits: it is what is looked for
    std::vector<File> files;                                  // that belong to models
    int others = 0;                                           // files that do not
    struct Drive { std::string path, name; std::optional<uint64_t> free; bool away = false; };                             // free: empty for one that does not answer at once
    std::vector<Drive> drives;                                // of this computer, and those that the user's folders lie on, also when they are away
};

struct LibraryEvent {
    enum Kind {
        Changed,                                              // the picture is another one
        Came,                                                 // a level is whole now that was not here before, or a part of a model
        Gone,
        Job,                                                  // a job has another state (never for mere progress)
    } kind = Changed;
    std::string family, level, role, path;                    // Came, Gone
    std::string text;                                         // "New: Muse Glimmer 1.5 30B BFuzed8.19."
    std::string id;                                           // Job
};

// ---------------------------------------------------------------------------------------------------------------------
// The library
// ---------------------------------------------------------------------------------------------------------------------

struct LibraryOptions {
    std::shared_ptr<const Catalog> catalog;                   // what there can be, and what it consists of. Models that this program runs and that are not in there are known all the same
    std::vector<std::string> own;                             // folders where models are looked for without being told, the first one is the models folder: folders::model_folders()
    std::vector<std::string> program;                         // folders of the program that hold parts of models: folders::part("data/tokenizers")
    std::string places;                                       // the file with the user's places: folders::user_data("places.json")
    std::string memory;                                       // what was seen last: folders::user_data("cache/models.json"). May be deleted at any time
    std::string moves;                                        // moves under way: folders::user_data("moves.json")
    std::function<std::string(const std::string&)> to_saved, from_saved;                                                  // folders::to_saved, folders::from_saved; empty: paths are saved as they are
    std::string models_folder;                                // --models-dir: for this run, in the place of the saved one
    std::map<std::string, std::string> given;                 // --model, --ple, --tokenizer, --model-draft: role and path, for this run
    enum class Use { Free, Engine, Download };
    std::function<Use(const std::string& path)> used;         // who has a file in use, beside the engine of which engine() tells; asked before it is deleted or replaced, no lock is held
    double patience = 5.0;                                    // seconds: so long a folder is looked through, and so long somebody waits for the answer of a drive
};

class Library {
public:
    // `heard`: told of what happens, one event at a time, on a thread of the library, no lock held. It may ask the library, but it should be quick.
    Library(LibraryOptions opt, std::function<void(const LibraryEvent&)> heard);
    ~Library();                                               // stop()
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    void start();                                             // begins the first look and watches from then on. Moves that were interrupted go on
    void stop();                                              // returns within a moment, also when a drive does not answer
    bool wait(double seconds) const;                          // until the first look is done; false: it is not yet

    std::shared_ptr<const Picture> picture() const;           // costs nothing
    void set_catalog(std::shared_ptr<const Catalog> catalog); // there is another one

    Refreshed refresh();                                      // looks at everything again; takes `patience` at the most
    void somebody_looks();                                    // the page was opened: folders of which the system does not tell are looked at again. Returns at once
    void look(const std::string& path);                       // something has changed at this path, as whoever did it knows (a download that is done)

    // ---- places. What they change is saved at once
    Added add(const std::string& path);                       // a folder or a file, as it was typed, pasted or chosen
    // `path` for this part of a model, for the model file: for the level it holds. Only a file of this kind is taken.
    Refusal choose(const std::string& family, const std::string& role, const std::string& path);
    Refusal automatic(const std::string& family, const std::string& role, const std::string& level = {});                 // the choice is forgotten; `level`: for the model file
    Refusal forget(const std::string& path);                  // takes a file off the list: the choice, and wherever it is found in a folder. The file stays; add() or choose() brings it back
    Refusal set_models_folder(const std::string& path);       // where downloads go from now on; the old one becomes one of the other folders
    Refusal remove_folder(const std::string& path);           // from the list; its files stay where they are
    Refusal set_folders(const std::vector<std::string>& paths);                                                           // all other folders, in their order: those that are not named go, those that are new come
    std::string models_folder() const;
    std::string folder_for(const std::string& family) const;  // where a download of this model goes: in the models folder, the folder it has there already or a new one

    // ---- files
    // Everything that would go: a level alone, a part alone (`role`), or all files of the model (`level` and `role` empty).
    DeletePlan plan_delete(const std::string& family, const std::string& level, const std::string& role) const;
    DeletePlan plan_delete(const std::vector<std::string>& paths) const;                                                  // these files: a second copy, a file that cannot be used
    Refusal erase(const std::vector<std::string>& paths);     // for good. Exactly these files, all of them or none
    MovePlan plan_move(const std::vector<std::string>& paths, const std::string& folder) const;
    std::string move(const std::vector<std::string>& paths, const std::string& folder, Refusal& why);                     // the id of the job
    std::string verify(const std::string& path, Refusal& why);                                                            // against the checksums it carries, or those of the catalogue
    std::vector<Stretch> damage(const std::string& path) const;                                                           // what a check found wrong in it: a repair fetches only that. Empty: nothing, or nobody can say where
    std::vector<JobStatus> jobs() const;                      // made when asked
    void cancel(const std::string& id);                       // a move leaves the file where it was; a job that has ended leaves the list
    // There is an engine now, with the files that engine_files() gave for this level; `loads`: it reads them, and jobs stand still until that is over. Empty: there is none, and what waited for one of its files goes on.
    void engine(const std::string& family, const std::string& level, bool loads);
    bool active() const;                                      // a job runs: the computer should stay awake
    void drive_speed(const std::string& path, double bytes_per_second);                                                   // somebody has measured how fast the drive of `path` is read; 0: forget it

    // For choosing a file. Empty path: the drives alone. `ends`: files with these ends ("safetensors") are named as well, whatever they are.
    Browsed browse(const std::string& path, const std::string& family, const std::string& role, const std::vector<std::string>& ends = {}) const;
    Refusal show(const std::string& path) const;              // in the file manager of this computer: a file or a folder that is in the picture

    // ---- the engine
    EngineFiles engine_files(const std::string& family, const std::string& level) const;
    // The levels that a name means, those that can be loaded first: "6.59", "BFuzed6.59", "Qwen 4 35B BFuzed6.59", the name of a file with or without its ending, or a path.
    struct Named { std::string family, level; };
    std::vector<Named> named(const std::string& name) const;

    BackupPart& backup();                                     // the user's places

private:
    struct Impl;
    std::shared_ptr<Impl> p_;
};

// The forms in which the page gets them.
struct Beside {                                               // what stands in the picture although the library does not know it
    std::optional<Room> room;                                 // the memory a model would find: how each level would lie in it, and, with
    std::shared_ptr<const Catalog> catalog;                   // which one suits this computer best
    std::vector<JobStatus> jobs;
    std::function<void(const std::string& id, JsonObject& level)> level;                    // adds what others know of a level ("qwen4-35b/BFuzed6.59"), whether it is here or not
};
struct Advice {
    std::string best;                                         // the level that suits this computer best, whether it is here or not: "BFuzed6.59"; empty: not known
    std::string here;                                         // of those that can be loaded: that one, else the largest that finds room on the cards, else the smallest; empty: there is none
    bool operator==(const Advice&) const = default;
};
Advice advice(const ModelInfo& m, const Beside& more);
std::string to_json(const Picture& p, const Beside& more = {});
std::string to_json(const Refreshed& r);
std::string to_json(const Added& a);
std::string to_json(const DeletePlan& p);
std::string to_json(const MovePlan& p);
std::string to_json(const std::vector<JobStatus>& jobs);
std::string to_json(const Browsed& b);

}  // namespace bfuzed
