#pragma once
// Everything that somebody has set up, in one file that can be read, kept and taken to another computer; and the way back after a change that was too much.
//
// The file (BFuzed-backup-YYYY-MM-DD.json) has a part for each kind of thing: settings, presets, places of files, rules for loading ... Whoever keeps such a thing on the drive gives it and takes it through
// BackupPart; what a part means, whether it fits here and what it would change only its owner knows. Statistics come along when the user wants them, keys only when he asks for them.
//
// Before anything is replaced a restore point is made: the same file, with the keys, in UserData/backups. The newest five stay, the last one before an update in any case, and one of a way back beside them.
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
// One kind of thing in a backup.
class BackupPart {
public:
    struct Change { std::string what, now, then; };           // for the user: "Context length, Qwen 4 35B", "32K", "64K". `now` empty: it is new; `then` empty: it goes
    struct Path { std::string what, path; };                  // "PLE of Qwen 4 35B", "E:\ai\..."
    struct Fit {
        std::string err;                                      // it cannot be used at all, and why
        std::string text;                                     // in short: "3 presets are added, 1 is replaced: Coding." Empty: the number of changes is said
        std::vector<Change> changes;                          // what would be different from now on; empty: everything is so already
        std::vector<Path> missing;                            // files and folders that it names and that are not on this computer. They are kept all the same
        std::vector<std::string> notes;                       // what would be left out or changed, a sentence each: "Two cards are chosen, this computer has one: automatic is used."
    };

    virtual ~BackupPart() = default;
    virtual std::string key() const = 0;                      // its name in the file: "settings"
    virtual std::string title() const = 0;                    // for the user: "Settings"
    virtual int version() const = 0;                          // of the form of its data; goes up when an older program could not read it
    virtual bool by_choice() const { return false; }          // comes along only when it is named: statistics
    virtual bool secret() const { return false; }             // only when it is named and secrets are allowed: keys

    virtual Json give() const = 0;                            // all of it, what is only in memory included. Null: there is nothing
    virtual Fit fit(const Json& data, int version) const = 0; // changes nothing. `version`: of the one who gave it; a newer one is no error as long as the data can be read
    // Puts it in the place of all there is, on the drive and in force, as if the user had set it by hand (what needs a reload waits for it). Null: as on the first day. All or nothing.
    virtual bool take(const Json& data, int version, std::string& err) = 0;
};

struct BackupOptions {
    std::string dir;                                          // of the restore points: UserData/backups
    std::string program, system, computer;                    // "1.1.0", "Windows 11", "STUDY-PC": so that a file says where it comes from
    std::function<std::vector<std::string>()> models;         // the levels that are on this computer: "qwen4-35b/BFuzed6.59". Only named in the file, so that another computer can fetch them
    size_t keep = 5;                                          // restore points
    std::function<double()> now;                              // the clock, seconds since 1970; empty: the computer's
};

// What is in a file, before anything is done with it.
struct BackupLook {
    struct Part {
        std::string key, title;
        bool known = false;                                   // false: this version has no such thing; it is left out
        bool secret = false, by_choice = false;
        BackupPart::Fit fit;
    };
    std::string created;                                      // "2026-12-25T18:40:12+02:00", by the clock of that computer
    double time = 0.0;                                        // the same in seconds since 1970
    std::string program, system, computer;
    std::string reason, text;                                 // of a restore point: "update" | "restore" | "reset" | "back", "Before the update to 1.3". Empty: made by the user
    bool edited = false;                                      // it is not as it was written: somebody has edited it, or it was damaged on its way
    std::vector<std::string> models;
    std::vector<Part> parts;                                  // in the order in which they are restored
};

struct RestorePoint {
    std::string name;                                         // "2026-12-25_18-40-12_update"
    double time = 0.0;
    std::string program, reason, text;
    std::vector<std::string> parts;                           // keys
    uint64_t bytes = 0;
};

class Backup {
public:
    explicit Backup(BackupOptions opt) : opt_(std::move(opt)) {}

    void add(BackupPart& part);                               // at the start, in the order in which they are to be restored: what others build on comes first
    struct Offer { std::string key, title; bool by_choice = false, secret = false, empty = false; uint64_t bytes = 0; };
    std::vector<Offer> offers() const;                        // what a backup can hold now

    // The text of a file. `parts`: these; empty: all but those by choice and the secrets.
    bool make(const std::vector<std::string>& parts, bool secrets, std::string& text, std::string& err) const;
    std::string file_name() const;                            // "BFuzed-backup-YYYY-MM-DD.json"

    bool look(const std::string& text, BackupLook& out, std::string& err) const;               // false: this is no backup, it is cut off, or it is of a newer kind; `err` is for the user
    // These parts (empty: all that are known) take the place of what is there; all of them or none. `point`: the restore point that was made before.
    bool restore(const std::string& text, const std::vector<std::string>& parts, std::string& point, std::string& err);
    // As on the first day: these parts.
    bool reset(const std::vector<std::string>& parts, std::string& point, std::string& err);

    // Before something that is not done here, such as an update. `text`: for the user, "Before the update to 1.3".
    bool make_point(const std::string& reason, const std::string& text, const std::vector<std::string>& parts, std::string& name, std::string& err);
    std::vector<RestorePoint> points() const;                 // newest first
    bool look_at_point(const std::string& name, BackupLook& out, std::string& err) const;
    // To a restore point; this is "Undo", too, because what was there becomes a restore point itself. `parts` as in restore().
    bool back_to(const std::string& name, const std::vector<std::string>& parts, std::string& point, std::string& err);
    bool read_point(const std::string& name, bool secrets, std::string& text, std::string& err) const;                              // as a file to take away

private:
    struct File;
    bool gather(const std::vector<std::string>& keys, bool secrets, File& f, std::string& err) const;
    bool open(const std::string& text, File& f, std::string& err) const;
    bool put(const std::vector<BackupPart*>& parts, const File* from, std::string& err);
    bool keep(const std::string& reason, const std::string& text, const std::vector<std::string>& keys, std::string& name, std::string& err);
    bool swap(const std::string& reason, const std::string& text, const File* from, const std::vector<std::string>& keys, std::string& point, std::string& err);
    std::string point_file(const std::string& name) const;
    std::vector<std::string> point_names() const;             // oldest first
    BackupPart* find(const std::string& key) const;
    double now() const;

    const BackupOptions opt_;
    std::vector<BackupPart*> parts_;
    mutable std::mutex mu_;                                   // one at a time
};

// The answers of the API.
std::string to_json(const BackupLook& look);
std::string to_json(const std::vector<Backup::Offer>& offers, const std::vector<RestorePoint>& points);

}  // namespace bfuzed
