#pragma once
// The versions of the program in its folder (util/folders.hpp). Each one lies complete in Program/<version>/; the one whose programs lie at the top is the one that runs. Here another one takes that place, and the
// earlier one gets it back. The new version was fetched, checked and put together before (server/updates.hpp); nothing here asks the internet, and nothing here touches the user's files.
//
// What makes a change safe:
//   * Every file at the top has a second name in Program/<version>/top/. A program that runs can then be replaced, on Windows, too, and each file changes in one step: at no moment one is missing or half.
//   * Program/update.json says how far a change has come. Whichever program starts next, the old or the new one, finishes it or takes it back: a power cut at any point costs nothing.
//   * The new version counts its attempts to start, and takes itself back when it does not come up.
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace bfuzed {
struct VersionChange {
    enum Step {
        None,
        Fetching,                                             // it comes in: Program/<to>.new
        Ready,                                                // it lies complete in Program/<to>
        Changing,                                             // the files at the top are being changed
        Trying,                                               // they are changed; the new version has not said yet that it runs
        Returning,                                            // the files at the top are being changed back
        Back,                                                 // it did not come up: the files at the top are those of `from` again, `why` tells the user
        Refused,                                              // the files at the top could not be changed: they are those of `from`, `why` tells the user
    } step = None;
    std::string from, to;
    std::string package;                                      // Fetching: the file of the release that it comes out of; "": it is not fetched
    bool at_start = false;                                    // Ready: the user wants it at the next start
    int tries = 0;                                            // Trying: so often it was started
    std::string why;
};

class Versions {
public:
    // `root`: BFuzed/; `own`: the version of the program that asks.
    Versions(std::string root, std::string own);

    VersionChange change() const;                             // as Program/update.json has it now
    bool note(const VersionChange& c, std::string& err);      // on the drive when it returns; None: there is nothing to note any more

    // Program/<version> is there with everything that its list (package.json) names. `deep`: the contents are compared, too. False with `err`: what is wrong first.
    bool complete(const std::string& version, bool deep, std::string& err) const;
    // The version to go back to: the one that ran before this one, when it is still complete. "": there is none.
    std::string previous() const;
    // The files of the own version, by their SHA-256: where each one lies. Read::No: as its list has them, a quick look. Otherwise only those that are still as they came: one that somebody has edited or that the drive
    // has spoiled is not among them, so that it is fetched again. Read::Once: each file is read when that has not been done, or when its size or its time is another one since; Read::Anew: all of them.
    enum class Read { No, Once, Anew };
    std::map<std::string, std::string> contents(Read read) const;

    // Puts the files of `to` at the top, `from` being what lies there now: all of them or none. Afterwards the change is noted as Trying, and the program at the top has to be started.
    bool put_in_place(const std::string& to, std::string& err);
    // Puts those of `from` back at the top: the new version did not come up, for the reason `why`. The change is noted as Back.
    bool put_back(const std::string& why, std::string& err);

    // The first thing that a server does. Finishes or takes back what a change has left behind. StartAgain: the program at the top is another one now, and has to be started in place of this one.
    enum class Start { GoOn, StartAgain };
    Start at_start();
    // The new version listens: the change is done, and the version before is the one to go back to. True when this was the end of a change.
    bool came_up();

    // Files of the page that somebody has changed or added in Program/<version>/web, copied to `folder` with their folders. How many.
    int keep_edited(const std::string& version, const std::string& folder) const;
    // Versions that nobody needs any more go: all but the own one, the previous one and the one that a change is about. One that still runs somewhere stays. What was changed by hand in them is put into
    // `edited`/<version>/ first. Files that the program did not bring are never deleted. How many went.
    int clear_away(const std::string& edited) const;

    std::string folder(const std::string& version) const;     // Program/<version>

private:
    struct Listed { std::string sha256, path; };              // the path begins at the root, with '/'
    static std::vector<Listed> list_in(const std::string& folder);
    std::vector<Listed> list(const std::string& version) const;
    std::vector<std::string> top_files(const std::string& version) const;      // names at the top that belong to it
    bool swap(const std::string& from, const std::string& to, std::string& err);
    bool give_back(VersionChange c, const std::string& why, std::string& err);

    std::string root_, own_;

    struct Seen { uint64_t bytes = 0; int64_t time = 0; std::string sha256; };
    mutable std::mutex mu_;
    mutable std::map<std::string, Seen> seen_;                // contents(): by the path in the list
};

// The SHA-256 of a file on the drive; "" when it cannot be read.
std::string sha256_of(const std::string& path);

}  // namespace bfuzed
