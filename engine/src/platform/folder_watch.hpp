#pragma once
// The system tells when something changes in a folder, and when a drive comes or goes. Nobody asks again and again: between two changes no code of ours runs. Windows: ReadDirectoryChangesW and the
// notifications of the device manager, on threads of the system's own pool. Linux: inotify and the table of the mounts, with one thread that sleeps until there is something.
//
// A folder that is watched can be renamed and deleted, and its drive can be taken out ("Safely remove"), as if nobody watched it. (On Windows the folders above it cannot be renamed meanwhile.)
#include <functional>
#include <memory>
#include <string>

namespace bfuzed {
struct FolderNews {
    enum Kind {
        Names,                                                // `path` (a file or a folder below `folder`) came, went or has another name; empty: so much at once that the system did not say what
        Content,                                              // `path` was written
        Lost,                                                 // `folder` is not watched any more: it is gone, or its drive goes
        Drives,                                               // a drive has come or gone
    } kind = Names;
    std::string folder, path;
};

class FolderWatch {
public:
    // `heard`: on a thread of the system, one at a time, no lock held. It has to be quick, and it must not end the watch itself.
    explicit FolderWatch(std::function<void(const FolderNews&)> heard);
    ~FolderWatch();                                           // when it returns nothing is heard any more
    FolderWatch(const FolderWatch&) = delete;
    FolderWatch& operator=(const FolderWatch&) = delete;

    // From now on, `deep`: with everything below it, but not behind links. A folder that is watched already goes on. False: the system will not tell of its changes (it is not there, or lies on another
    // computer). May have to wait for a drive that sleeps.
    bool add(const std::string& folder, bool deep);
    void remove(const std::string& folder);
    bool in_place(const std::string& folder) const;           // it is watched, and still has this name: Windows does not say when the folder itself is renamed. Asks no drive

private:
    struct Impl;
    std::shared_ptr<Impl> p_;
};

}  // namespace bfuzed
