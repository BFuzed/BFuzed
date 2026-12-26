#include "platform/folder_watch.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "platform/file_facts.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#include <cfgmgr32.h>
#include <initguid.h>
#include <ioevent.h>
#pragma comment(lib, "cfgmgr32.lib")
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <unistd.h>
#endif

namespace bfuzed {
#ifdef _WIN32
// ---------------------------------------------------------------------------------------------------------------------

namespace {
DEFINE_GUID(kVolumes, 0x53f5630dL, 0xb6bf, 0x11d0, 0x94, 0xf2, 0x00, 0xa0, 0xc9, 0x1e, 0xfb, 0x8b);        // GUID_DEVINTERFACE_VOLUME

std::string narrow(const wchar_t* w, size_t n) {
    std::string s(static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), s.data(), static_cast<int>(s.size()), nullptr, nullptr);
    return s;
}
std::wstring wide(const std::string& s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}
std::wstring name_for(const std::string& path) { return wide(files::for_system(path)); }

}  // namespace

struct FolderWatch::Impl : std::enable_shared_from_this<FolderWatch::Impl> {
    // One folder. It lives as long as a read of it is under way: the system writes into `buffer`.
    struct Watch {
        std::weak_ptr<Impl> of;
        std::shared_ptr<Watch> self;                          // while a read is under way
        std::string path;
        std::wstring name;                                    // as the system calls the folder, without links
        bool deep = true;
        std::mutex mu;                                        // dir, io
        HANDLE dir = INVALID_HANDLE_VALUE;
        PTP_IO io = nullptr;
        OVERLAPPED ov{};
        HCMNOTIFICATION leaving = nullptr;                    // tells when somebody wants to take out the drive: then the folder has to be let go at once
        std::atomic<bool> over{false};
        uint64_t buffer[2048];                                // 16 KB: what happens between two reads

        bool read() {                                         // asks for the next changes; mu is held
            if (over || dir == INVALID_HANDLE_VALUE) return false;
            ov = {};
            StartThreadpoolIo(io);
            constexpr DWORD kWhat = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE;
            if (ReadDirectoryChangesW(dir, buffer, sizeof buffer, deep, kWhat, nullptr, &ov, nullptr)) return true;
            CancelThreadpoolIo(io);
            return false;
        }
        std::wstring now() const {                            // its name at this moment
            std::wstring w(2048, L'*');
            const DWORD n = dir == INVALID_HANDLE_VALUE ? 0 : GetFinalPathNameByHandleW(dir, w.data(), static_cast<DWORD>(w.size()), VOLUME_NAME_NT);
            return n < w.size() ? w.substr(0, n) : std::wstring();
        }
        void let_go() {                                       // the folder is free when this returns
            over = true;
            const std::lock_guard<std::mutex> lock(mu);
            if (dir != INVALID_HANDLE_VALUE) CancelIoEx(dir, nullptr), CloseHandle(dir);
            dir = INVALID_HANDLE_VALUE;
        }
        ~Watch() {
            if (io) CloseThreadpoolIo(io);
        }
    };

    std::function<void(const FolderNews&)> heard;
    std::mutex mu;                                            // all
    std::vector<std::shared_ptr<Watch>> all;
    std::mutex telling;                                       // one at a time; `quiet`
    bool quiet = false;
    HCMNOTIFICATION drives = nullptr;

    void tell(const FolderNews& n) {
        const std::lock_guard<std::mutex> lock(telling);
        if (!quiet) heard(n);
    }

    static void CALLBACK came(PTP_CALLBACK_INSTANCE, void* context, void*, ULONG error, ULONG_PTR bytes, PTP_IO) {
        const std::shared_ptr<Watch> w = std::move(static_cast<Watch*>(context)->self);                                   // the read is over; it lives until the end of this function, or until the next read is
        const std::shared_ptr<Impl> of = w->of.lock();
        if (!of || w->over) return;
        std::vector<FolderNews> news;
        if (error == ERROR_NOTIFY_ENUM_DIR || (error == ERROR_SUCCESS && !bytes)) {
            news.push_back({FolderNews::Names, w->path, {}});
        } else if (error == ERROR_SUCCESS) {
            for (const uint8_t* p = reinterpret_cast<const uint8_t*>(w->buffer);;) {
                const auto* i = reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(p);
                FolderNews n{i->Action == FILE_ACTION_MODIFIED ? FolderNews::Content : FolderNews::Names, w->path, files::join(w->path, narrow(i->FileName, i->FileNameLength / 2))};
                if (news.empty() || news.back().kind != n.kind || news.back().path != n.path) news.push_back(std::move(n));                      // the same file again and again, while it is written
                if (!i->NextEntryOffset) break;
                p += i->NextEntryOffset;
            }
        }
        bool goes_on = false;
        if (error == ERROR_SUCCESS || error == ERROR_NOTIFY_ENUM_DIR) {                     // the next read first: what happens while somebody listens is not lost
            const std::lock_guard<std::mutex> lock(w->mu);
            w->self = w;
            goes_on = w->read();
            if (!goes_on) w->self.reset();
        }
        for (const FolderNews& n : news) of->tell(n);
        if (!goes_on && !w->over) of->lost(w);
    }

    void lost(const std::shared_ptr<Watch>& w) {
        w->let_go();
        {
            const std::lock_guard<std::mutex> lock(mu);
            std::erase(all, w);
        }
        forget_later(w);
        tell({FolderNews::Lost, w->path, {}});
    }

    // A notification cannot be taken back in its own call: a thread of the pool does it.
    static void forget_later(const std::shared_ptr<Watch>& w) {
        auto* keep = new std::shared_ptr<Watch>(w);
        const auto f = [](PTP_CALLBACK_INSTANCE, void* p) {
            const std::unique_ptr<std::shared_ptr<Watch>> x(static_cast<std::shared_ptr<Watch>*>(p));
            forget(**x);
        };
        if (!TrySubmitThreadpoolCallback(f, keep, nullptr)) delete keep;
    }
    static void forget(Watch& w) {
        HCMNOTIFICATION n = nullptr;
        {
            const std::lock_guard<std::mutex> lock(w.mu);
            std::swap(n, w.leaving);
        }
        if (n) CM_Unregister_Notification(n);
    }

    static DWORD CALLBACK on_leaving(HCMNOTIFICATION, void* context, CM_NOTIFY_ACTION action, PCM_NOTIFY_EVENT_DATA data, DWORD) {
        Watch* const raw = static_cast<Watch*>(context);
        // (a drive that is locked, for a check of the drive or by BitLocker, sends an event of its own)
        const bool locks = action == CM_NOTIFY_ACTION_DEVICECUSTOMEVENT && data && IsEqualGUID(data->u.DeviceHandle.EventGuid, GUID_IO_VOLUME_LOCK);
        if (action != CM_NOTIFY_ACTION_DEVICEQUERYREMOVE && action != CM_NOTIFY_ACTION_DEVICEREMOVEPENDING && action != CM_NOTIFY_ACTION_DEVICEREMOVECOMPLETE && !locks) return ERROR_SUCCESS;
        const std::shared_ptr<Impl> of = raw->of.lock();
        if (!of) return ERROR_SUCCESS;
        std::shared_ptr<Watch> w;
        {
            const std::lock_guard<std::mutex> lock(of->mu);
            for (const auto& x : of->all)
                if (x.get() == raw) w = x;
        }
        if (w) of->lost(w);
        return ERROR_SUCCESS;
    }

    static DWORD CALLBACK on_drives(HCMNOTIFICATION, void* context, CM_NOTIFY_ACTION action, PCM_NOTIFY_EVENT_DATA, DWORD) {
        if (action == CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL || action == CM_NOTIFY_ACTION_DEVICEINTERFACEREMOVAL) static_cast<Impl*>(context)->tell({FolderNews::Drives, {}, {}});
        return ERROR_SUCCESS;
    }

    bool add(const std::string& path, bool deep) {
        {
            const std::lock_guard<std::mutex> lock(mu);
            for (const auto& w : all)
                if (files::same_path(w->path, path) && w->deep == deep) return true;
        }
        remove(path);
        files::Drive d;
        if (files::drive(path, d) != files::Trouble::None || !d.tells) return false;
        const HANDLE dir = CreateFileW(name_for(path).c_str(), FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
        if (dir == INVALID_HANDLE_VALUE) return false;
        const auto w = std::make_shared<Watch>();
        w->of = weak_from_this();
        w->path = path;
        w->deep = deep;
        w->dir = dir;
        w->name = w->now();
        w->io = CreateThreadpoolIo(dir, came, w.get(), nullptr);
        CM_NOTIFY_FILTER f{};
        f.cbSize = sizeof f;
        f.FilterType = CM_NOTIFY_FILTER_TYPE_DEVICEHANDLE;
        f.u.DeviceHandle.hTarget = dir;
        {
            const std::lock_guard<std::mutex> lock(mu);
            all.push_back(w);
        }
        CM_Register_Notification(&f, w.get(), on_leaving, &w->leaving);                     // without it the folder is watched all the same
        bool ok = false;
        if (w->io) {
            const std::lock_guard<std::mutex> lock(w->mu);
            w->self = w;
            ok = w->read();
            if (!ok) w->self.reset();
        }
        if (!ok) remove(path);
        return ok;
    }

    void remove(const std::string& path) {
        std::vector<std::shared_ptr<Watch>> gone;
        {
            const std::lock_guard<std::mutex> lock(mu);
            for (const auto& w : all)
                if (path.empty() || files::same_path(w->path, path)) gone.push_back(w);
            std::erase_if(all, [&](const auto& w) { return path.empty() || files::same_path(w->path, path); });
        }
        for (const auto& w : gone) w->let_go(), forget(*w);
    }
};

FolderWatch::FolderWatch(std::function<void(const FolderNews&)> heard) : p_(std::make_shared<Impl>()) {
    p_->heard = std::move(heard);
    CM_NOTIFY_FILTER f{};
    f.cbSize = sizeof f;
    f.FilterType = CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE;
    f.u.DeviceInterface.ClassGuid = kVolumes;
    CM_Register_Notification(&f, p_.get(), Impl::on_drives, &p_->drives);
}

FolderWatch::~FolderWatch() {
    if (p_->drives) CM_Unregister_Notification(p_->drives);   // waits for a call that is under way
    p_->remove({});
    const std::lock_guard<std::mutex> lock(p_->telling);
    p_->quiet = true;
}

#else
// ---------------------------------------------------------------------------------------------------------------------

struct FolderWatch::Impl {
    struct Place {                                            // a watched folder, or one below it
        std::string folder, path;
        bool deep = true;
    };
    std::function<void(const FolderNews&)> heard;
    int notes = -1, bell = -1, mounts = -1;                   // inotify; wakes the thread, to end it above all; /proc/self/mountinfo
    std::mutex mu;
    std::map<int, Place> places;                              // by the number that inotify gives
    std::thread listener;
    std::atomic<bool> over{false};

    static constexpr uint32_t kWhat = IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO | IN_CLOSE_WRITE | IN_MODIFY | IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR | IN_DONT_FOLLOW | IN_EXCL_UNLINK;

    int note(const std::string& path, bool first) {
        const uint32_t what = first ? kWhat & ~static_cast<uint32_t>(IN_DONT_FOLLOW) : kWhat;
        return ::inotify_add_watch(notes, path.c_str(), what);
    }

    // Is it the same folder as before that has this path? A drive may have been mounted over it, or taken away from it. (The same folder gets the same number again.)
    bool still(const std::string& folder, bool deep) {
        int was = -1;
        {
            const std::lock_guard<std::mutex> lock(mu);
            for (const auto& [n, x] : places)
                if (x.path == folder && x.folder == folder && x.deep == deep) was = n;
        }
        return was >= 0 && note(folder, true) == was;
    }

    // `path` and, `deep`, every folder below it. False: the system has no room for more, or `path` is not there.
    bool take(const std::string& folder, const std::string& path, bool deep, int depth = 0) {
        const int n = note(path, path == folder);
        if (n < 0) return errno != ENOSPC && path != folder;  // one that went in this moment does not matter
        {
            const std::lock_guard<std::mutex> lock(mu);
            Place& x = places[n];
            x.folder = folder, x.path = path, x.deep = deep;
        }
        if (!deep || depth > 64) return true;
        std::vector<files::Entry> all;
        files::list(path, all);
        return std::all_of(all.begin(), all.end(), [&](const files::Entry& e) { return !e.folder || e.link || take(folder, files::join(path, e.name), true, depth + 1); });
    }

    void ring() const {
        const uint64_t one = 1;
        [[maybe_unused]] const ssize_t n = ::write(bell, &one, sizeof one);
    }

    void remove(const std::string& folder) {
        const std::lock_guard<std::mutex> lock(mu);
        for (auto it = places.begin(); it != places.end();) {
            if (it->second.folder == folder) ::inotify_rm_watch(notes, it->first), it = places.erase(it);
            else ++it;
        }
    }

    void listen() {
        alignas(inotify_event) char buffer[16384];
        pollfd p[3] = {{notes, POLLIN, 0}, {bell, POLLIN, 0}, {mounts, POLLPRI, 0}};
        while (!over) {
            if (::poll(p, 3, -1) < 0 && errno != EINTR) return;
            if (over) return;
            if (p[1].revents & POLLIN) {
                uint64_t rung = 0;
                [[maybe_unused]] const ssize_t got = ::read(bell, &rung, sizeof rung);
            }
            if (p[2].revents & (POLLPRI | POLLERR)) heard({FolderNews::Drives, {}, {}});
            if (!(p[0].revents & POLLIN)) continue;
            const ssize_t n = ::read(notes, buffer, sizeof buffer);
            FolderNews last;
            bool first = true;
            for (ssize_t at = 0; at + static_cast<ssize_t>(sizeof(inotify_event)) <= n;) {
                const auto* e = reinterpret_cast<const inotify_event*>(buffer + at);
                at += static_cast<ssize_t>(sizeof(inotify_event) + e->len);
                if (e->mask & IN_Q_OVERFLOW) {
                    std::vector<std::string> every;
                    {
                        const std::lock_guard<std::mutex> lock(mu);
                        for (const auto& [k, x] : places)
                            if (x.path == x.folder) every.push_back(x.folder);
                    }
                    for (const std::string& f : every) heard({FolderNews::Names, f, {}});
                    continue;
                }
                Place x;
                {
                    const std::lock_guard<std::mutex> lock(mu);
                    const auto it = places.find(e->wd);
                    if (it == places.end()) continue;
                    x = it->second;
                    if (e->mask & IN_IGNORED) places.erase(it);
                }
                if (e->mask & (IN_DELETE_SELF | IN_MOVE_SELF | IN_UNMOUNT)) {
                    if (x.path == x.folder) {
                        remove(x.folder);
                        heard({FolderNews::Lost, x.folder, {}});
                    } else if (e->mask & IN_MOVE_SELF) {      // a folder below it has another place now: its number leads to the wrong path
                        const std::lock_guard<std::mutex> lock(mu);
                        ::inotify_rm_watch(notes, e->wd);
                        places.erase(e->wd);
                    }
                    continue;
                }
                if (e->mask & IN_IGNORED) continue;
                FolderNews now{e->mask & (IN_MODIFY | IN_CLOSE_WRITE) ? FolderNews::Content : FolderNews::Names, x.folder, e->len ? files::join(x.path, e->name) : x.path};
                if ((e->mask & IN_ISDIR) && (e->mask & (IN_CREATE | IN_MOVED_TO)) && x.deep) take(x.folder, now.path, true);                     // what is in it already is found by whoever looks after this news
                if (!first && last.kind == now.kind && last.path == now.path && !(e->mask & IN_CLOSE_WRITE)) continue;
                heard(now);
                last = std::move(now);
                first = false;
            }
        }
    }
};

FolderWatch::FolderWatch(std::function<void(const FolderNews&)> heard) : p_(std::make_shared<Impl>()) {
    p_->heard = std::move(heard);
    p_->notes = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    p_->bell = ::eventfd(0, EFD_CLOEXEC);
    p_->mounts = ::open("/proc/self/mountinfo", O_RDONLY | O_CLOEXEC);
    p_->listener = std::thread([p = p_.get()] { p->listen(); });
}

FolderWatch::~FolderWatch() {
    p_->over = true;
    p_->ring();
    if (p_->listener.joinable()) p_->listener.join();
    for (const int f : {p_->notes, p_->bell, p_->mounts})
        if (f >= 0) ::close(f);
}

#endif

bool FolderWatch::add(const std::string& folder, bool deep) {
#ifdef _WIN32
    return p_->add(folder, deep);
#else
    files::Drive d;
    const bool tells = files::drive(folder, d) == files::Trouble::None && d.tells;
    if (p_->still(folder, deep)) return tells;
    p_->remove(folder);
    if (!p_->take(folder, folder, deep)) { p_->remove(folder); return false; }
    return tells;                                             // of a folder on another computer only what is changed from here is heard
#endif
}

void FolderWatch::remove(const std::string& folder) { p_->remove(folder); }

bool FolderWatch::in_place(const std::string& folder) const {
    const std::lock_guard<std::mutex> lock(p_->mu);
#ifdef _WIN32
    for (const auto& w : p_->all) {
        if (!files::same_path(w->path, folder)) continue;
        const std::lock_guard<std::mutex> inner(w->mu);
        return w->now() == w->name;
    }
    return false;
#else
    return std::any_of(p_->places.begin(), p_->places.end(), [&](const auto& x) { return x.second.path == folder && x.second.folder == folder; });
#endif
}

}  // namespace bfuzed
