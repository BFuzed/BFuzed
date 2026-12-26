#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <csignal>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#endif

#include "platform/process_watch.hpp"

#include <utility>

namespace bfuzed {
#ifdef _WIN32

struct ProcessWatch::Impl {
    HANDLE process = nullptr, wait = nullptr;
    std::function<void()> ended;
    static void CALLBACK over(void* me, BOOLEAN) { static_cast<Impl*>(me)->ended(); }
};

ProcessWatch::ProcessWatch(long long pid, std::function<void()> ended) : p_(std::make_unique<Impl>()) {
    p_->ended = std::move(ended);
    p_->process = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (!p_->process || !RegisterWaitForSingleObject(&p_->wait, p_->process, Impl::over, p_.get(), INFINITE, WT_EXECUTEONLYONCE)) p_->ended();
}
ProcessWatch::~ProcessWatch() {
    if (p_->wait) UnregisterWaitEx(p_->wait, INVALID_HANDLE_VALUE);
    if (p_->process) CloseHandle(p_->process);
}

#else

struct ProcessWatch::Impl {
    int process = -1, stop = -1;
    std::thread thread;
};

ProcessWatch::ProcessWatch(long long pid, std::function<void()> ended) : p_(std::make_unique<Impl>()) {
    p_->stop = eventfd(0, EFD_CLOEXEC);
    p_->process = static_cast<int>(::syscall(SYS_pidfd_open, static_cast<pid_t>(pid), 0));
    if (p_->process < 0 && errno == ESRCH) {
        ended();
        return;
    }
    p_->thread = std::thread([process = p_->process, stop = p_->stop, pid, ended = std::move(ended)] {
        pollfd p[2] = {{stop, POLLIN, 0}, {process, POLLIN, 0}};
        if (process >= 0) {
            while (::poll(p, 2, -1) < 0 && errno == EINTR) {}
            if (!p[0].revents) ended();
        } else {                                              // a kernel before 5.3
            while (::poll(p, 1, 2000) == 0)
                if (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) return ended();
        }
    });
}
ProcessWatch::~ProcessWatch() {
    const uint64_t one = 1;
    [[maybe_unused]] const ssize_t n = ::write(p_->stop, &one, sizeof(one));
    if (p_->thread.joinable()) p_->thread.join();
    ::close(p_->stop);
    if (p_->process >= 0) ::close(p_->process);
}

#endif

}  // namespace bfuzed
