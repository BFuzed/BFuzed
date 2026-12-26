#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#endif

#include "serve/shutdown_signal.hpp"

#include <atomic>
#include <chrono>
#include <thread>

namespace bfuzed {
namespace {
std::atomic<bool> g_requested{false}, g_asked{false}, g_finished{false}, g_installed{false};                       // g_asked: by the user, at the keys or with a signal

// What wait_for_shutdown() waits for. Once told it stays told.
#ifdef _WIN32
HANDLE event() {
    static const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return e;
}
void tell() { SetEvent(event()); }
#else
int event() {
    static const int e = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    return e;
}
void tell() {                                // from a signal handler, too
    const uint64_t one = 1;
    const int before = errno;
    [[maybe_unused]] const ssize_t n = ::write(event(), &one, sizeof(one));
    errno = before;
}
#endif

#ifdef _WIN32
BOOL WINAPI console_event(DWORD type) {
    switch (type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
            if (g_asked.exchange(true)) return FALSE;       // asked twice: the default handler ends the process at once
            g_requested.store(true);
            tell();
            return TRUE;   // handled: the process goes on and stops through its own path
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT: {
            // Windows ends the process a few seconds after this returns: hold it back until the server says it is done (or about 4.5 s)
            g_requested.store(true);
            tell();
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(4500);
            while (!g_finished.load() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return TRUE;
        }
        default:
            return FALSE;
    }
}
#else
void on_signal(int sig) {   // a lock-free atomic exchange is async-signal-safe
    if (g_asked.exchange(true)) {       // asked twice: the default action ends the process at once
        std::signal(sig, SIG_DFL);
        std::raise(sig);
    }
    g_requested.store(true);
    tell();
}
#endif

}  // namespace

void install_shutdown_handlers() {
    if (g_installed.exchange(true)) return;
    event();                                 // made here, not in a handler
#ifdef _WIN32
    SetConsoleCtrlHandler(console_event, TRUE);
#else
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
#endif
}

bool shutdown_requested() { return g_requested.load(); }
bool shutdown_asked() { return g_asked.load(); }
void request_shutdown() {
    g_requested.store(true);
    tell();
}
void wait_for_shutdown() {
#ifdef _WIN32
    WaitForSingleObject(event(), INFINITE);
#else
    pollfd p{event(), POLLIN, 0};
    while (::poll(&p, 1, -1) < 0 && errno == EINTR) {}
#endif
}
void shutdown_finished() { g_finished.store(true); }

}  // namespace bfuzed
