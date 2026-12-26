#ifdef _WIN32
#include "platform/os.hpp"
#include <malloc.h>
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <malloc.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "server/start_again.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <utility>

#include "platform/child.hpp"
#include "product.hpp"
#include "serve/shutdown_signal.hpp"
#include "server/server.hpp"
#include "server/timers.hpp"
#include "server/versions.hpp"
#include "util/console.hpp"
#include "util/folders.hpp"
#include "util/run_log.hpp"

#ifndef _WIN32
extern char** environ;
#endif

namespace bfuzed {
namespace {
constexpr double kUntilItListens = 60.0, kToEnd = 15.0;       // seconds

// Two things that a server gets from the first process, as numbers in the environment variable BFUZED_FIRST: what it says "I can be reached" with, and what tells it to end; then whether the first process stays.
//   Windows: "<event>,<event>,<process>", inherited handles; the process is 0 when the first one does not stay
//   Linux:   "<pipe>,<pipe>,<1 or 0>": the first one is written to, the end of the second one says it
constexpr const char* kVariable = "BFUZED_FIRST";

std::atomic<bool> g_ending{false};                            // the terminal or the system wants all of it to end

#ifdef _WIN32

std::wstring wide(const std::string& s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}

std::atomic<HANDLE> g_server{nullptr};

// Ctrl+C is for the server, which hears it as well. When the window closes or the user signs out, the system ends this process as soon as this returns: not before the server is through.
BOOL WINAPI leave_it_to_the_server(DWORD event) {
    g_ending = true;
    if (const HANDLE h = g_server; h && event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) WaitForSingleObject(h, INFINITE);
    return TRUE;
}

void only_wait_from_now_on() {
    SetConsoleCtrlHandler(leave_it_to_the_server, TRUE);
    _heapmin();
    SetProcessWorkingSetSize(GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
}

// The server that takes the place of this one.
class Next {
public:
    ~Next() {
        g_server = nullptr;
        for (const HANDLE h : {process_, up_, end_})
            if (h) CloseHandle(h);
    }

    bool start(const std::string& program, const std::vector<std::string>& words, bool owned, std::string& err) {
        SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE me = nullptr;
        up_ = CreateEventW(&inherit, TRUE, FALSE, nullptr), end_ = CreateEventW(&inherit, TRUE, FALSE, nullptr);
        if (!owned) DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &me, SYNCHRONIZE, TRUE, 0);
        std::vector<HANDLE> handed = {up_, end_};
        if (me) handed.push_back(me);
        STARTUPINFOEXW si{};
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        // it says what it has to say where this one did; for Studio nowhere, because Studio does not listen here any more
        const DWORD which[] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
        HANDLE* const to[] = {&si.StartupInfo.hStdInput, &si.StartupInfo.hStdOutput, &si.StartupInfo.hStdError};
        const size_t own = handed.size();
        for (int i = 0; i < 3; ++i) {
            HANDLE h = nullptr;
            if (owned) h = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
            else if (const HANDLE mine = GetStdHandle(which[i]); mine && mine != INVALID_HANDLE_VALUE) DuplicateHandle(GetCurrentProcess(), mine, GetCurrentProcess(), &h, 0, TRUE, DUPLICATE_SAME_ACCESS);
            if (!h || h == INVALID_HANDLE_VALUE) continue;
            *to[i] = h;
            handed.push_back(h);
        }
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<char> room(size);
        si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room.data());
        InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &size);
        UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed.data(), handed.size() * sizeof(HANDLE), nullptr, nullptr);
        const auto number = [](HANDLE h) { return std::to_string(reinterpret_cast<uintptr_t>(h)); };
        SetEnvironmentVariableA(kVariable, (number(up_) + "," + number(end_) + "," + number(me)).c_str());
        std::wstring line = wide(command_line(program, words));
        PROCESS_INFORMATION pi{};
        DWORD one = 0;
        const DWORD flags = EXTENDED_STARTUPINFO_PRESENT | (GetConsoleProcessList(&one, 1) ? 0 : CREATE_NO_WINDOW);        // in the same console, or without one: never a window where there was none
        const BOOL made = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si.StartupInfo, &pi);
        const DWORD why = GetLastError();
        SetEnvironmentVariableA(kVariable, nullptr);
        DeleteProcThreadAttributeList(si.lpAttributeList);
        if (me) CloseHandle(me);
        for (size_t i = own; i < handed.size(); ++i) CloseHandle(handed[i]);
        if (!made) {
            err = why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND ? "there is no '" + program + "'" : "Windows did not start '" + program + "' (error " + std::to_string(why) + ")";
            return false;
        }
        CloseHandle(pi.hThread);
        process_ = pi.hProcess;
        g_server = process_;
        return true;
    }
    // False: it has ended, or the time is over.
    bool can_be_reached(double seconds) const {
        const HANDLE both[] = {up_, process_};
        return WaitForMultipleObjects(2, both, FALSE, static_cast<DWORD>(seconds * 1000.0)) == WAIT_OBJECT_0;
    }
    bool has_ended() const { return WaitForSingleObject(process_, 0) == WAIT_OBJECT_0; }
    int wait() const {
        DWORD code = 1;
        WaitForSingleObject(process_, INFINITE);
        GetExitCodeProcess(process_, &code);
        return static_cast<int>(code);
    }
    void end() const {
        SetEvent(end_);
        if (WaitForSingleObject(process_, static_cast<DWORD>(kToEnd * 1000.0)) != WAIT_OBJECT_0) TerminateProcess(process_, 1), WaitForSingleObject(process_, 5000);
    }

private:
    HANDLE process_ = nullptr, up_ = nullptr, end_ = nullptr;
};

#else

std::atomic<int> g_end{-1};                                   // the pipe whose end tells the server to end

// The terminal sends its signals to both, a service manager perhaps to this one alone. So the server is told by the pipe as well: that is no second signal, for which it would end at once.
void leave_it_to_the_server(int) {
    const int before = errno;
    g_ending = true;
    if (const int fd = g_end.exchange(-1); fd >= 0) ::close(fd);
    errno = before;
}

void only_wait_from_now_on() {
    struct sigaction sa {};
    sa.sa_handler = leave_it_to_the_server;
    sigemptyset(&sa.sa_mask);
    for (const int s : {SIGINT, SIGTERM, SIGHUP}) sigaction(s, &sa, nullptr);
    malloc_trim(0);
}

class Next {
public:
    ~Next() {
        tell_to_end();
        if (up_ >= 0) ::close(up_);
    }

    bool start(const std::string& program, const std::vector<std::string>& words, bool owned, std::string& err) {
        int up[2] = {-1, -1}, end[2] = {-1, -1};
        if (::pipe2(up, O_CLOEXEC) != 0) return err = std::strerror(errno), false;
        if (::pipe2(end, O_CLOEXEC) != 0) return err = std::strerror(errno), ::close(up[0]), ::close(up[1]), false;
        std::vector<std::string> all = {program};
        all.insert(all.end(), words.begin(), words.end());
        std::vector<char*> argv, env;
        for (std::string& w : all) argv.push_back(w.data());
        argv.push_back(nullptr);
        std::string first = std::string(kVariable) + "=" + std::to_string(up[1]) + "," + std::to_string(end[0]) + "," + (owned ? "0" : "1");
        for (char** e = environ; *e; ++e)
            if (std::strncmp(*e, (std::string(kVariable) + "=").c_str(), std::strlen(kVariable) + 1) != 0) env.push_back(*e);
        env.push_back(first.data());
        env.push_back(nullptr);
        pid_ = ::access(program.c_str(), X_OK) == 0 ? ::fork() : -1;
        if (pid_ == 0) {                                      // the child: only calls that a signal handler may make, until it is the server
            ::fcntl(up[1], F_SETFD, 0), ::fcntl(end[0], F_SETFD, 0);
            ::execve(argv[0], argv.data(), env.data());
            ::_exit(127);
        }
        const int why = errno;
        ::close(up[1]), ::close(end[0]);
        if (pid_ < 0) {
            ::close(up[0]), ::close(end[1]);
            err = "'" + program + "' was not started (" + std::strerror(why) + ")";
            return false;
        }
        up_ = up[0];
        g_end = end[1];
        if (g_ending) tell_to_end();                          // a signal came in between
        return true;
    }
    bool can_be_reached(double seconds) const {
        pollfd p{up_, POLLIN, 0};
        const double until = rule_now() + seconds;
        for (int n = -1; n < 0;) {
            const double left = until - rule_now();
            n = ::poll(&p, 1, left > 0.0 ? static_cast<int>(left * 1000.0) + 1 : 0);
            if (n == 0 || (n < 0 && errno != EINTR)) return false;
        }
        char c = 0;
        return ::read(up_, &c, 1) == 1;
    }
    bool has_ended() {
        siginfo_t who{};
        return code_ >= 0 || (::waitid(P_PID, static_cast<id_t>(pid_), &who, WEXITED | WNOWAIT | WNOHANG) == 0 && who.si_pid == pid_);
    }
    int wait() {
        int status = 0;
        while (code_ < 0) {
            if (::waitpid(pid_, &status, 0) == pid_) code_ = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            else if (errno != EINTR) code_ = 1;
        }
        return code_;
    }
    void end() {
        tell_to_end();
        for (const double until = rule_now() + kToEnd; !has_ended() && rule_now() < until;) ::usleep(20000);
        if (!has_ended()) ::kill(pid_, SIGKILL);
        wait();
    }

private:
    static void tell_to_end() {
        if (const int fd = g_end.exchange(-1); fd >= 0) ::close(fd);
    }
    pid_t pid_ = -1;
    int up_ = -1, code_ = -1;
};

#endif

// ---- the other side ----

struct First {
    bool stays = false;
    std::atomic<bool> told{false};
#ifdef _WIN32
    HANDLE up = nullptr, end = nullptr, process = nullptr;
#else
    int up = -1, end = -1;
#endif

    First() {
        unsigned long long n[3] = {};
#ifdef _WIN32
        char text[96] = {};
        const DWORD size = GetEnvironmentVariableA(kVariable, text, sizeof(text));
        if (!size || size >= sizeof(text)) return;
        _putenv_s(kVariable, "");                             // gone: the engine and others that are started from here are not meant
#else
        const char* const text = std::getenv(kVariable);
        if (!text) return;
#endif
        const char* at = text;
        for (unsigned long long& x : n) {
            char* rest = nullptr;
            x = std::strtoull(at, &rest, 10);
            at = *rest == ',' ? rest + 1 : rest;
        }
        stays = n[2] != 0;
#ifdef _WIN32
        up = reinterpret_cast<HANDLE>(n[0]), end = reinterpret_cast<HANDLE>(n[1]), process = reinterpret_cast<HANDLE>(n[2]);
        for (const HANDLE h : {up, end, process})
            if (h) SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
        std::thread([this] {
            const HANDLE both[] = {end, process};
            if (WaitForMultipleObjects(process ? 2 : 1, both, FALSE, INFINITE) != WAIT_FAILED) request_shutdown();
        }).detach();
#else
        ::unsetenv(kVariable);
        up = static_cast<int>(n[0]), end = static_cast<int>(n[1]);
        ::fcntl(up, F_SETFD, FD_CLOEXEC), ::fcntl(end, F_SETFD, FD_CLOEXEC);
        std::thread([this] {
            pollfd p{end, 0, 0};                              // the end of a pipe is always told
            while (::poll(&p, 1, -1) < 0 && errno == EINTR) {}
            if (stays || !told) request_shutdown();
        }).detach();
#endif
    }
};

First& first() {
    static First* const f = new First;                        // its thread is there until the process ends
    return *f;
}

}  // namespace

bool has_first_process() { return first().stays; }

void tell_first_process() {
    First& f = first();
    if (f.told.exchange(true)) return;
#ifdef _WIN32
    if (f.up) SetEvent(f.up);
#else
    if (f.up >= 0) {
        [[maybe_unused]] const ssize_t n = ::write(f.up, "1", 1);
        ::close(f.up);
    }
#endif
}

int start_again(const std::vector<std::string>& words, bool owned) {
    const std::string program = folders::top_program();
    std::vector<std::string> same = words;
    std::erase(same, "--open");                               // the interface is open already
    if (std::find(same.begin(), same.end(), "--serve") == same.end()) same.insert(same.begin(), "--serve");               // it was started with a double click, or with --open alone
    runlog::stop_recording();
    only_wait_from_now_on();
    Versions versions(folders::root(), kProductVersion);
    for (;;) {
        const VersionChange c = versions.change();
        const bool is_new = c.step == VersionChange::Trying;
        if (owned && !is_new) return kStartAgain;
        if (g_ending) return kEnded;
        std::string why, err;
        Next next;
        if (!next.start(program, same, owned, err)) why = "It could not be started: " + err + ".";
        else if (is_new && !next.can_be_reached(rule_time(kUntilItListens))) {
            if (!next.has_ended()) {
                next.end();
                if (!g_ending) why = "It did not answer within a minute.";
            } else if (const int code = next.wait(); code == kStartAgain) {
                continue;                                     // it has given its place back by itself
            } else if (code != kEnded && code != kPortTaken) {
                why = "It ended with code " + std::to_string(code) + " before it could be reached.";
            }
        }
        if (!why.empty()) {
            if (is_new && versions.put_back(why, err)) continue;
            console::problem("%s cannot be started again. %s\n", kProductName, console::reason(why));
            return kSaidWhy;
        }
        if (owned) return kStartAgain;
        if (const int code = next.wait(); code != kStartAgain) return code;
    }
}

}  // namespace bfuzed
