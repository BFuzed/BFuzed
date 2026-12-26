#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "platform/helper.hpp"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>

#include "platform/child.hpp"

#ifndef _WIN32
extern char** environ;
#endif

namespace bfuzed {
namespace {
constexpr std::chrono::milliseconds kPatience{1000};
}

struct Helper::Impl {
    std::function<void(const std::string&)> line;
    std::function<void(int)> ended;
    std::thread reader;
    std::mutex mu;
    std::condition_variable gone;
    bool over = true;
    intptr_t hold = -1;                                       // our end of its standard input
#ifdef _WIN32
    HANDLE job = nullptr, process = nullptr;
#else
    pid_t pid = 0;
#endif

    static size_t read(intptr_t pipe, char* to, size_t room) {
#ifdef _WIN32
        DWORD n = 0;
        return ReadFile(reinterpret_cast<HANDLE>(pipe), to, static_cast<DWORD>(room), &n, nullptr) ? n : 0;
#else
        ssize_t n = 0;
        do n = ::read(static_cast<int>(pipe), to, room);
        while (n < 0 && errno == EINTR);
        return n > 0 ? static_cast<size_t>(n) : 0;
#endif
    }
    static void close(intptr_t pipe) {
#ifdef _WIN32
        CloseHandle(reinterpret_cast<HANDLE>(pipe));
#else
        ::close(static_cast<int>(pipe));
#endif
    }

    int wait_for_end() {
#ifdef _WIN32
        DWORD code = 1;
        WaitForSingleObject(process, INFINITE);
        GetExitCodeProcess(process, &code);
        return static_cast<int>(code);
#else
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    }
    void kill() const {
#ifdef _WIN32
        if (job) TerminateJobObject(job, 1);
#else
        if (pid > 0) ::kill(pid, SIGKILL);
#endif
    }

    void listen(intptr_t pipe) {
        std::string rest;
        char piece[4096];
        const auto say = [this](std::string s) {
            while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
            if (!s.empty()) line(s);
        };
        for (size_t n = 0; (n = read(pipe, piece, sizeof(piece))) > 0;) {
            rest.append(piece, n);
            size_t from = 0;
            for (size_t end = 0; (end = rest.find('\n', from)) != std::string::npos; from = end + 1) say(rest.substr(from, end - from));
            rest.erase(0, from);
        }
        say(rest);
        close(pipe);
        const int code = wait_for_end();
        if (ended) ended(code);
        {
            const std::lock_guard<std::mutex> lock(mu);
            over = true;
        }
        gone.notify_all();
    }
};

Helper::Helper(std::function<void(const std::string&)> line, std::function<void(int)> ended) : p_(std::make_unique<Impl>()) {
    p_->line = std::move(line);
    p_->ended = std::move(ended);
}

Helper::~Helper() {
    if (p_->hold != -1) Impl::close(std::exchange(p_->hold, -1));
    {
        std::unique_lock<std::mutex> lock(p_->mu);
        if (!p_->gone.wait_for(lock, kPatience, [this] { return p_->over; })) p_->kill();
    }
    if (p_->reader.joinable()) p_->reader.join();
#ifdef _WIN32
    for (const HANDLE h : {p_->process, p_->job})
        if (h) CloseHandle(h);
#endif
}

#ifdef _WIN32

bool Helper::start(const std::string& program, const std::vector<std::string>& words, std::string& err) {
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE ours = nullptr, says = nullptr, in = nullptr, hold = nullptr, nothing = nullptr;
    const auto close = [&](std::initializer_list<HANDLE> all) {
        for (const HANDLE h : all)
            if (h) CloseHandle(h);
    };
    if (!CreatePipe(&ours, &says, &inherit, 1u << 16) || !CreatePipe(&in, &hold, &inherit, 0)) return close({ours, says, in, hold}), err = "Windows gives no pipe.", false;
    SetHandleInformation(ours, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hold, HANDLE_FLAG_INHERIT, 0);
    nothing = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
    p_->job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (p_->job) SetInformationJobObject(p_->job, JobObjectExtendedLimitInformation, &limit, sizeof(limit));

    HANDLE handed[] = {says, in, nothing};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &size);
    std::vector<char> room(size);
    auto* const attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room.data());
    InitializeProcThreadAttributeList(attributes, 2, 0, &size);
    UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed, sizeof(handed), nullptr, nullptr);
    // in the job from its first moment: one that is made first and put into it then would stay for ever if this process ended in between
    if (p_->job) UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &p_->job, sizeof(p_->job), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput = says, si.StartupInfo.hStdInput = in, si.StartupInfo.hStdError = nothing;
    si.lpAttributeList = attributes;
    const std::string text = command_line(program, words);
    std::wstring line(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), line.data(), static_cast<int>(line.size()));
    PROCESS_INFORMATION pi{};
    const BOOL made = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &si.StartupInfo, &pi);
    const DWORD why = GetLastError();
    DeleteProcThreadAttributeList(attributes);
    close({says, in, nothing});
    if (!made) return close({ours, hold}), err = "'" + program + "' was not started (Windows error " + std::to_string(why) + ").", false;
    CloseHandle(pi.hThread);
    p_->process = pi.hProcess;
    p_->hold = reinterpret_cast<intptr_t>(hold);
    p_->over = false;
    p_->reader = std::thread([this, pipe = reinterpret_cast<intptr_t>(ours)] { p_->listen(pipe); });
    return true;
}

#else

bool Helper::start(const std::string& program, const std::vector<std::string>& words, std::string& err) {
    int says[2] = {-1, -1}, in[2] = {-1, -1};
    if (::pipe2(says, O_CLOEXEC) != 0) return err = "The system gives no pipe.", false;
    if (::pipe2(in, O_CLOEXEC) != 0) return ::close(says[0]), ::close(says[1]), err = "The system gives no pipe.", false;
    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    posix_spawn_file_actions_adddup2(&files, in[0], 0);
    posix_spawn_file_actions_adddup2(&files, says[1], 1);
    posix_spawn_file_actions_addopen(&files, 2, "/dev/null", O_WRONLY, 0);
    posix_spawnattr_t how;
    posix_spawnattr_init(&how);
    posix_spawnattr_setflags(&how, POSIX_SPAWN_SETPGROUP);    // Ctrl+C in the terminal is not for it
    std::vector<std::string> all = {program};
    all.insert(all.end(), words.begin(), words.end());
    std::vector<char*> argv;
    for (std::string& w : all) argv.push_back(w.data());
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int e = ::posix_spawn(&pid, program.c_str(), &files, &how, argv.data(), environ);
    posix_spawn_file_actions_destroy(&files);
    posix_spawnattr_destroy(&how);
    ::close(says[1]), ::close(in[0]);
    if (e != 0) return ::close(says[0]), ::close(in[1]), err = "'" + program + "' was not started (" + std::strerror(e) + ").", false;
    p_->pid = pid;
    p_->hold = in[1];
    p_->over = false;
    p_->reader = std::thread([this, pipe = says[0]] { p_->listen(pipe); });
    return true;
}

#endif

std::optional<std::string> ask_helper(const std::string& program, const std::vector<std::string>& words, double seconds) {
    std::mutex mu;
    std::condition_variable news;
    std::string all;
    bool over = false;
    std::string err;
    Helper h([&](const std::string& line) {
        const std::lock_guard<std::mutex> lock(mu);
        all += line + "\n";
    }, [&](int) {
        const std::lock_guard<std::mutex> lock(mu);
        over = true;
        news.notify_all();
    });
    if (!h.start(program, words, err)) return {};
    std::unique_lock<std::mutex> lock(mu);
    if (!news.wait_for(lock, std::chrono::duration<double>(seconds), [&] { return over; })) return {};
    return all;
}

}  // namespace bfuzed
