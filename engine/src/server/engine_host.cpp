#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <future>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "server/engine_host.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "cache/load_progress.hpp"
#include "platform/child.hpp"
#include "serve/relay.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"

namespace bfuzed {
namespace {
constexpr double kBeginsToStop = 20.0;                        // seconds: an engine that was asked to end and has not even begun by then hangs
constexpr double kHangs = 5.0;                                // the same for one that has not obeyed before
constexpr double kStops = 40.0;                               // the longest that writing its conversations to the drive may take
constexpr double kLastWords = 1.0;                            // after a crash; what the system still does with the process (a file with all of its memory) is not waited for
constexpr char kMark = 0x1E, kReport = 'j';

bool begins(const std::string& s, const char* with) { return s.compare(0, std::char_traits<char>::length(with), with) == 0; }

std::string new_key() {
    std::random_device rd;
    char s[40];
    std::snprintf(s, sizeof(s), "%08x%08x%08x%08x", rd(), rd(), rd(), rd());
    return s;
}

}  // namespace

bool ask_engine_at(int port, const std::string& key, const std::string& path, const std::string& json, int timeout_ms, Engine::Reply& r) {
    EngineReply e;
    if (port <= 0 || !engine_call(port, key, "POST", path, json, timeout_ms, e)) return false;
    r = {e.status, std::move(e.body)};
    return true;
}

// The process lives in a job object (Linux: it is told of the death of its parent), so it never outlives the server, however that ends.
class ProcessEngine : public Engine {
public:
    ProcessEngine(Spec spec, Heard heard) : spec_(std::move(spec)), heard_(std::move(heard)), key_(new_key()) {}
    ~ProcessEngine() override {
        kill();
        if (reader_.joinable()) reader_.join();
        if (guard_.joinable()) guard_.join();
        close_all();
    }

    bool start(std::string& err) override {
        intptr_t hear = -1;
        if (!create(hear, err)) return false;
        reader_ = std::thread([this, hear] { listen(hear); });
        return true;
    }

    void let_go(bool hangs) override {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (wanted_end_ || ended_) return;
            wanted_end_ = true;
        }
        watch(hangs ? kHangs : kStops, [this] {
            Reply r;
            // one that listens writes its conversations to the drive first; one that is still loading hears that nobody holds it any more
            if (port_ == 0 || !ask("/v1/shutdown", "{}", 3000, r) || r.status != 200) release();
        });
    }

    int port() const override { return port_; }
    long long pid() const override;
    const std::string& key() const override { return key_; }
    bool ask(const std::string& path, const std::string& json, int timeout_ms, Reply& r) override { return ask_engine_at(port_, key_, path, json, timeout_ms, r); }

private:
    // Ends it by force when it has not ended by itself by then. `first`: what is done before the waiting begins.
    void watch(double seconds, std::function<void()> first) {
        const std::lock_guard<std::mutex> one(guard_mu_);
        if (guard_.joinable()) return;                        // the crash of an engine that is ending, or the other way round: the first of them watches
        guard_ = std::thread([this, seconds, first = std::move(first)] {
            if (first) first();
            using namespace std::chrono;
            const auto from = steady_clock::now();
            std::unique_lock<std::mutex> lock(mu_);
            const auto over = [this] { return ended_; };
            if (seconds > kBeginsToStop && gone_.wait_until(lock, from + duration_cast<steady_clock::duration>(duration<double>(kBeginsToStop)), [&] { return ended_ || stops_ || crashed_; }) && !ended_ && !crashed_)
                gone_.wait_until(lock, from + duration_cast<steady_clock::duration>(duration<double>(seconds)), [&] { return ended_ || crashed_; });
            if (!ended_ && (crashed_ || seconds <= kBeginsToStop)) gone_.wait_for(lock, duration<double>(kLastWords), over);
            if (ended_) return;
            lock.unlock();
            if (!crashed_) console::detail("The engine did not end by itself; it was ended by force.\n");
            kill();
        });
    }

    void listen(intptr_t pipe) {                              // the thread that reads what it says
        std::string rest;
        char piece[8192];
        for (size_t n = 0; (n = read(pipe, piece, sizeof(piece))) > 0;) {
            rest.append(piece, n);
            size_t from = 0;
            for (size_t end = 0; (end = rest.find('\n', from)) != std::string::npos; from = end + 1) line(rest.substr(from, end - from));
            rest.erase(0, from);
            if (rest.size() > (16u << 20)) line(std::exchange(rest, {}));                                   // nobody says lines of this length
        }
        line(rest);
        close(pipe);
        EngineEnd e;
        const long long code = wait_for_end();
        {
            const std::lock_guard<std::mutex> lock(mu_);
            ended_ = true;
            e.wanted = wanted_end_;
            e.said_why = !crashed_ && (code == 1 || code == 2) && !last_error_.empty();
            e.why = e.said_why ? (begins(last_error_, "Error: ") ? last_error_.substr(7) : last_error_) : !crash_.empty() ? crash_ : code == 0 ? "" : fault::exit_words(code);
            if (constexpr std::string_view kOptions = "\nOptions:"; e.why.find(kOptions) != std::string::npos) {              // (names of options: for the terminal alone)
                const size_t options = e.why.find(kOptions);
                e.ways = e.why.substr(options + kOptions.size());
                e.why.resize(options);
            }
            e.last_line = last_line_;
            if (!wanted_end_) last_words_.clear();            // the one who has started it says all of it in one sentence
        }
        for (const LastWord& w : last_words_) console::pass_on(w.level, w.text, w.clean);           // nobody speaks of an end that was wanted
        gone_.notify_all();
        heard_.ended(e);
    }

    void line(std::string raw) {
        while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n')) raw.pop_back();
        if (raw.empty()) return;
        Json j;
        std::string err;
        if (raw.size() > 2 && raw[0] == kMark && raw[1] == kReport) {
            if (json_parse(raw.substr(2), j, err) && j.type == Json::Obj) report(j);
            else console::detail("The engine said something that is no report: %s\n", raw.substr(2, 200).c_str());
            return;
        }
        console::Level level = console::Level::Info;
        std::string text, clean;
        console::read_marked(raw, level, text, clean);
        uint64_t read = 0, of = 0;
        bool copy = false;
        if (level == console::Level::Detail && load_progress::parse(text, read, of, copy)) {
            if (json_parse("{\"loading\":{\"read\":" + std::to_string(read) + ",\"of\":" + std::to_string(of) + ",\"copy\":" + (copy ? "true" : "false") + "}}", j, err)) report(j);
            return;
        }
        bool crash = false, last = false;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            // What it says of its end begins with "Error: " and can have several lines. Words that it does not understand it refuses before it knows that it speaks to a server: without a mark.
            if (level == console::Level::Error || begins(text, "Error: ")) {
                if (begins(text, "Error: ") || !begins(last_error_, "Error: ")) last_error_ = text;
                else last_error_ += '\n' + text;
                last = begins(last_error_, "Error: ");
            }
            if (begins(text, fault::kCrashLine)) crash_ = text.substr(std::char_traits<char>::length(fault::kCrashLine)), crash = !crashed_, crashed_ = last = true;
            else if (level != console::Level::Detail) last_line_ = text;
            if (last) last_words_.push_back({level, text, clean});
            last = last || (!last_words_.empty() && level == console::Level::Info);                 // what could be done about it, with the options of a terminal
        }
        // One failure is one error: here its last words are details, and the sentence that the keeper makes of its end holds them.
        console::pass_on(last ? console::Level::Detail : level, text, clean);
        if (crash) gone_.notify_all(), watch(kLastWords, {});
    }

    void report(const Json& j) {
        if (const Json* l = j.get("listens"); l && l->type == Json::Num) port_ = std::atoi(l->s.c_str());
        if (j.get("ends")) stops();
        heard_.report(j);
    }
    void stops() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stops_ = true;
        }
        gone_.notify_all();
    }

    // ---- the system
    bool create(intptr_t& hear, std::string& err);            // the process with its pipes; `hear`: our end of what it says
    static size_t read(intptr_t pipe, char* to, size_t room); // 0: the other end is closed
    static void close(intptr_t pipe);
    long long wait_for_end();                                 // its exit code; Linux: minus the signal that ended it
    void release();                                           // it hears that nobody holds it any more
    void kill();
    void close_all();

    const Spec spec_;
    const Heard heard_;
    const std::string key_;
    std::atomic<int> port_{0};
    std::thread reader_, guard_;
    std::mutex guard_mu_, mu_;
    std::condition_variable gone_;
    bool wanted_end_ = false, stops_ = false, ended_ = false;
    std::atomic<bool> crashed_{false};
    std::string last_error_, last_line_, crash_;
    struct LastWord { console::Level level; std::string text, clean; };
    std::vector<LastWord> last_words_;                        // what it has said of its end
    std::mutex hold_mu_;
    intptr_t hold_ = -1;                                      // our end of its standard input: open as long as it is wanted
#ifdef _WIN32
    HANDLE job_ = nullptr, process_ = nullptr, let_go_ = nullptr;                                          // let_go_: an event that it waits for as well, because a read would block every library that looks at that input
#else
    std::atomic<pid_t> pid_{0};
#endif
};

std::unique_ptr<Engine> make_engine(Engine::Spec spec, Engine::Heard heard) { return std::make_unique<ProcessEngine>(std::move(spec), std::move(heard)); }

#ifdef _WIN32

namespace {
std::wstring wide(const std::string& s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}

// The environment of this process with one more entry.
std::vector<wchar_t> environment_with(const std::wstring& entry) {
    std::vector<wchar_t> all;
    if (wchar_t* const own = GetEnvironmentStringsW()) {
        const wchar_t* end = own;
        while (*end) end += wcslen(end) + 1;
        all.assign(static_cast<const wchar_t*>(own), end);
        FreeEnvironmentStringsW(own);
    }
    all.insert(all.end(), entry.begin(), entry.end());
    all.insert(all.end(), 2, L'\0');
    return all;
}

}  // namespace

bool ProcessEngine::create(intptr_t& hear, std::string& err) {
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE ours = nullptr, says = nullptr, in = nullptr, hold = nullptr, event = nullptr, me = nullptr;
    const auto fail = [&](const std::string& why) {
        for (const HANDLE h : {ours, says, in, hold, event, me})
            if (h) CloseHandle(h);
        hold_ = -1;
        err = why;
        return false;
    };
    if (!CreatePipe(&ours, &says, &inherit, 1u << 20) || !CreatePipe(&in, &hold, &inherit, 0)) return fail("Windows gives no pipe to the engine.");
    SetHandleInformation(ours, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hold, HANDLE_FLAG_INHERIT, 0);
    event = CreateEventW(&inherit, TRUE, FALSE, nullptr);
    DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &me, SYNCHRONIZE, TRUE, 0);
    if (!event || !me || !DuplicateHandle(GetCurrentProcess(), event, GetCurrentProcess(), &let_go_, 0, FALSE, DUPLICATE_SAME_ACCESS)) return fail("Windows gives no event for the engine.");
    const std::string first = key_ + "\n";
    DWORD put = 0;
    WriteFile(hold, first.data(), static_cast<DWORD>(first.size()), &put, nullptr);
    job_ = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job_ || !SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limit, sizeof(limit))) return fail("Windows gives no job object for the engine.");

    HANDLE handed[] = {says, in, event, me};                  // these and nothing else: not the sockets of the server
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &size);
    std::vector<char> room(size);
    auto* const attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room.data());
    InitializeProcThreadAttributeList(attributes, 2, 0, &size);
    UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed, sizeof(handed), nullptr, nullptr);
    // in the job from its first moment: one that is made first and put into it then would stay for ever if this process ended in between
    UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &job_, sizeof(job_), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput = si.StartupInfo.hStdError = says;
    si.StartupInfo.hStdInput = in;
    si.lpAttributeList = attributes;
    std::vector<std::string> words = {"--serve", "--host", "127.0.0.1", "--behind-server"};
    words.insert(words.end(), spec_.words.begin(), spec_.words.end());
    std::wstring line = wide(command_line(spec_.program, words));
    std::vector<wchar_t> environment = environment_with(L"BFUZED_LET_GO=" + std::to_wstring(reinterpret_cast<uintptr_t>(event)) + L"," + std::to_wstring(reinterpret_cast<uintptr_t>(me)));
    PROCESS_INFORMATION pi{};
    const BOOL made = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT, environment.data(), nullptr, &si.StartupInfo, &pi);
    const DWORD why = GetLastError();
    DeleteProcThreadAttributeList(attributes);
    if (!made)
        return fail(why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND ? "The engine is missing: '" + spec_.program + "'. Unpack the archive again, over this folder: your models and settings stay."
                                                                               : "Windows did not start the engine (error " + std::to_string(why) + ").");
    process_ = pi.hProcess;
    for (const HANDLE h : {pi.hThread, says, in, event, me}) CloseHandle(h);
    hold_ = reinterpret_cast<intptr_t>(hold);
    hear = reinterpret_cast<intptr_t>(ours);
    return true;
}

size_t ProcessEngine::read(intptr_t pipe, char* to, size_t room) {
    DWORD n = 0;
    return ReadFile(reinterpret_cast<HANDLE>(pipe), to, static_cast<DWORD>(room), &n, nullptr) ? n : 0;
}
void ProcessEngine::close(intptr_t pipe) { CloseHandle(reinterpret_cast<HANDLE>(pipe)); }
long long ProcessEngine::pid() const { return process_ ? static_cast<long long>(GetProcessId(process_)) : 0; }

long long ProcessEngine::wait_for_end() {
    DWORD code = 1;
    WaitForSingleObject(process_, INFINITE);
    GetExitCodeProcess(process_, &code);
    return static_cast<long long>(code);
}

void ProcessEngine::release() {
    const std::lock_guard<std::mutex> lock(hold_mu_);
    if (let_go_) SetEvent(let_go_);
    if (hold_ != -1) close(std::exchange(hold_, -1));
}

void ProcessEngine::kill() {
    release();
    if (job_) TerminateJobObject(job_, 1);
}

void ProcessEngine::close_all() {
    release();
    for (HANDLE* h : {&process_, &job_, &let_go_})
        if (*h) CloseHandle(std::exchange(*h, nullptr));
}

#else

namespace {
// "Tell me when my parent dies" means the thread that made the child, not the process. So one thread, which lives as long as this process, makes all of them.
class Maker {
public:
    static Maker& the() {
        static Maker* const m = new Maker;
        return *m;
    }
    pid_t run(const std::function<pid_t()>& f) {
        std::packaged_task<pid_t()> task(f);
        std::future<pid_t> made = task.get_future();
        {
            const std::lock_guard<std::mutex> lock(mu_);
            jobs_.push_back([&task] { task(); });
        }
        more_.notify_one();
        return made.get();
    }

private:
    Maker() {
        std::thread([this] {
            for (;;) {
                std::unique_lock<std::mutex> lock(mu_);
                more_.wait(lock, [this] { return !jobs_.empty(); });
                const std::function<void()> job = std::move(jobs_.front());
                jobs_.pop_front();
                lock.unlock();
                job();
            }
        }).detach();
    }
    std::mutex mu_;
    std::condition_variable more_;
    std::deque<std::function<void()>> jobs_;
};

}  // namespace

bool ProcessEngine::create(intptr_t& hear, std::string& err) {
    int says[2] = {-1, -1}, in[2] = {-1, -1};
    if (::pipe2(says, O_CLOEXEC) != 0) return err = "The system gives no pipe to the engine.", false;
    if (::pipe2(in, O_CLOEXEC) != 0) return ::close(says[0]), ::close(says[1]), err = "The system gives no pipe to the engine.", false;
    const std::string first = key_ + "\n";
    [[maybe_unused]] const ssize_t put = ::write(in[1], first.data(), first.size());
    std::vector<std::string> words = {spec_.program, "--serve", "--host", "127.0.0.1", "--behind-server"};
    words.insert(words.end(), spec_.words.begin(), spec_.words.end());
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    argv.push_back(nullptr);
    const pid_t parent = ::getpid();
    const bool there = ::access(spec_.program.c_str(), X_OK) == 0;
    const pid_t pid = !there ? -1 : Maker::the().run([&]() -> pid_t {
        const pid_t p = ::fork();
        if (p != 0) return p;
        // the child: only calls that a signal handler may make, until it is the engine
        ::setpgid(0, 0);                                      // Ctrl+C in the terminal is for the server, which ends the engine in order
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (::getppid() != parent) ::_exit(127);              // the server has gone in between
        ::dup2(in[0], 0), ::dup2(says[1], 1), ::dup2(says[1], 2);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    });
    ::close(in[0]), ::close(says[1]);
    if (pid < 0) {
        ::close(in[1]), ::close(says[0]);
        err = there ? "The system did not start the engine." : "The engine is missing: '" + spec_.program + "'. Unpack the archive again, over this folder: your models and settings stay.";
        return false;
    }
    pid_ = pid, hold_ = in[1], hear = says[0];
    return true;
}

size_t ProcessEngine::read(intptr_t pipe, char* to, size_t room) {
    ssize_t n = 0;
    do n = ::read(static_cast<int>(pipe), to, room);
    while (n < 0 && errno == EINTR);
    return n > 0 ? static_cast<size_t>(n) : 0;
}
void ProcessEngine::close(intptr_t pipe) { ::close(static_cast<int>(pipe)); }
long long ProcessEngine::pid() const { return pid_; }

long long ProcessEngine::wait_for_end() {
    siginfo_t who{};
    while (::waitid(P_PID, static_cast<id_t>(pid_.load()), &who, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}           // it has ended, and its number is still its own: kill() cannot meet another one
    const pid_t pid = pid_.exchange(0);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? -WTERMSIG(status) : 1;
}

void ProcessEngine::release() {
    const std::lock_guard<std::mutex> lock(hold_mu_);
    if (hold_ != -1) close(std::exchange(hold_, -1));
}

void ProcessEngine::kill() {
    release();
    if (const pid_t pid = pid_; pid > 0) ::kill(pid, SIGKILL);
}

void ProcessEngine::close_all() { release(); }

#endif

}  // namespace bfuzed
