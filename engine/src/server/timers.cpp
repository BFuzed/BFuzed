#include "server/timers.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <ctime>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <unistd.h>
#endif

namespace bfuzed {
double wall_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

double rule_now() {
#ifdef _WIN32
    return static_cast<double>(GetTickCount64()) / 1e3;
#else
    timespec t{};
    clock_gettime(CLOCK_BOOTTIME, &t);
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) / 1e9;
#endif
}

double rule_time(double seconds) {
    return seconds;
}

namespace {
constexpr double kDue = 0.02;                                 // so close to its time it is due: the clock of Windows moves in steps of this size

// Waits for a moment of rule_now(), or for somebody who wakes it.
class Alarm {
public:
#ifdef _WIN32
    Alarm() : wake_(CreateEventW(nullptr, FALSE, FALSE, nullptr)), timer_(CreateWaitableTimerW(nullptr, FALSE, nullptr)) {}
    ~Alarm() { CloseHandle(wake_), CloseHandle(timer_); }
    void wake() { SetEvent(wake_); }
    void wait() { WaitForSingleObject(wake_, INFINITE); }
    void wait_until(double when) {
        const double left = std::max(0.0, when - rule_now());
        // a date, because only that is seen to have passed when the computer comes out of its sleep; and a length, should somebody set the clock back
        FILETIME now;
        GetSystemTimeAsFileTime(&now);
        LARGE_INTEGER due;
        due.QuadPart = static_cast<LONGLONG>((static_cast<uint64_t>(now.dwHighDateTime) << 32) | now.dwLowDateTime) + static_cast<LONGLONG>(left * 1e7);
        SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE);
        const HANDLE both[2] = {wake_, timer_};
        WaitForMultipleObjects(2, both, FALSE, static_cast<DWORD>(std::min(left * 1e3 + 50.0, 4e9)));
        CancelWaitableTimer(timer_);
    }

private:
    HANDLE wake_, timer_;
#else
    Alarm() : wake_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)), timer_(timerfd_create(CLOCK_BOOTTIME, TFD_CLOEXEC | TFD_NONBLOCK)) {}
    ~Alarm() { ::close(wake_), ::close(timer_); }
    void wake() {
        const uint64_t one = 1;
        while (::write(wake_, &one, sizeof(one)) < 0 && errno == EINTR) {}
    }
    void wait() { look(-1); }
    void wait_until(double when) {
        itimerspec t{};
        when = std::max(when, 1e-3);
        t.it_value.tv_sec = static_cast<time_t>(when);
        t.it_value.tv_nsec = static_cast<long>((when - static_cast<double>(t.it_value.tv_sec)) * 1e9);
        timerfd_settime(timer_, TFD_TIMER_ABSTIME, &t, nullptr);
        look(timer_);
    }

private:
    void look(int timer) {
        pollfd p[2] = {{wake_, POLLIN, 0}, {timer, POLLIN, 0}};
        ::poll(p, timer >= 0 ? 2 : 1, -1);
        uint64_t n = 0;
        while (::read(wake_, &n, sizeof(n)) > 0) {}
        if (timer >= 0) while (::read(timer, &n, sizeof(n)) > 0) {}
    }
    int wake_, timer_;
#endif
};

}  // namespace

struct Timers::Impl {
    Alarm alarm;
    std::mutex mu;
    std::map<std::pair<double, Id>, std::function<void()>> list;                                            // the next one first
    Id last = 0;
    bool stop = false;
    std::thread thread;

    void run() {
        std::unique_lock<std::mutex> lock(mu);
        while (!stop) {
            if (list.empty()) {
                lock.unlock();
                alarm.wait();
                lock.lock();
                continue;
            }
            const double due = list.begin()->first.first;
            if (due - rule_now() > kDue) {
                lock.unlock();
                alarm.wait_until(due);
                lock.lock();
                continue;
            }
            std::function<void()> f = std::move(list.begin()->second);
            list.erase(list.begin());
            lock.unlock();
            f();
            f = nullptr;                                      // what it holds goes without the lock, too
            lock.lock();
        }
    }
};

Timers::Timers() : p_(std::make_unique<Impl>()) {
    p_->thread = std::thread([this] { p_->run(); });
}
Timers::~Timers() { stop(); }

Timers::Id Timers::after(double seconds, std::function<void()> f) {
    bool first = false;
    Id id = 0;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->stop) return 0;
        id = ++p_->last;
        const auto at = p_->list.emplace(std::pair(rule_now() + std::max(0.0, seconds), id), std::move(f)).first;
        first = at == p_->list.begin();
    }
    if (first) p_->alarm.wake();
    return id;
}

void Timers::cancel(Id& id) {
    if (!id) return;
    std::function<void()> f;                                  // it goes after the lock
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (const auto at = std::find_if(p_->list.begin(), p_->list.end(), [&](const auto& t) { return t.first.second == id; }); at != p_->list.end()) f = std::move(at->second), p_->list.erase(at);
    id = 0;                                                   // (the thread is left asleep: it wakes up once for nothing at the most)
}

void Timers::stop() {
    decltype(p_->list) rest;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p_->stop = true;
        rest.swap(p_->list);
    }
    p_->alarm.wake();
    if (p_->thread.joinable() && p_->thread.get_id() != std::this_thread::get_id()) p_->thread.join();
}

}  // namespace bfuzed
