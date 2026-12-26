#include "platform/slept.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <powrprof.h>
#pragma comment(lib, "powrprof.lib")
#else
#include <cerrno>
#include <ctime>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
constexpr double kShort = 1;                                  // seconds: the two clocks are read one behind the other, and a tick of one of them is 16 ms

}  // namespace

double slept_so_far() {
    double s = 0;
#ifdef _WIN32
    ULONGLONG awake = 0;                                      // in 100 ns; stands still while the computer sleeps
    QueryUnbiasedInterruptTime(&awake);
    s = static_cast<double>(GetTickCount64()) / 1e3 - static_cast<double>(awake) / 1e7;
#else
    timespec all{}, awake{};
    clock_gettime(CLOCK_MONOTONIC, &awake);
    clock_gettime(CLOCK_BOOTTIME, &all);
    s = static_cast<double>(all.tv_sec - awake.tv_sec) + static_cast<double>(all.tv_nsec - awake.tv_nsec) / 1e9;
#endif
    return s;
}

struct SleepWatch::Impl {
    std::function<void()> woke;
    std::atomic<double> last{slept_so_far()};

    void tell() const { if (woke) woke(); }

#ifdef _WIN32
    HPOWERNOTIFY held = nullptr;
    static ULONG CALLBACK heard(PVOID self, ULONG type, PVOID) {
        if (type == PBT_APMRESUMEAUTOMATIC || type == PBT_APMRESUMESUSPEND) static_cast<Impl*>(self)->tell();
        return 0;
    }
    void begin() {
        DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS p{heard, this};
        if (PowerRegisterSuspendResumeNotification(DEVICE_NOTIFY_CALLBACK, &p, &held) != ERROR_SUCCESS) held = nullptr;                                                // then the clocks alone tell
    }
    void end() { if (held) PowerUnregisterSuspendResumeNotification(held); }
#else
    // A timer that is never due, but for this: the kernel cancels it when the clock of the day jumps, which it does behind every sleep.
    int timer = -1, stop = -1;
    std::thread thread;
    void begin() {
        timer = timerfd_create(CLOCK_REALTIME, TFD_CLOEXEC | TFD_NONBLOCK), stop = eventfd(0, EFD_CLOEXEC);
        if (timer < 0 || stop < 0) return;
        thread = std::thread([this] {
            for (;;) {
                itimerspec never{};
                never.it_value.tv_sec = static_cast<time_t>(1) << 40;
                if (timerfd_settime(timer, TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET, &never, nullptr) != 0) return;
                pollfd p[2] = {{timer, POLLIN, 0}, {stop, POLLIN, 0}};
                if (poll(p, 2, -1) < 0 && errno != EINTR) return;
                if (p[1].revents) return;
                uint64_t n = 0;
                if (read(timer, &n, sizeof n) < 0 && errno == ECANCELED && slept_so_far() - last > kShort) tell();
            }
        });
    }
    void end() {
        const uint64_t one = 1;
        if (thread.joinable()) { [[maybe_unused]] const auto n = write(stop, &one, sizeof one); thread.join(); }
        if (timer >= 0) close(timer);
        if (stop >= 0) close(stop);
    }
#endif

    void play() {}
    void stop_playing() {}
};

SleepWatch::SleepWatch(std::function<void()> woke) : p_(std::make_unique<Impl>()) {
    p_->woke = std::move(woke);
    p_->begin();
    p_->play();
}
SleepWatch::~SleepWatch() {
    p_->stop_playing();
    p_->end();
}

double SleepWatch::since_last() {
    const double now = slept_so_far(), d = now - p_->last.exchange(now);
    return d > kShort ? d : 0;
}

}  // namespace bfuzed
