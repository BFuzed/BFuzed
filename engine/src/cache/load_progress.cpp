#include "cache/load_progress.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#include "util/console.hpp"

namespace bfuzed::load_progress {
namespace {
std::atomic<uint64_t> g_read{0}, g_of{0};
std::atomic<bool> g_loading{false}, g_given_up{false};
std::mutex g_mu;
std::condition_variable g_cv;
bool g_running = false;
std::thread g_teller;
uint64_t g_size = 0;                                          // of the file
double g_from = 0.0, g_to = 1.0;                              // the part of the bar that is being filled (these with g_mu)

using Clock = std::chrono::steady_clock;
struct Part { const char* what; Clock::time_point from; };

// Since this program was started.
double program_seconds() {
#ifdef _WIN32
    FILETIME made{}, none{}, now{};
    if (!GetProcessTimes(GetCurrentProcess(), &made, &none, &none, &none)) return 0;
    GetSystemTimePreciseAsFileTime(&now);
    const auto ticks = [](const FILETIME& t) { return static_cast<int64_t>(static_cast<uint64_t>(t.dwHighDateTime) << 32 | t.dwLowDateTime); };
    return std::max(0.0, static_cast<double>(ticks(now) - ticks(made)) * 1e-7);
#else
    static const Clock::time_point made = Clock::now();
    return std::chrono::duration<double>(Clock::now() - made).count();
#endif
}
#ifndef _WIN32
const double g_made = program_seconds();                      // the clock begins with the program
#endif

std::vector<Part> g_parts;                                    // the thread that puts the start together is the only one that speaks of them

}  // namespace

void begin(const std::string& model_file) {
    if (!console::behind_server()) return;
    g_loading = true;
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(model_file, ec);
    const std::lock_guard<std::mutex> lock(g_mu);
    if (ec || g_running) return;
    g_read = 0;
    g_of = g_size = size;
    g_from = g_to < 1.0 ? g_to : 0.0, g_to = 1.0;
    g_running = true;
    g_teller = std::thread([] {
        std::unique_lock<std::mutex> lk(g_mu);
        while (g_running) {
            const uint64_t read = g_read.load(), of = g_of.load();
            const bool copy = g_from > 0.0 || g_to < 1.0;     // then in shares of the whole bar
            const double share = g_from + (g_to - g_from) * (of ? std::min(1.0, static_cast<double>(read) / static_cast<double>(of)) : 0.0);
            console::detail("model file: %llu of %llu bytes read%s\n", static_cast<unsigned long long>(copy ? static_cast<uint64_t>(share * static_cast<double>(g_size)) : read),
                            static_cast<unsigned long long>(copy ? g_size : of), copy ? ", with a copy of the model" : "");
            g_cv.wait_for(lk, std::chrono::milliseconds(250));
        }
    });
}

void up_to(double share) {
    const std::lock_guard<std::mutex> lock(g_mu);
    if (g_to < 1.0) g_from = g_to;
    g_to = share;
    g_read = 0;
    g_of = g_size;
}

void less(uint64_t bytes) {
    uint64_t all = g_of.load();
    while (!g_of.compare_exchange_weak(all, all > bytes ? all - bytes : 0)) {}
}

void read(uint64_t bytes) { g_read.fetch_add(bytes, std::memory_order_relaxed); }

void give_up() { g_given_up = true; }
bool given_up() { return g_given_up.load(std::memory_order_relaxed) && g_loading.load(std::memory_order_relaxed); }

void end() {
    g_loading = false;
    {
        const std::lock_guard<std::mutex> lock(g_mu);
        if (!g_running) return;
        g_running = false;
    }
    g_cv.notify_all();
    g_teller.join();
}

void step(const char* what) {
    if (g_parts.empty()) g_parts.push_back({"the program", Clock::now() - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(program_seconds()))});
    g_parts.push_back({what, Clock::now()});
}

bool go_on(const char* what, std::string& err) {
    step(what);
    if (given_up()) err = "the start was stopped";
    return !given_up();
}

void told() {
    if (g_parts.empty()) return;
    constexpr double kShort = 0.03;
    std::string s;
    double all = 0, others = 0;
    const auto add = [&](const std::string& what, double seconds) {
        char b[24];
        std::snprintf(b, sizeof(b), " %.2f", seconds);
        s += (s.empty() ? "" : ", ") + what + b;
    };
    for (size_t i = 0; i < g_parts.size(); ++i) {
        const double t = std::chrono::duration<double>((i + 1 < g_parts.size() ? g_parts[i + 1].from : Clock::now()) - g_parts[i].from).count();
        all += t;
        if (t < kShort) others += t;
        else add(g_parts[i].what, t);
    }
    if (others > 0) add("the rest", others);
    g_parts.clear();
    console::detail("  the start took %.2f s: %s\n", all, console::ours(s));
}

bool parse(const std::string& line, uint64_t& read, uint64_t& of, bool& copy) {
    unsigned long long a = 0, b = 0;
    if (std::sscanf(line.c_str(), "model file: %llu of %llu bytes read", &a, &b) != 2) return false;
    read = a;
    of = b;
    copy = line.find(", with a copy") != std::string::npos;
    return true;
}

}  // namespace bfuzed::load_progress
