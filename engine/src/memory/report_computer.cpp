// What the computer has, and how fast it moves data (memory/reports.hpp).
#include "memory/reports.hpp"

#include "cache/direct_file.hpp"
#include "config/engine_config.hpp"
#include "config/gpu_select.hpp"
#include "memory/memory_now.hpp"
#include "memory/plan_facts.hpp"
#include "memory/rates_probe.hpp"
#include "platform/cards.hpp"
#include "platform/computer.hpp"
#include "platform/file_facts.hpp"
#include "util/json_out.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <intrin.h>
#include <windows.h>
#define BFUZED_NVML __cdecl
#else
#include <cpuid.h>
#include <dlfcn.h>
#include <fstream>
#include <unistd.h>
#define BFUZED_NVML
#endif

namespace bfuzed {
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

void say(const JsonObject& o) {
    std::printf("%s\n", o.str().c_str());
    std::fflush(stdout);
}

int wrong(const std::string& why) {
    say(JsonObject()("error", why));
    return 2;
}

// ---------------------------------------------------------------------------------------------------------------------
// the cards
// ---------------------------------------------------------------------------------------------------------------------

void* nvml(const char* name) {
#ifdef _WIN32
    static const HMODULE lib = LoadLibraryW(L"nvml.dll");
    return lib ? reinterpret_cast<void*>(GetProcAddress(lib, name)) : nullptr;
#else
    static void* const lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    return lib ? dlsym(lib, name) : nullptr;
#endif
}

void* card_at(int index) {
    static const auto by = reinterpret_cast<int(BFUZED_NVML*)(unsigned, void**)>(nvml("nvmlDeviceGetHandleByIndex_v2"));
    void* h = nullptr;
    return by && by(static_cast<unsigned>(index), &h) == 0 ? h : nullptr;
}

// The link as it is now. A card that rests turns it down by itself.
bool link_now(int index, unsigned& generation, unsigned& width) {
    using Get = int(BFUZED_NVML*)(void*, unsigned*);
    static const auto gen = reinterpret_cast<Get>(nvml("nvmlDeviceGetCurrPcieLinkGeneration")), wide = reinterpret_cast<Get>(nvml("nvmlDeviceGetCurrPcieLinkWidth"));
    void* const h = card_at(index);
    return h && gen && wide && gen(h, &generation) == 0 && wide(h, &width) == 0;
}

// Why it runs slower than it could, if it does.
const char* slowed(int index) {
    using Get = int(BFUZED_NVML*)(void*, unsigned long long*);
    static const auto reasons = reinterpret_cast<Get>(nvml("nvmlDeviceGetCurrentClocksThrottleReasons"));
    unsigned long long why = 0;
    void* const h = card_at(index);
    if (!h || !reasons || reasons(h, &why) != 0) return nullptr;
    if (why & (0x20 | 0x40)) return "hot";                    // by the driver, by the card itself
    return why & (0x4 | 0x80) ? "power" : nullptr;            // its limit, a supply that cannot give more
}

Raw link_json(const gpu::GpuCard* fixed, unsigned generation, unsigned width) {
    JsonObject o;
    o("generation", generation ? std::optional<unsigned>(generation) : std::nullopt)("width", width ? std::optional<unsigned>(width) : std::nullopt);
    o("best_generation", fixed && fixed->pcie_gen ? std::optional<int>(fixed->pcie_gen) : std::nullopt)("best_width", fixed && fixed->pcie_width ? std::optional<int>(fixed->pcie_width) : std::nullopt);
    return {o.str()};
}

const char* series_of(const gpu::GpuCard& c) {
    const int cc = 10 * c.cc_major + c.cc_minor;
    return cc == 120 ? "RTX 50" : cc == 89 ? "RTX 40" : cc == 86 ? "RTX 30" : nullptr;
}

struct Holder { int card = 0; std::string name; uint64_t bytes = 0; uint32_t process = 0; };

// The programs that hold memory of the cards, the largest first.
std::vector<Holder> holders(const std::vector<CardNow>& cards) {
    std::vector<Holder> all;
#ifdef _WIN32
    static SystemCards system;                                // the driver does not say it on Windows
    system.now();
    for (const CardNow& c : cards)
        for (const CardUser& u : system.users(bus_address(c.bus))) all.push_back({c.index, u.name, u.bytes, u.processes.empty() ? 0 : u.processes.front()});
#else
    struct Process { unsigned pid; unsigned long long bytes; unsigned instance, part; };
    using List = int (*)(void*, unsigned*, Process*);
    static const List lists[] = {reinterpret_cast<List>(nvml("nvmlDeviceGetComputeRunningProcesses_v3")), reinterpret_cast<List>(nvml("nvmlDeviceGetGraphicsRunningProcesses_v3"))};
    for (const CardNow& c : cards) {
        std::map<unsigned, uint64_t> found;                   // a program that draws and computes stands in both lists with the same number
        for (const List list : lists) {
            std::vector<Process> p(128);
            unsigned n = static_cast<unsigned>(p.size());
            void* const h = card_at(c.index);
            if (!h || !list || list(h, &n, p.data()) != 0) continue;
            for (unsigned i = 0; i < n && i < p.size(); ++i)
                if (p[i].bytes != ~0ull) found[p[i].pid] = std::max<uint64_t>(found[p[i].pid], p[i].bytes);
        }
        for (const auto& [pid, bytes] : found) {
            if (bytes < 32u << 20) continue;
            std::ifstream f("/proc/" + std::to_string(pid) + "/comm");
            std::string name;
            std::getline(f, name);
            all.push_back({c.index, name.empty() ? "process " + std::to_string(pid) : name, bytes, pid});
        }
    }
#endif
    std::sort(all.begin(), all.end(), [](const Holder& a, const Holder& b) { return a.bytes > b.bytes; });
    return all;
}

// What everybody asks about the cards, in one object.
struct Cards {
    Computer computer;
    bool known = false;
    std::vector<gpu::GpuCard> fixed = gpu::read_visible_cards(known);

    const gpu::GpuCard* of(int index) const {
        const auto it = std::find_if(fixed.begin(), fixed.end(), [&](const gpu::GpuCard& c) { return c.smi == index; });
        return it == fixed.end() ? nullptr : &*it;
    }
    JsonObject json(bool transfers) {
        const std::vector<CardNow> now = computer.cards(transfers);
        JsonArray cards, held;
        for (const CardNow& c : now) {
            const gpu::GpuCard* const f = of(c.index);
            unsigned generation = 0, width = 0;
            link_now(c.index, generation, width);
            JsonObject o;
            o("index", c.index)("bus", text_or_null(bus_address(c.bus)))("name", c.name)("total", c.total)("used", c.used)("free", c.free);
            o("load", c.load)("temperature", c.temperature)("power", c.power)("power_limit", c.power_limit)("clock", c.clock)("pcie_in", c.to_card)("pcie_out", c.from_card)("slowed", slowed(c.index));
            o("supported", f ? gpu::gpu_supported(*f) : true)("series", f ? series_of(*f) : nullptr)("link", link_json(f, generation, width));
            o("memory_speed", f && f->mem_gbps > 0 ? std::optional<double>(f->mem_gbps * 1e9) : std::nullopt);
            cards(o);
        }
        for (const Holder& h : holders(now)) held(JsonObject()("card", h.card)("name", h.name)("bytes", h.bytes)("pid", h.process));
        JsonObject o;
        o("driver", text_or_null(computer.driver()))("cards", cards)("holders", held);
        o("why", now.empty() ? "no NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed)." : nullptr);
        return o;
    }
};

// True when whoever started this has closed its input, or the time is over without that: false.
class Listener {
public:
    Listener() {
        std::thread([s = state_] {
            char b[256];
            while (std::fread(b, 1, 1, stdin) == 1) {}
            { const std::lock_guard<std::mutex> lock(s->m); s->closed = true; }
            s->cv.notify_all();
        }).detach();                                          // it may read for ever: the program ends without it
    }
    bool closed_within(double seconds) {
        std::unique_lock<std::mutex> lock(state_->m);
        return state_->cv.wait_for(lock, std::chrono::duration<double>(seconds), [&] { return state_->closed; });
    }

private:
    struct State { std::mutex m; std::condition_variable cv; bool closed = false; };
    std::shared_ptr<State> state_ = std::make_shared<State>();
};

int report_cards(const std::vector<std::string>& words) {
    double every = 0;
    bool transfers = false;
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i] == "--transfers") transfers = true;
        else if (words[i] == "--every" && i + 1 < words.size()) every = std::atof(words[++i].c_str());
        else return wrong("--cards does not know '" + words[i] + "'. It takes --every <seconds> and --transfers.");
    }
    Cards cards;
    say(cards.json(transfers));
    if (every <= 0) return 0;
    for (Listener input; !input.closed_within(std::max(every, 0.1));) {
        say(cards.json(transfers));
        if (std::ferror(stdout)) break;                       // nobody reads any more
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// --check-computer
// ---------------------------------------------------------------------------------------------------------------------

std::string processor_name() {
    char text[49] = {};
    for (int i = 0; i < 3; ++i) {
        int r[4] = {};
#ifdef _WIN32
        __cpuid(r, static_cast<int>(0x80000002u + static_cast<unsigned>(i)));
#else
        __cpuid(0x80000002u + static_cast<unsigned>(i), r[0], r[1], r[2], r[3]);
#endif
        std::memcpy(text + 16 * i, r, 16);
    }
    std::string s(text), one;
    for (const char c : s) if (c != ' ' || (!one.empty() && one.back() != ' ')) one += c;                              // the makers fill them up with blanks
    while (!one.empty() && one.back() == ' ') one.pop_back();
    return one;
}

// Bytes a second that four threads copy from one place of RAM to another.
double ram_speed() {
    constexpr size_t kBytes = 64u << 20;
    constexpr int kThreads = 4;
    std::vector<std::unique_ptr<uint8_t[]>> all;
    for (int i = 0; i < 2 * kThreads; ++i) {
        all.emplace_back(new (std::nothrow) uint8_t[kBytes]);
        if (!all.back()) return 0;
        std::memset(all.back().get(), i, kBytes);             // the system gives the pages at the first touch
    }
    std::atomic<uint64_t> copied{0};
    std::vector<std::thread> t;
    const auto t0 = Clock::now();
    for (int i = 0; i < kThreads; ++i)
        t.emplace_back([&, i] {
            while (since(t0) < 0.4) std::memcpy(all[static_cast<size_t>(2 * i)].get(), all[static_cast<size_t>(2 * i + 1)].get(), kBytes), copied += kBytes;
        });
    for (std::thread& x : t) x.join();
    return static_cast<double>(copied) / since(t0);
}

// A figure that was measured, without digits nobody measured; null: there is none.
std::optional<uint64_t> whole(double v) { return v > 0 ? std::optional<uint64_t>(static_cast<uint64_t>(v)) : std::nullopt; }

// As the system writes paths.
std::string native(std::string path) {
#ifdef _WIN32
    std::replace(path.begin(), path.end(), '/', '\\');
#endif
    return path;
}

struct DriveStep {
    std::string name, folder;                                 // "D:"; the first folder that lies on it
    std::vector<std::string> uses;                            // "models", "ple", "prompt_cache"
    std::string file;                                         // that is there to be read; empty: one is written
    bool writes = false;
    files::Drive drive;
    files::DriveKind kind = files::DriveKind::Unknown;
};

// A large file under the folder, those that the engine reads around the cache of the system anyway first: reading a model file so would throw it out of there, and the next load would take longer.
std::string file_to_read(const std::string& folder) {
    namespace fs = std::filesystem;
    std::string best;
    uint64_t most = 1ull << 30;
    std::error_code none;
    const auto look = [&](const fs::path& dir) {
        for (fs::directory_iterator it(dir, none), end; !none && it != end; it.increment(none)) {
            std::error_code e;
            if (!it->is_regular_file(e)) continue;
            const std::string name = it->path().filename().string();
            const uint64_t bytes = it->file_size(e), worth = name.find("PLE") != std::string::npos ? bytes + (1ull << 40) : bytes;
            if (!e && worth > most) most = worth, best = it->path().string();
        }
    };
    look(folder);
    for (fs::directory_iterator it(folder, none), end; !none && it != end; it.increment(none))
        if (std::error_code e; it->is_directory(e)) look(it->path());
    return best;
}

struct DriveSpeed { double read = 0, small = 0, small_reads = 0, write = 0; std::string trouble; };

// Reads of `length` bytes from places all over the file, `depth` at a time, for so many seconds. How many there were; the seconds that one took at `depth` 1 are the middle one's.
uint64_t reads(DirectFile& f, uint32_t length, int depth, double seconds, double* middle = nullptr) {
    const uint64_t places = f.size() / length;
    if (!places) return 0;
    std::vector<uint8_t*> room;
    for (int i = 0; i < depth; ++i) room.push_back(static_cast<uint8_t*>(DirectFile::alloc_aligned(length)));
    std::vector<double> begun(static_cast<size_t>(depth)), took;
    uint64_t at = 0x9E3779B97F4A7C15ull, n = 0;
    std::string err;
    const auto t0 = Clock::now();
    int flying = 0;
    const auto go = [&](uint64_t slot) {
        at = at * 6364136223846793005ull + 1442695040888963407ull;
        begun[slot] = now_us();
        if (f.submit((at >> 16) % places * length, room[slot], length, slot, err)) ++flying;
    };
    for (int i = 0; i < depth && room[static_cast<size_t>(i)]; ++i) go(static_cast<uint64_t>(i));
    while (flying) {
        Completion done[64];
        const int got = f.wait(done, 64, 5000);
        if (got <= 0) break;
        for (int i = 0; i < got; ++i) {
            --flying;
            n += done[i].ok;
            if (middle) took.push_back((now_us() - begun[done[i].tag]) / 1e6);
            if (done[i].ok && since(t0) < seconds) go(done[i].tag);
        }
    }
    const double all = since(t0);
    f.close();                                                // no read lands in the buffers any more
    for (uint8_t* p : room) DirectFile::free_aligned(p);
    if (middle && !took.empty()) std::nth_element(took.begin(), took.begin() + static_cast<std::ptrdiff_t>(took.size() / 2), took.end()), *middle = took[took.size() / 2];
    return all > seconds ? static_cast<uint64_t>(static_cast<double>(n) * seconds / all) : n;
}

DriveSpeed measure(const DriveStep& d) {
    DriveSpeed s;
    std::string file = d.file, own;
    if (d.writes || file.empty()) {                           // a file of its own, a gigabyte at the most, for a second and a half
        constexpr uint64_t kMost = 1ull << 30, kLeaves = 5ull << 30;
        if (d.drive.free.value_or(0) < kMost + kLeaves) {
            if (file.empty()) return s.trouble = "there is no room for a trial on this drive", s;
        } else if (files::RawFile f; files::make_folder(d.folder) == files::Trouble::None && f.change(own = files::join(d.folder, "bfuzed-speed-test.tmp"), true) == files::Trouble::None) {
            uint8_t* const page = files::RawFile::memory(files::RawFile::kPiece);
            uint64_t at = 0, x = 88172645463325252ull;
            for (size_t i = 0; page && i + 8 <= files::RawFile::kPiece; i += 8) x ^= x << 13, x ^= x >> 7, x ^= x << 17, std::memcpy(page + i, &x, 8);                                 // nothing that a drive could pack
            const auto t0 = Clock::now();
            while (page && at < kMost && since(t0) < 1.5 && f.write(at, page, files::RawFile::kPiece)) at += files::RawFile::kPiece;
            if (at && f.flush()) s.write = static_cast<double>(at) / since(t0);
            files::RawFile::give_back(page);
        } else {
            own.clear();
            if (file.empty()) return s.trouble = "nothing can be written to its folder", s;
        }
        if (file.empty()) file = own;
    }
    std::string err;
    const auto with = [&](auto&& what) { if (DirectFile f; f.open(file, err, 64)) what(f); else s.trouble = err; };
    constexpr uint32_t kLarge = 8u << 20, kSmall = 4096;
    with([&](DirectFile& f) { s.read = static_cast<double>(reads(f, kLarge, 4, 1.0)) * kLarge; });
    with([&](DirectFile& f) { reads(f, kSmall, 1, 0.4, &s.small); });
    with([&](DirectFile& f) { s.small_reads = static_cast<double>(reads(f, kSmall, 256, 0.5)) / 0.5; });
    if (!own.empty()) std::remove(own.c_str());
    return s;
}

std::string at_speed(double bytes) {
    char b[40];
    if (bytes >= 1e9) std::snprintf(b, sizeof b, "%.1f GB/s", bytes / 1e9);
    else std::snprintf(b, sizeof b, "%.0f MB/s", bytes / 1e6);
    return b;
}

int check_computer(const std::vector<std::string>& words) {
    std::string models = config::default_path("Models"), ple, cache = config::default_path("prompt_cache");
    for (size_t i = 0; i < words.size(); ++i) {
        std::string* const to = words[i] == "--models-dir" ? &models : words[i] == "--ple" ? &ple : words[i] == "--prompt-cache-dir" ? &cache : nullptr;
        if (!to || i + 1 >= words.size()) return wrong("--check-computer does not know '" + words[i] + "'. It takes --models-dir <folder>, --ple <file> and --prompt-cache-dir <folder>.");
        *to = native(words[++i]);
    }
#ifdef _WIN32
    _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");             // the numbers of nvidia-smi
#else
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
#endif
    const auto t0 = Clock::now();
    Cards cards;
    const std::vector<CardNow> now = cards.computer.cards(false);
    std::vector<DriveStep> drives;
    const auto on_drive = [&](const std::string& path, const char* use, const std::string& folder, const std::string& file, bool writes) {
        files::Drive d;
        if (path.empty() || files::drive(path, d) != files::Trouble::None) return;
        auto it = std::find_if(drives.begin(), drives.end(), [&](const DriveStep& s) { return s.drive.id == d.id && s.drive.root == d.root; });
        if (it == drives.end()) {
            drives.push_back({d.name, folder, {}, {}, false, d, files::drive_kind(path)});
            it = drives.end() - 1;
        }
        it->uses.push_back(use);
        if (it->file.empty()) it->file = file;
        it->writes = it->writes || writes;
        if (writes) it->folder = folder;
    };
    std::error_code none;
    if (!ple.empty() && std::filesystem::is_regular_file(ple, none)) on_drive(ple, "ple", files::folder_of(ple), ple, false);
    on_drive(models, "models", models, file_to_read(models), false);
    on_drive(cache, "prompt_cache", cache, "", true);

    const auto names = [](const std::vector<std::string>& uses) {
        std::string s;
        for (const std::string& u : uses) s += (s.empty() ? "" : ", ") + (u == "ple" ? std::string("PLE") : u == "prompt_cache" ? std::string("prompt cache") : u);
        return s;
    };
    JsonArray steps;
    steps(JsonObject()("id", "computer")("text", "Computer")("seconds", 0.1));
    for (const CardNow& c : now) steps(JsonObject()("id", "card:" + std::to_string(c.index))("text", c.name + ": transfers")("seconds", 1.0));
    steps(JsonObject()("id", "ram")("text", "RAM")("seconds", 0.6));
    for (size_t i = 0; i < drives.size(); ++i) steps(JsonObject()("id", "drive:" + std::to_string(i))("text", drives[i].name + " " + names(drives[i].uses))("seconds", drives[i].writes || drives[i].file.empty() ? 4.0 : 2.2));
    say(JsonObject()("steps", steps));
    std::vector<std::string> said;
    const auto word = [&](const std::string& w) { if (!w.empty()) said.push_back(w); return text_or_null(w); };
    const auto begins = [](const std::string& id) { say(JsonObject()("begins", id)); };

    begins("computer");
    say(JsonObject()("done", "computer")("system", system_name())("processor", processor_name())("threads", std::thread::hardware_concurrency())(
        "ram", JsonObject()("total", host_total_now())("free", host_available_now())).members(cards.json(false)));

    for (const CardNow& c : now) {
        const std::string id = "card:" + std::to_string(c.index);
        begins(id);
        const gpu::GpuCard* const f = cards.of(c.index);
        JsonObject o;
        o("done", id)("index", c.index);
        int count = 0;
        if ((f && !gpu::gpu_supported(*f)) || cudaGetDeviceCount(&count) != cudaSuccess || c.index >= count || cudaSetDevice(c.index) != cudaSuccess) {
            cudaGetLastError();
            say(o("to_card", nullptr)("from_card", nullptr)("word", nullptr));
            continue;
        }
        const double best = f ? gpu::pcie_effective_gbps(f->pcie_gen, f->pcie_width) : 0;
        RatesProbeTimes times;
        const MachineRates r = probe_machine_rates("", {}, &times, best);
        unsigned generation = 0, width = 0;
        link_now(c.index, generation, width);                 // it is still awake from the copies
        const double expected = gpu::pcie_effective_gbps(static_cast<int>(generation), static_cast<int>(width));
        std::string w;
        if (f && width && f->pcie_width && 2 * static_cast<int>(width) <= f->pcie_width)
            w = "The " + c.name + " uses " + std::to_string(width) + " of " + std::to_string(f->pcie_width) + " PCIe lanes.";
        else if (expected > 0 && r.h2d_gbps > 0 && r.h2d_gbps < 0.5 * expected)
            w = "Transfers to the " + c.name + " reach " + at_speed(r.h2d_gbps * 1e9) + " of " + at_speed(expected * 1e9) + ".";
        say(o("to_card", whole(r.h2d_gbps * 1e9))("from_card", whole(r.d2h_gbps * 1e9))("link", link_json(f, generation, width))("expected", whole(expected * 1e9))("word", word(w)));
        cudaDeviceReset();
    }

    begins("ram");
    say(JsonObject()("done", "ram")("speed", whole(ram_speed()))("word", nullptr));

    for (size_t i = 0; i < drives.size(); ++i) {
        const DriveStep& d = drives[i];
        const std::string id = "drive:" + std::to_string(i);
        begins(id);
        const DriveSpeed s = measure(d);
        const auto has = [&](const char* use) { return std::find(d.uses.begin(), d.uses.end(), use) != d.uses.end(); };
        std::string w;
        if (has("ple") && (s.small > 0.002 || (s.small_reads > 0 && s.small_reads < 5000)))
            w = "The PLE lies on " + d.name + ", which answers " + std::to_string(static_cast<int>(s.small_reads)) + " small reads a second.";
        else if ((has("models") || has("ple")) && s.read > 0 && s.read < 400e6)
            w = d.name + " reads " + at_speed(s.read) + ".";
        else if (has("prompt_cache") && s.write > 0 && s.write < 150e6)
            w = d.name + " writes " + at_speed(s.write) + ".";
        JsonObject o;
        const files::DriveKind k = d.kind;
        o("done", id)("drive", d.name)("kind", d.drive.network ? "network" : k == files::DriveKind::Disk ? "disk" : k == files::DriveKind::Ssd || k == files::DriveKind::Nvme ? "ssd" : nullptr)("for", d.uses)("folder", d.folder);
        o("total", d.drive.total)("free", d.drive.free)("read", whole(s.read))("small", s.small > 0 ? Raw{json_text(s.small, 7)} : Raw{"null"})("small_reads", whole(s.small_reads))("write", whole(s.write));
        o("trouble", text_or_null(s.trouble))("word", word(w));
        say(o);
    }
    say(JsonObject()("end", true)("seconds", since(t0))("words", said));
    return 0;
}

}  // namespace

int report_computer(const std::string& what, const std::vector<std::string>& words) { return what == "--cards" ? report_cards(words) : check_computer(words); }

}  // namespace bfuzed
