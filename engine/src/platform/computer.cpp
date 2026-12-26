#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define BFUZED_NVML __cdecl
#else
#include <dlfcn.h>
#define BFUZED_NVML
#endif
#include "platform/computer.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace bfuzed {
struct Computer::Driver {
    using Handle = void*;
    struct Memory { unsigned long long total, free, used; };
    struct Busy { unsigned int card, memory; };
#ifdef _WIN32
    HMODULE lib = LoadLibraryW(L"nvml.dll");                  // stays loaded
#else
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
#endif
    template <class F>
    F* find(const char* name) const {
        if (!lib) return nullptr;
#ifdef _WIN32
        return reinterpret_cast<F*>(reinterpret_cast<void*>(GetProcAddress(lib, name)));
#else
        return reinterpret_cast<F*>(dlsym(lib, name));
#endif
    }
    int(BFUZED_NVML* init)() = find<int BFUZED_NVML()>("nvmlInit_v2");
    int(BFUZED_NVML* count)(unsigned*) = find<int BFUZED_NVML(unsigned*)>("nvmlDeviceGetCount_v2");
    int(BFUZED_NVML* handle)(unsigned, Handle*) = find<int BFUZED_NVML(unsigned, Handle*)>("nvmlDeviceGetHandleByIndex_v2");
    int(BFUZED_NVML* name)(Handle, char*, unsigned) = find<int BFUZED_NVML(Handle, char*, unsigned)>("nvmlDeviceGetName");
    int(BFUZED_NVML* pci)(Handle, void*) = find<int BFUZED_NVML(Handle, void*)>("nvmlDeviceGetPciInfo_v3");
    int(BFUZED_NVML* memory)(Handle, Memory*) = find<int BFUZED_NVML(Handle, Memory*)>("nvmlDeviceGetMemoryInfo");
    int(BFUZED_NVML* busy)(Handle, Busy*) = find<int BFUZED_NVML(Handle, Busy*)>("nvmlDeviceGetUtilizationRates");
    int(BFUZED_NVML* temperature)(Handle, int, unsigned*) = find<int BFUZED_NVML(Handle, int, unsigned*)>("nvmlDeviceGetTemperature");
    int(BFUZED_NVML* power)(Handle, unsigned*) = find<int BFUZED_NVML(Handle, unsigned*)>("nvmlDeviceGetPowerUsage");
    int(BFUZED_NVML* limit)(Handle, unsigned*) = find<int BFUZED_NVML(Handle, unsigned*)>("nvmlDeviceGetEnforcedPowerLimit");
    int(BFUZED_NVML* clock)(Handle, int, unsigned*) = find<int BFUZED_NVML(Handle, int, unsigned*)>("nvmlDeviceGetClockInfo");
    int(BFUZED_NVML* bus)(Handle, int, unsigned*) = find<int BFUZED_NVML(Handle, int, unsigned*)>("nvmlDeviceGetPcieThroughput");
    int(BFUZED_NVML* reasons)(Handle, unsigned long long*) = find<int BFUZED_NVML(Handle, unsigned long long*)>("nvmlDeviceGetCurrentClocksThrottleReasons");
    int(BFUZED_NVML* version)(char*, unsigned) = find<int BFUZED_NVML(char*, unsigned)>("nvmlSystemGetDriverVersion");

    struct Card { Handle h; CardNow fixed; };
    std::vector<Card> cards;

    Driver() {
        unsigned n = 0;
        if (!init || !count || !handle || init() != 0 || count(&n) != 0) return;
        for (unsigned i = 0; i < n; ++i) {
            Card c{};
            if (handle(i, &c.h) != 0) continue;
            c.fixed.index = static_cast<int>(i);
            char text[96] = {};
            if (name && name(c.h, text, sizeof(text)) == 0) c.fixed.name = text;
            for (const char* maker : {"NVIDIA ", "GeForce "})
                if (c.fixed.name.rfind(maker, 0) == 0) c.fixed.name.erase(0, std::string(maker).size());
            char info[512] = {};                              // nvmlPciInfo_t begins with the short address (16 characters), and the long one is behind five numbers
            if (pci && pci(c.h, info) == 0) c.fixed.bus = std::string(info + 36, info + 36 + 32).c_str();
            unsigned mw = 0;
            if (limit && limit(c.h, &mw) == 0) c.fixed.power_limit = mw / 1000.0;
            cards.push_back(std::move(c));
        }
    }
};

Computer::Computer() : d_(std::make_unique<Driver>()) { processor(); }
Computer::~Computer() = default;

std::string Computer::driver() const {
    char text[96] = {};
    return d_->version && d_->version(text, sizeof(text)) == 0 ? text : "";
}

std::vector<std::pair<std::string, double>> Computer::busy() const {
    std::vector<std::pair<std::string, double>> all;
    for (const Driver::Card& c : d_->cards)
        if (Driver::Busy b{}; d_->busy && d_->busy(c.h, &b) == 0) all.emplace_back(c.fixed.bus, b.card);
    return all;
}

std::vector<CardNow> Computer::cards(bool transfers) {
    std::vector<CardNow> all;
    for (const Driver::Card& c : d_->cards) {
        CardNow now = c.fixed;
        Driver::Memory m{};
        if (d_->memory && d_->memory(c.h, &m) == 0) now.used = m.used, now.free = m.free, now.total = m.total;
        Driver::Busy b{};
        if (d_->busy && d_->busy(c.h, &b) == 0) now.load = b.card;
        unsigned v = 0;
        if (d_->temperature && d_->temperature(c.h, 0, &v) == 0) now.temperature = v;
        if (d_->power && d_->power(c.h, &v) == 0) now.power = v / 1000.0;
        if (d_->clock && d_->clock(c.h, 1, &v) == 0) now.clock = v;                       // of the shader units
        if (transfers && d_->bus) {
            if (d_->bus(c.h, 1, &v) == 0) now.to_card = v * 1024.0;                       // what the card receives
            if (d_->bus(c.h, 0, &v) == 0) now.from_card = v * 1024.0;
        }
        unsigned long long why = 0;
        if (d_->reasons && d_->reasons(c.h, &why) == 0) now.hot = (why & (0x20 | 0x40)) != 0;
        all.push_back(std::move(now));
    }
    return all;
}

std::optional<double> Computer::processor() {
    uint64_t busy = 0, all = 0;
#ifdef _WIN32
    FILETIME idle{}, kernel{}, user{};
    if (!GetSystemTimes(&idle, &kernel, &user)) return std::nullopt;
    const auto n = [](const FILETIME& t) { return static_cast<uint64_t>(t.dwHighDateTime) << 32 | t.dwLowDateTime; };
    all = n(kernel) + n(user);                                // the kernel's time holds the idle one
    busy = all - n(idle);
#else
    std::ifstream f("/proc/stat");
    std::string cpu;
    unsigned long long v[8] = {};
    if (!(f >> cpu) || cpu != "cpu") return std::nullopt;
    for (unsigned long long& x : v) f >> x;                   // user nice system idle iowait irq softirq steal
    for (const unsigned long long x : v) all += x;
    busy = all - v[3] - v[4];
#endif
    const uint64_t b = busy - busy_, a = all - all_;
    const bool first = all_ == 0;
    busy_ = busy;
    all_ = all;
    if (first || a == 0) return std::nullopt;
    return 100.0 * static_cast<double>(b) / static_cast<double>(a);
}

bool same_bus(const std::string& a, const std::string& b) {
    const auto tail = [](const std::string& s) {              // the domain is 0 on every computer such a card is built into, but written with 4 or 8 digits
        std::string t = s.size() > 7 ? s.substr(s.size() - 7) : s;
        for (char& c : t) c = static_cast<char>(c >= 'A' && c <= 'F' ? c - 'A' + 'a' : c);
        return t;
    };
    return !a.empty() && tail(a) == tail(b);
}

std::string system_name() {
#ifdef _WIN32
    struct Version { ULONG size, major, minor, build, platform; WCHAR text[128]; } v{};
    v.size = sizeof(v);
    using Get = LONG(WINAPI*)(Version*);
    const HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    const auto get = nt ? reinterpret_cast<Get>(reinterpret_cast<void*>(GetProcAddress(nt, "RtlGetVersion"))) : nullptr;
    if (!get || get(&v) != 0) return "Windows";
    return v.build >= 22000 ? "Windows 11" : "Windows " + std::to_string(v.major);
#else
    std::ifstream f("/etc/os-release");
    for (std::string line; std::getline(f, line);)
        if (line.rfind("PRETTY_NAME=", 0) == 0) {
            std::string s = line.substr(12);
            std::erase(s, '"');
            return s;
        }
    return "Linux";
#endif
}

}  // namespace bfuzed
