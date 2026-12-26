#ifdef _WIN32
#include "platform/os.hpp"
#include <intrin.h>
#else
#include <cpuid.h>
#include <fstream>
#include <set>
#include <utility>
#endif

#include "platform/processor.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace bfuzed {
namespace {
std::string tidy(const char* text) {                          // the makers fill their names up with blanks
    std::string s;
    for (const char* c = text; *c; ++c)
        if (*c != ' ' || (!s.empty() && s.back() != ' ')) s += *c;
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

std::string widest_vectors() {
    unsigned a = 0, b = 0, c = 0, d = 0, b7 = 0;
    uint64_t kept = 0;                                        // the registers that the system keeps for each program
#ifdef _WIN32
    int r[4];
    __cpuid(r, 1), c = static_cast<unsigned>(r[2]);
    if ((c >> 27 & 1) == 0) return {};
    __cpuidex(r, 7, 0), b7 = static_cast<unsigned>(r[1]);
    kept = _xgetbv(0);
    (void)a, (void)b, (void)d;
#else
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c >> 27 & 1) == 0 || !__get_cpuid_count(7, 0, &a, &b7, &c, &d)) return {};
    unsigned low = 0, high = 0;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    kept = static_cast<uint64_t>(high) << 32 | low;
#endif
    if ((b7 >> 16 & 1) && (kept & 0xe6) == 0xe6) return "AVX-512";
    return (b7 >> 5 & 1) && (kept & 6) == 6 ? "AVX2" : "";
}

}  // namespace

#ifdef _WIN32

ProcessorFacts processor_facts() {
    ProcessorFacts f;
    f.vectors = widest_vectors();
    int r[4] = {};
    __cpuid(r, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(r[0]) >= 0x80000004u) {
        char text[49] = {};
        for (unsigned i = 0; i < 3; ++i) {
            __cpuid(r, static_cast<int>(0x80000002u + i));
            std::memcpy(text + 16 * i, r, 16);
        }
        f.name = tidy(text);
    }
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<uint8_t> all(bytes);
    if (bytes && GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(all.data()), &bytes))
        for (DWORD at = 0; at < bytes; ++f.cores) at += reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(all.data() + at)->Size;
    f.threads = static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    return f;
}

#else

ProcessorFacts processor_facts() {
    ProcessorFacts f;
    f.vectors = widest_vectors();
    std::ifstream in("/proc/cpuinfo");
    std::set<std::pair<std::string, std::string>> cores;      // of which socket, which one
    std::string socket;
    for (std::string line; std::getline(in, line);) {
        const size_t cut = line.find(':');
        if (cut == std::string::npos) continue;
        const std::string key = tidy(line.substr(0, line.find('\t')).c_str()), value = tidy(line.substr(cut + 1).c_str());
        if (key == "processor") ++f.threads;
        else if (key == "model name" && f.name.empty()) f.name = value;
        else if (key == "physical id") socket = value;
        else if (key == "core id") cores.insert({socket, value});
    }
    f.cores = cores.empty() ? f.threads : static_cast<int>(cores.size());
    return f;
}

#endif

}  // namespace bfuzed
