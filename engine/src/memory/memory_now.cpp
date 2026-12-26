#include "memory/memory_now.hpp"

#include <algorithm>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#endif

namespace bfuzed {
#ifdef _WIN32

uint64_t host_available_now() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    return std::min<uint64_t>(ms.ullAvailPhys, ms.ullAvailPageFile);
}

uint64_t host_total_now() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    return ms.ullTotalPhys;
}

namespace {
// PROCESS_MEMORY_COUNTERS_EX2 (Windows 10 1809 and later), declared here so the build does not depend on the SDK's version of psapi.h.
struct ProcessCountersEx2 {
    DWORD cb;
    DWORD PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
    SIZE_T PrivateUsage;
    SIZE_T PrivateWorkingSetSize;
    ULONG64 SharedCommitUsage;
};
}  // namespace

ProcessMemory process_memory(uint32_t process) {
    ProcessMemory m;
    const HANDLE h = process ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process) : GetCurrentProcess();
    if (!h) return m;
    ProcessCountersEx2 c2{};
    c2.cb = sizeof(c2);
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(h, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c2), sizeof(c2))) {
        m.commit = static_cast<uint64_t>(c2.PrivateUsage);
        m.private_ws = static_cast<uint64_t>(c2.PrivateWorkingSetSize);
        m.ws_valid = m.private_ws > 0;
    } else if (GetProcessMemoryInfo(h, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        m.commit = static_cast<uint64_t>(pmc.PrivateUsage);
    }
    if (process) CloseHandle(h);
    return m;
}

#else

uint64_t meminfo_bytes(const char* key) {
    std::ifstream f("/proc/meminfo");
    std::string name;
    uint64_t v = 0;
    std::string unit;
    while (f >> name >> v >> unit) {
        if (name == key) return v * 1024ull;
    }
    return 0;
}

GroupMemory own_group() {
    static const std::vector<GroupLevel> levels = [] {
        std::ifstream f("/proc/self/cgroup");
        return limited_groups("/sys/fs/cgroup", std::string(std::istreambuf_iterator<char>(f), {}));
    }();
    return group_memory(levels);
}

uint64_t host_available_now() {
    return std::min(meminfo_bytes("MemAvailable:"), own_group().room);
}

uint64_t host_total_now() { return std::min(meminfo_bytes("MemTotal:"), own_group().limit); }

ProcessMemory process_memory(uint32_t process) {
    ProcessMemory m;
    std::ifstream f("/proc/" + (process ? std::to_string(process) : std::string("self")) + "/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("RssAnon:", 0) == 0) {
            m.commit = std::strtoull(line.c_str() + 8, nullptr, 10) * 1024ull;   // anonymous resident memory: host pages only, no video memory in it
            m.private_ws = m.commit;
            m.ws_valid = m.commit > 0;
            break;
        }
    }
    return m;
}

#endif

}  // namespace bfuzed
