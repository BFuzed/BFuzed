// Machine probes for the memory contract. The page-lock room: Windows bounds page-locked memory by the DXGI non-local (shared) video
// memory budget of the adapter, minus what is in use, minus a reserve of max(budget / 20, 1 GiB).

#include "memory/memory_probe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace bfuzed {
namespace {
uint64_t pin_reserve(uint64_t budget) { return std::max<uint64_t>(budget / 20, 1ull << 30); }

#ifdef _WIN32
}  // namespace

// DXGI is loaded at run time so the engine does not link dxgi.lib.
bool adapter_budget(const char* luid, AdapterBudget& out) {
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    HMODULE lib = LoadLibraryW(L"dxgi.dll");
    if (!lib) return false;
    const auto create = reinterpret_cast<Create>(GetProcAddress(lib, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (!create || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return false;
    bool found = false;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (factory->EnumAdapters1(i, &adapter) != S_OK) break;
        DXGI_ADAPTER_DESC1 desc{};
        IDXGIAdapter3* adapter3 = nullptr;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, luid, 8) == 0 &&
            SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3)))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{}, own{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)) && SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &own))) {
                out = {own.Budget, own.CurrentUsage, info.Budget, info.CurrentUsage};
                found = true;
            }
            adapter3->Release();
        }
        adapter->Release();
        if (found) break;
    }
    factory->Release();
    return found;
}

namespace {
bool dxgi_pin_room(const char* luid, uint64_t& allowance, std::string& note) {
    AdapterBudget b;
    if (!luid || !adapter_budget(luid, b)) return false;
    const uint64_t reserve = pin_reserve(b.ram);
    const uint64_t free_b = b.ram > b.ram_used ? b.ram - b.ram_used : 0;
    allowance = free_b > reserve ? free_b - reserve : 0;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "DXGI non-local budget %.2f GiB, in use %.2f GiB, reserve %.2f GiB",
                  static_cast<double>(b.ram) / (1 << 30) / 1.0, static_cast<double>(b.ram_used) / (1 << 30),
                  static_cast<double>(reserve) / (1 << 30));
    note = buf;
    return true;
}
#endif
}  // namespace

bool probe_host(int device, HostProbe& out, std::string& note) {
#ifdef _WIN32
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) return probe_host_of(prop.luid, out, note);
    cudaGetLastError();
#endif
    return probe_host_of(nullptr, out, note);
}

#ifdef _WIN32
bool probe_host_of(const char* luid, HostProbe& out, std::string& note) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    HostProbe h;
    h.total = ms.ullTotalPhys;
    h.avail_phys = ms.ullAvailPhys;
    // ullAvailPageFile is what this process can still commit (never above the system-wide headroom).
    h.avail_commit = ms.ullAvailPageFile;
    h.pin_room = UINT64_MAX;
    if (uint64_t room = 0; dxgi_pin_room(luid, room, note)) h.pin_room = room;
    if (h.pin_room == UINT64_MAX) {
        // The OS did not say: the conservative heuristic of the reference engines (half of RAM minus 8 GiB).
        const uint64_t g8 = 8ull << 30;
        h.pin_room = std::max<uint64_t>(h.total / 2 > g8 ? h.total / 2 - g8 : 0, 1ull << 30);
        note = "page-lock room unknown: heuristic half of RAM - 8 GiB";
    }
    out = h;
    return true;
}

#else
// Linux has no video-memory budget bounding page-locked memory (CUDA pinned memory is not limited by RLIMIT_MEMLOCK): the room is what the
// kernel calls available, minus the same reserve as on Windows. In a container both are bounded by its limit.
bool probe_host_of(const char* /*luid*/, HostProbe& out, std::string& note) {
    HostProbe h;
    const GroupMemory group = own_group();
    h.total = std::min(meminfo_bytes("MemTotal:"), group.limit);
    h.avail_phys = std::min(meminfo_bytes("MemAvailable:"), group.room);
    if (h.total == 0) return false;
    h.avail_commit = std::min(h.avail_phys + meminfo_bytes("SwapFree:"), group.room);
    const uint64_t reserve = pin_reserve(h.total);
    h.pin_room = h.avail_phys > reserve ? h.avail_phys - reserve : 0;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "Linux: MemAvailable %.2f GiB, reserve %.2f GiB", static_cast<double>(h.avail_phys) / (1 << 30), static_cast<double>(reserve) / (1 << 30));
    note = buf;
    if (group.limit != UINT64_MAX) {
        std::snprintf(buf, sizeof(buf), ", the container's limit is %.2f GiB", static_cast<double>(group.limit) / (1 << 30));
        note += buf;
    }
    out = h;
    return true;
}

#endif

bool probe_device(DeviceProbe& out) {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    out.free = f;
    out.total = t;
    return true;
}

}  // namespace bfuzed
