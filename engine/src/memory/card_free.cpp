// What is free on a card (memory/card_free.hpp).
#include "memory/card_free.hpp"

#include "platform/os.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <dxgi1_4.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
#ifdef _WIN32
#define BFUZED_NVML __cdecl
void* symbol(const char* name) {
    static const HMODULE lib = LoadLibraryW(L"nvml.dll");     // stays loaded
    return lib ? reinterpret_cast<void*>(GetProcAddress(lib, name)) : nullptr;
}
#else
#define BFUZED_NVML
void* symbol(const char* name) {
    static void* const lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    return lib ? dlsym(lib, name) : nullptr;
}
#endif

constexpr int kCards = 16;

void* nvml_card(int device) {                                 // null: the driver's library does not know it
    static const auto init = reinterpret_cast<int(BFUZED_NVML*)()>(symbol("nvmlInit_v2"));
    static const auto by_bus = reinterpret_cast<int(BFUZED_NVML*)(const char*, void**)>(symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    static const bool ready = init && by_bus && init() == 0;
    static void* card[kCards] = {};                           // a race fills in the same handle
    if (!ready || device < 0 || device >= kCards) return nullptr;
    if (!card[device]) {
        void* h = nullptr;
        const std::string bus = card_address(device);
        if (bus.empty() || by_bus(bus.c_str(), &h) != 0) return nullptr;
        card[device] = h;
    }
    return card[device];
}

// The driver's count of a card's free memory.
bool nvml_free(int device, uint64_t& free_bytes) {
    static const auto memory = reinterpret_cast<int(BFUZED_NVML*)(void*, unsigned long long*)>(symbol("nvmlDeviceGetMemoryInfo"));
    void* const card = nvml_card(device);
    unsigned long long m[3] = {};                             // nvmlMemory_t: total, free, used
    if (!card || !memory || memory(card, m) != 0 || m[0] == 0) return false;
    free_bytes = m[1];
    return true;
}

#ifdef _WIN32
// The adapter of a card, for the graphics kernel's count of what this process holds there; null: none fits.
IDXGIAdapter3* adapter(int device) {
    static IDXGIAdapter3* found[kCards] = {};                 // they stay
    static bool asked[kCards] = {};
    if (device < 0 || device >= kCards) return nullptr;
    if (asked[device]) return found[device];
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    const HMODULE lib = LoadLibraryW(L"dxgi.dll");
    const auto create = lib ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(lib, "CreateDXGIFactory1"))) : nullptr;
    IDXGIFactory1* factory = nullptr;
    if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        IDXGIAdapter1* a = nullptr;
        for (UINT i = 0; !found[device] && factory->EnumAdapters1(i, &a) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, p.luid, sizeof d.AdapterLuid) == 0) a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&found[device]));
            a->Release();
        }
        factory->Release();
    }
    asked[device] = true;
    return found[device];
}
#endif

}  // namespace

#ifdef _WIN32
bool driver_pages() { return true; }
#else
bool driver_pages() {
    static const bool wsl = [] {
        char line[256] = {};
        std::FILE* f = std::fopen("/proc/sys/kernel/osrelease", "rb");
        if (!f) return false;
        const size_t n = std::fread(line, 1, sizeof line - 1, f);
        std::fclose(f);
        line[n] = 0;
        return std::strstr(line, "icrosoft") != nullptr;
    }();
    return wsl;
}
#endif

std::string card_address(int device) {
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, device) != cudaSuccess) { cudaGetLastError(); return {}; }
    return bus;
}

uint64_t card_held(int device) {
#ifdef _WIN32
    IDXGIAdapter3* const a = adapter(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO m{};
    return a && SUCCEEDED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m)) ? m.CurrentUsage : 0;
#else
    struct Process { unsigned pid; unsigned long long bytes; unsigned instance, part; };
    using List = int (*)(void*, unsigned*, Process*);
    static const auto newer = reinterpret_cast<List>(symbol("nvmlDeviceGetComputeRunningProcesses_v3"));
    static const auto older = reinterpret_cast<List>(symbol("nvmlDeviceGetComputeRunningProcesses_v2"));
    const List list = newer ? newer : older;
    void* const card = nvml_card(device);
    std::vector<Process> p(64);
    unsigned n = static_cast<unsigned>(p.size());
    if (!card || !list || list(card, &n, p.data()) != 0) return 0;
    for (unsigned i = 0; i < n && i < p.size(); ++i)
        if (p[i].pid == static_cast<unsigned>(getpid()) || n == 1) return p[i].bytes == ~0ull ? 0 : p[i].bytes;      // in a container the driver writes other numbers for the processes: one alone is this one
    return 0;
#endif
}

bool card_free(CardFree& f) {
    size_t free = 0, total = 0;
    int device = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess) { cudaGetLastError(); return false; }
    f.own = f.card = free;
    f.total = total;
    f.pages = driver_pages() && nvml_free(device, f.card);    // without the driver's count: as if it did not move memory
    return true;
}

}  // namespace bfuzed
