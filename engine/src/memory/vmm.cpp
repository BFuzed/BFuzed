// CUDA driver virtual memory through entry points looked up at run time (vmm.hpp).
#include "memory/vmm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <iterator>
#include <map>
#include <mutex>

namespace bfuzed::vmm {
namespace {
using FnDeviceGet = CUresult(CUDAAPI*)(CUdevice*, int);
using FnDeviceGetAttribute = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
using FnGetGranularity = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
using FnAddressReserve = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
using FnAddressFree = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
using FnSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

struct Driver {
    FnDeviceGet device_get = nullptr;
    FnDeviceGetAttribute device_attr = nullptr;
    FnGetGranularity granularity = nullptr;
    FnAddressReserve address_reserve = nullptr;
    FnAddressFree address_free = nullptr;
    FnMemCreate mem_create = nullptr;
    FnMemRelease mem_release = nullptr;
    FnMemMap mem_map = nullptr;
    FnMemUnmap mem_unmap = nullptr;
    FnSetAccess set_access = nullptr;
    bool complete = false;   // all ten resolved
};

// One entry point from the CUDA runtime's driver query; any failure clears the runtime's sticky error and yields null.
void* find(const char* name) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult how = cudaDriverEntryPointSymbolNotFound;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &how);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, &how);
#endif
    if (e != cudaSuccess || how != cudaDriverEntryPointSuccess || fn == nullptr) {
        cudaGetLastError();
        return nullptr;
    }
    return fn;
}

const Driver& driver() {
    static Driver d;
    static std::once_flag once;
    std::call_once(once, [] {
        d.device_get = reinterpret_cast<FnDeviceGet>(find("cuDeviceGet"));
        d.device_attr = reinterpret_cast<FnDeviceGetAttribute>(find("cuDeviceGetAttribute"));
        d.granularity = reinterpret_cast<FnGetGranularity>(find("cuMemGetAllocationGranularity"));
        d.address_reserve = reinterpret_cast<FnAddressReserve>(find("cuMemAddressReserve"));
        d.address_free = reinterpret_cast<FnAddressFree>(find("cuMemAddressFree"));
        d.mem_create = reinterpret_cast<FnMemCreate>(find("cuMemCreate"));
        d.mem_release = reinterpret_cast<FnMemRelease>(find("cuMemRelease"));
        d.mem_map = reinterpret_cast<FnMemMap>(find("cuMemMap"));
        d.mem_unmap = reinterpret_cast<FnMemUnmap>(find("cuMemUnmap"));
        d.set_access = reinterpret_cast<FnSetAccess>(find("cuMemSetAccess"));
        d.complete = d.device_get && d.device_attr && d.granularity && d.address_reserve && d.address_free && d.mem_create && d.mem_release &&
                     d.mem_map && d.mem_unmap && d.set_access;
    });
    return d;
}

int current_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return dev;
}

// pinned device memory on the current device
CUmemAllocationProp property() {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = current_device();
    return p;
}

// What set_aside() has taken: its bounds, and the free ranges in it by address. The range itself goes with the process.
std::mutex g_aside_mu;
std::map<uint8_t*, uint64_t> g_aside;
uint8_t *g_aside_from = nullptr, *g_aside_to = nullptr;

}  // namespace

bool supported() {
    const Driver& d = driver();
    if (!d.complete) return false;
    CUdevice dev;
    if (d.device_get(&dev, current_device()) != CUDA_SUCCESS) return false;
    int v = 0;
    if (d.device_attr(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS) return false;
    return v != 0;
}

uint64_t granularity() {
    const Driver& d = driver();
    if (!d.complete) return 0;
    const CUmemAllocationProp prop = property();
    size_t g = 0;
    if (d.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return static_cast<uint64_t>(g);
}

void set_aside(uint64_t bytes) {
    const Driver& d = driver();
    constexpr uint64_t kPiece = 2u << 20;                     // the driver takes whole pieces only
    bytes = (bytes + kPiece - 1) / kPiece * kPiece;
    const std::lock_guard<std::mutex> lock(g_aside_mu);
    if (!d.complete || g_aside_from || bytes == 0) return;
    CUdeviceptr p = 0;
    if (d.address_reserve(&p, static_cast<size_t>(bytes), 0, 0, 0) != CUDA_SUCCESS) return;
    g_aside_from = reinterpret_cast<uint8_t*>(p);
    g_aside_to = g_aside_from + bytes;
    g_aside[g_aside_from] = bytes;
}

uint8_t* reserve(uint64_t bytes) {
    const Driver& d = driver();
    if (!d.complete) return nullptr;
    {
        const std::lock_guard<std::mutex> lock(g_aside_mu);
        for (auto it = g_aside.begin(); it != g_aside.end(); ++it) {
            if (it->second < bytes) continue;
            uint8_t* const at = it->first;
            const uint64_t left = it->second - bytes;
            g_aside.erase(it);
            if (left) g_aside[at + bytes] = left;
            return at;
        }
    }
    CUdeviceptr p = 0;
    if (d.address_reserve(&p, static_cast<size_t>(bytes), 0, 0, 0) != CUDA_SUCCESS) return nullptr;
    return reinterpret_cast<uint8_t*>(p);
}

void release_range(uint8_t* va, uint64_t bytes) {
    const Driver& d = driver();
    if (!d.complete || va == nullptr || bytes == 0) return;
    const std::lock_guard<std::mutex> lock(g_aside_mu);
    if (va < g_aside_from || va >= g_aside_to) {
        d.address_free(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes));
        return;
    }
    auto it = g_aside.emplace(va, bytes).first;               // back among the free ones, in one piece with its neighbours
    if (const auto next = std::next(it); next != g_aside.end() && it->first + it->second == next->first) it->second += next->second, g_aside.erase(next);
    if (it != g_aside.begin())
        if (const auto before = std::prev(it); before->first + before->second == it->first) before->second += it->second, g_aside.erase(it);
}

unsigned long long create(uint64_t bytes) {
    const Driver& d = driver();
    if (!d.complete) return 0;
    const CUmemAllocationProp prop = property();
    CUmemGenericAllocationHandle h = 0;
    if (d.mem_create(&h, static_cast<size_t>(bytes), &prop, 0) != CUDA_SUCCESS) return 0;
    return static_cast<unsigned long long>(h);
}

bool release_handle(unsigned long long h) {
    const Driver& d = driver();
    if (!d.complete || h == 0) return false;
    return d.mem_release(static_cast<CUmemGenericAllocationHandle>(h)) == CUDA_SUCCESS;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long h) {
    const Driver& d = driver();
    if (!d.complete || h == 0) return false;
    const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(va);
    if (d.mem_map(at, static_cast<size_t>(bytes), 0, static_cast<CUmemGenericAllocationHandle>(h), 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = current_device();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (d.set_access(at, static_cast<size_t>(bytes), &access, 1) != CUDA_SUCCESS) {
        d.mem_unmap(at, static_cast<size_t>(bytes));   // undo: the handle stays with the caller
        return false;
    }
    return true;
}

bool unmap_keep(uint8_t* va, uint64_t bytes) {
    const Driver& d = driver();
    if (!d.complete) return false;
    return d.mem_unmap(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes)) == CUDA_SUCCESS;
}

unsigned long long map(uint8_t* va, uint64_t bytes) {
    const unsigned long long h = create(bytes);
    if (h == 0) return 0;
    if (!map_handle(va, bytes, h)) {
        release_handle(h);
        return 0;
    }
    return h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long h) {
    const Driver& d = driver();
    if (!d.complete || h == 0) return false;
    const bool unmapped = d.mem_unmap(reinterpret_cast<CUdeviceptr>(va), static_cast<size_t>(bytes)) == CUDA_SUCCESS;
    const bool released = d.mem_release(static_cast<CUmemGenericAllocationHandle>(h)) == CUDA_SUCCESS;   // always tried
    return unmapped && released;
}

}  // namespace bfuzed::vmm
