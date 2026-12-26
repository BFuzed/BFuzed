#pragma once
// Reads the machine for the memory contract (memory/memory_contract.hpp): physical RAM, commit headroom, the page-lock room the OS
// grants this process, and the card's free / total memory. Windows: GlobalMemoryStatusEx, GetPerformanceInfo, DXGI.
#include <string>

#include "memory/memory_contract.hpp"
#include "memory/memory_now.hpp"

namespace bfuzed {
// `device` is the CUDA device the engine runs on (its adapter is found by LUID). `note` explains the page-lock room.
// Returns false when RAM could not be read at all (the caller then skips the RAM contract).
bool probe_host(int device, HostProbe& out, std::string& note);
// The same without the runtime. `luid`: the adapter's, null: it is not known.
bool probe_host_of(const char* luid, HostProbe& out, std::string& note);
#ifdef _WIN32
// Windows: the memory of its own card, and of RAM for its pages there, that an adapter lets this process take in all.
struct AdapterBudget { uint64_t card = 0, card_used = 0, ram = 0, ram_used = 0; };
bool adapter_budget(const char* luid, AdapterBudget& out);
#endif

// Free / total memory of the current CUDA device.
bool probe_device(DeviceProbe& out);

}  // namespace bfuzed
