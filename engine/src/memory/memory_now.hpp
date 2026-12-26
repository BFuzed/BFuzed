#pragma once
// The memory of the computer and of this process at this moment, by the system's word alone (no CUDA). Windows: GlobalMemoryStatusEx, GetProcessMemoryInfo; Linux: /proc and the control group.
#include <cstdint>

#include "memory/host_measure.hpp"
#ifndef _WIN32
#include "memory/group_memory.hpp"
#endif

namespace bfuzed {
// Memory the machine can hand out right now: min(available physical, commit headroom; on Linux the room of the process's container); 0 if it cannot be read.
uint64_t host_available_now();

// Physical RAM of the machine (on Linux: of the process's container, when that has less); 0 if it cannot be read.
uint64_t host_total_now();

// What this process holds (memory/host_measure.hpp): its commit (Windows: the private bytes, device allocations and page-locked memory included;
// Linux: anonymous resident memory) and, where the system says, the private working set (physical pages only this process owns, page-locked ones
// included, video memory never). Zeros if it cannot be read. The RAM plan measures the engine's own host memory with it.
ProcessMemory process_memory(uint32_t process = 0);          // 0: this one

#ifndef _WIN32
uint64_t meminfo_bytes(const char* key);                      // a value of /proc/meminfo in bytes (the file counts kB); 0 when it is not there
GroupMemory own_group();                                      // the limit of the container this process runs in, if there is one (page-locked memory counts against it as any other)
#endif

}  // namespace bfuzed
