#pragma once
// CUDA driver virtual memory: one reserved address range that physical allocations back piece by piece. A piece can be unmapped and mapped again
// (also at another address, without a copy or a free) while every address of the range stays the same. VmmArena builds on these functions.
//
// The driver API is not linked: the functions are looked up through the CUDA runtime at first use. Everything here binds to the CURRENT device
// (create and map must run with the same current device). All sizes and addresses are multiples of granularity(); that is not checked here, the
// driver rejects violations. Nothing is printed and no error text is set: the callers say what went wrong.
#include <cstdint>

namespace bfuzed::vmm {
bool supported();           // the driver functions resolved and the current device can do virtual memory management
uint64_t granularity();     // recommended allocation granularity of the current device (typically 2 MiB); 0 when unavailable

// Addresses cost nothing in a process that holds no page-locked RAM, and 6 to 8 ms a range for each GB of it that is held (Windows). So whoever will lock RAM takes one large range first; the ranges
// of reserve() are then cut out of it. Without it, or when it is used up, every range comes from the driver as it is asked for.
void set_aside(uint64_t bytes);

uint8_t* reserve(uint64_t bytes);                      // an address range of `bytes`; null on failure
void release_range(uint8_t* va, uint64_t bytes);       // gives the range back (everything in it must be unmapped)

unsigned long long create(uint64_t bytes);             // a physical allocation on the current device; 0 on failure
bool release_handle(unsigned long long handle);        // frees a physical allocation that is not mapped

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle);   // maps it at va, read-write for the current device only
bool unmap_keep(uint8_t* va, uint64_t bytes);                               // unmaps; the physical allocation stays alive for another map_handle

unsigned long long map(uint8_t* va, uint64_t bytes);                        // create + map_handle; the handle, or 0 with nothing left behind
bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle);         // unmap and free (both are always tried); true when both worked

}  // namespace bfuzed::vmm
