#pragma once
// Types shared by everything that holds slots of the VRAM pool (memory/vram_pool.hpp): who owns a slot, whether its address may
// change, and how a holder learns that a slot of its was moved.
#include <cuda_runtime.h>

#include <cstdint>

namespace bfuzed {
using OwnerId = uint32_t;   // 0 = none

enum class Placement {
    Movable,   // addresses are published through device tables the holder can rewrite: the slot may be moved by a resize
    Fixed,     // addresses are baked or cached by the holder: the slot never changes address
};

struct SlotMove {
    uint8_t* from;   // one whole slot (the pool's stride)
    uint8_t* to;
};

// Implemented by every Movable holder. Called inside a layout write with the device quiet, after the slot contents were copied
// device to device. The holder rewrites every pointer it keeps that lies in a moved slot (host copies and the device tables it
// publishes) with stream-ordered copies on `s`.
class PoolRelocatable {
public:
    virtual ~PoolRelocatable() = default;
    virtual void on_slots_moved(const SlotMove* moves, int n, cudaStream_t s) = 0;
};

}  // namespace bfuzed
