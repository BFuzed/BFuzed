#pragma once
// Device-side helpers shared by the ring kernels (peer_window.cu) and the ping kernels (peer_ping.cu). Internal to the peer module.
#include <cuda_runtime.h>
#include <cstdint>

#include "peer/peer_ring.hpp"

namespace bfuzed::peer::dev {
// The GPU's global timer in nanoseconds.
__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spin until `*done` has reached `ring`, giving up after `wait_ns`. Each pass sleeps about 32 ns; every 64th pass reads the timer (the first
// reading is the start time). `seen` is the last value of the word. Returns true when it timed out. The release value ends the wait at once
// as well (it is not a ring number, so the wrap-around order cannot recognise it for the rings below 0x80000000): the caller tells the two
// ways out apart by `seen`.
__device__ __forceinline__ bool wait_for_done(const volatile uint32_t* done, uint32_t ring, unsigned long long wait_ns, uint32_t& seen) {
    uint32_t pass = 0;
    unsigned long long start = 0;
    for (;;) {
        seen = *done;
        if (seen == kPeerRelease || ring_reached(seen, ring)) return false;
        __nanosleep(32);
        if ((++pass & 63u) == 0) {
            const unsigned long long t = now_ns();
            if (start == 0) start = t;
            else if (t - start > wait_ns) return true;
        }
    }
}

// Count a give-up in the main card's control block; the first one keeps its description.
__device__ __forceinline__ void note_give_up(PeerCtl* ctl, uint32_t kind, uint32_t layer, uint32_t ring, uint32_t seen) {
    const uint32_t before = atomicAdd(&ctl->timeouts, 1u);
    if (before == 0) {
        volatile uint32_t* f = ctl->fail;
        f[0] = kind;
        f[1] = layer;
        f[2] = ring;
        f[3] = seen;
    }
}

}  // namespace bfuzed::peer::dev
