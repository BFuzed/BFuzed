#pragma once
// The ring between the main card and the second ("peer") card: constants, the bit-exact layout of the pinned host block both cards
// map, the counter arithmetic and the small structs the main card's kernels use.
//
// Why a ring: GeForce cards have no peer-to-peer access on Windows. One block of pinned host memory (portable + mapped) is visible to
// both cards; every MoE layer of a decode window sends its input rows over it and gets the expert outputs back the same way.
//   publish  (main card)  : rows + header, then the doorbell word `seq` last
//   serve    (peer card)  : ingest -> the engine's expert kernels -> scatter, then the `done` word last
//   combine  (main card)  : waits (bounded) for `done`, reads the peer's rows from the block
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed::peer {
// ---- sizes (the three row constants must equal the window module's kHidden / kWinMaxT / kTopK; checked in peer_window.hpp) ----
inline constexpr int kPeerRowFloats = 2048;     // one hidden row / one expert output row
inline constexpr int kPeerMaxRows = 8;          // rows (T) of a window
inline constexpr int kPeerSlotsPerRow = 8;      // router slots per row
inline constexpr int kPeerMaxEntries = kPeerMaxRows * kPeerSlotsPerRow;   // (row, slot) result rows per ring: 64
inline constexpr int kPeerMaxGroups = 64;       // unique experts of a window
inline constexpr int kPeerMaxLayers = 48;       // entries of PeerCtl::layer_ring
inline constexpr uint32_t kPeerRelease = 0xFFFFFFFFu;            // "release" value of a word
inline constexpr unsigned long long kPeerWaitLimitNs = 200000000ull;   // default bound of a main-card wait: 200 ms

// ---- layout of the shared block ----
struct alignas(16) PeerGroupDesc {   // one expert the peer card computes, written by the planner, copied as one 16-byte unit
    int32_t slot;          // slot in the peer's arena
    uint32_t row_mask;     // bit t: row t selected this expert
    uint8_t slot_k[8];     // router slot k of the expert in row t
};
static_assert(sizeof(PeerGroupDesc) == 16, "PeerGroupDesc is a 16-byte unit");

struct alignas(16) PeerRingHdr {
    uint32_t ring;         // = the doorbell value of this ring
    uint32_t T;            // rows
    uint32_t n_groups;
    uint32_t pad;          // never written
    uint8_t peer_mask[8];  // bit k of entry t: slot (t, k) is computed by the peer
    uint8_t pad2[8];       // never written: descriptors start 16-byte aligned
    PeerGroupDesc groups[kPeerMaxGroups];
};
static_assert(sizeof(PeerRingHdr) == 1056, "header layout");

inline constexpr size_t kRingOffSeq = 0;          // doorbell: written by the main card, read by the host driver
inline constexpr size_t kRingOffDone = 128;       // written by the peer card (and by the host on loss), read by the main card
inline constexpr size_t kRingOffHeader = 256;
inline constexpr size_t kRingOffProgress = 2048;  // 4 x u32: [0] ring ingested, [1] ring scatter started, [2] [3] reserved
inline constexpr size_t kRingOffX = 4096;         // 8 rows x 2048 floats
inline constexpr size_t kRingOffRows = kRingOffX + sizeof(float) * kPeerMaxRows * kPeerRowFloats;      // 69 632
inline constexpr size_t kPeerMappedBytes = kRingOffRows + sizeof(float) * kPeerMaxEntries * kPeerRowFloats;   // 593 920
static_assert(kRingOffRows == 69632 && kPeerMappedBytes == 593920, "block layout");
static_assert(kRingOffHeader + sizeof(PeerRingHdr) <= kRingOffProgress, "header fits before the progress words");

// Pointers into the block, valid on ONE card (the main card's or the peer's own device pointer to it).
struct PeerLink {
    volatile uint32_t* seq = nullptr;
    volatile uint32_t* done = nullptr;
    PeerRingHdr* hdr = nullptr;
    float* x = nullptr;      // [8][2048] rows sent to the peer
    float* rows = nullptr;   // [64][2048] result rows, index t * 8 + k
};

inline PeerLink peer_link_at(void* base) {
    uint8_t* b = static_cast<uint8_t*>(base);
    PeerLink l;
    l.seq = reinterpret_cast<volatile uint32_t*>(b + kRingOffSeq);
    l.done = reinterpret_cast<volatile uint32_t*>(b + kRingOffDone);
    l.hdr = reinterpret_cast<PeerRingHdr*>(b + kRingOffHeader);
    l.x = reinterpret_cast<float*>(b + kRingOffX);
    l.rows = reinterpret_cast<float*>(b + kRingOffRows);
    return l;
}

// Main card's device memory, zero at creation, one per engine. The host copies the whole struct back for diagnostics.
struct PeerCtl {
    uint32_t ring;               // last ring published
    uint32_t arrive;             // arrival counter of the publish kernel (self-resetting)
    uint32_t timeouts;           // waits that gave up
    uint32_t fail[4];            // first give-up: kind, layer, ring waited for, word seen
    uint32_t layer_ring[kPeerMaxLayers];   // ring of each layer's last publish (0 = none)
};
static_assert(sizeof(PeerCtl) == 220, "PeerCtl layout");
// fail[0] kinds
inline constexpr uint32_t kPeerFailNoRing = 1;     // a layer has peer slots but published no ring
inline constexpr uint32_t kPeerFailTimeout = 2;    // the wait ran out
inline constexpr uint32_t kPeerFailReleased = 3;   // the done word carried the release value

// ---- counters (host and device) ----
// "a is at or past b", safe over wrap-around: the signed 32-bit reading of (a - b) is not negative.
__host__ __device__ inline bool ring_reached(uint32_t a, uint32_t b) { return static_cast<int32_t>(a - b) >= 0; }
// The ring after r. 0 means "no ring" and 0xFFFFFFFF means "release", so the counter skips both.
__host__ __device__ inline uint32_t next_ring(uint32_t r) { return r >= 0xFFFFFFFEu ? 1u : r + 1u; }

// Makes `device` current for a scope (when it is not negative and not the current one) and restores the previous one.
class OnDevice {
public:
    explicit OnDevice(int device) {
        int cur = -1;
        if (device >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device && cudaSetDevice(device) == cudaSuccess) prev_ = cur;
    }
    ~OnDevice() {
        if (prev_ >= 0) cudaSetDevice(prev_);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;

private:
    int prev_ = -1;
};

}  // namespace bfuzed::peer
