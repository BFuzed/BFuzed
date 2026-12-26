#pragma once
// Runtime integrity scrub. This PC has non-ECC RAM that flips bits (observed: 4 bits in one 64-byte line of expert (39,193)
// AFTER it passed its load checksum). The scrub finds such damage while the engine runs and repairs it from the model file.
//
// What it covers (ground truth = the sidecar, weights/f16sum.hpp, written once from the pack file):
//   RAM tier      every pinned expert slot of the exclusive tiers (also the stale-valid copies, which can become live again):
//                 a low-priority host thread, CRC32C against sums.experts[gid].
//   VRAM experts  a GPU slice per cycle (one expert slot) on a lowest-priority stream.
//   Dense weights a GPU slice (1 MiB) per cycle; a tensor is compared when its last slice is done.
//                 Tensors stored verbatim in VRAM (kept-compressed Dense16 blobs, raw BF16) are compared with sums.dense.
//                 Tensors the loader decoded (raw twins) or merged LoRA adapters into and the HCC copies have no sidecar CRC: their reference CRC is taken at
//                 start() (see `derived_*` in the stats; a flip between the upload and start() is not caught).
//   PLE row cache see PleCacheView (optional; verifies cached rows against the file).
//
// A mismatch is never "fixed" in place while the engine runs: the scrub re-reads the blob from the model file with direct I/O,
// verifies it against the sidecar, logs the event (gid, slot, first byte, differing bits) and queues a repair. The engine calls
// apply_repairs() at a quiescent point (all streams drained), where the device state is consistent and a slot can be rewritten
// safely. repair_pending() is one relaxed atomic load, so the check costs nothing between windows.
//
// Contract with the engine: start() after the expert cache is initialised (device mode may be on),
// stop() before the cache or the model is released.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "memory/scrub_pass.hpp"

namespace bfuzed {
struct LoadedModel;
class ExpertCache;

// ---- CRC32C (Castagnoli, the polynomial of weights/f16sum) arithmetic over GF(2): host reference + device mirror ----
namespace crcmath {
uint32_t mul(uint32_t a, uint32_t b);                  // a * b mod P (reflected representation)
uint32_t x_pow8(uint64_t nbytes);                      // x^(8 * nbytes) mod P
uint32_t shift(uint32_t reg, uint64_t nbytes);         // reg * x^(8 * nbytes): the register after nbytes ZERO bytes
// Register (init 0xFFFFFFFF, no final xor) after the n bytes whose init-0 register is `raw0`.
uint32_t reg_from_raw0(uint32_t raw0, uint64_t n);
}  // namespace crcmath

struct ScrubOptions {
    bool enabled = true;                  // on by default; off = start() does nothing
    Activity* activity = nullptr;         // whether requests run; null: always
    std::function<void()> wake;           // the engine's thread may be asleep: a damaged copy waits for apply_repairs(), or the check has come to rest. Called from the scrub threads
    // RAM tier: target wall time of one full pass. The thread sleeps so that the pass is not faster than this: the slower, the less of the memory's
    // bandwidth it takes from the engine.
    double ram_pass_seconds = 60.0;
    int ram_core = -1;                    // logical core for the RAM thread (-1 = the OS decides; background priority either way)
    // GPU: slices launched per second (one expert slot or one dense chunk each), and blocks per slice. The cost is the time a scrub block HOLDS an
    // SM that a full-grid decode kernel needs (stream priority does not preempt running blocks), so slices must be SHORT and WIDE: many blocks for a few
    // microseconds instead of a few blocks for many. Defaults: 250 slices/s, one dense slice every 8th turn: a pass over a full card takes well under a minute.
    int gpu_slices_per_s = 250;
    int gpu_blocks = 36;
    int dense_turn_every = 8;
    uint32_t dense_slice_bytes = 4u << 20;
    bool scrub_ram = true, scrub_vram = true, scrub_dense = true;
    // Event sink, one complete line per call (no trailing newline); without one the lines are details (util/console.hpp), and a repair is told to the user.
    // Called from the scrub threads and apply_repairs().
    std::function<void(const std::string&)> on_event;
};

struct ScrubStats {
    uint64_t ram_bytes = 0, ram_passes = 0, ram_slots = 0;
    uint64_t vram_bytes = 0, vram_slots = 0, vram_passes = 0;
    uint64_t dense_bytes = 0, dense_tensors = 0, dense_passes = 0;
    uint64_t ple_rows = 0;
    uint64_t mismatches = 0;             // stable mismatches that were confirmed against the file
    uint64_t transient = 0;              // mismatches that vanished on re-check (slot rewritten while it was read)
    uint64_t events = 0;                 // event lines written for damage (persistent + logged transient)
    uint64_t events_transient = 0;       // ... of which the damage was gone (or kept changing) at the re-read
    uint64_t pending = 0;                // confirmed, repair queued, not applied yet
    uint64_t ple_passes = 0;
    uint64_t repairs = 0;                // repaired and verified
    uint64_t unrepaired = 0;             // confirmed, but not repairable (see the event log)
    uint64_t derived_dense = 0;          // dense tensors checked against a start()-time reference instead of the sidecar
    uint64_t file_reads_before_start = 0;   // model-file reads of the scrub before start() (dense table, zero-padding pass: 0 when the pad stamp is valid)
    uint64_t file_reads_since_start = 0;    // ... between start() and stop(): only the investigation / repair of a SUSPECT copy (a stable CRC mismatch) reads the file; 0 when no suspect arises
    uint64_t layout_discards = 0;           // reads dropped because an ExpertCache layout write (epoch) overlapped them: the seqlock at work, not events
    uint64_t activity_retries = 0;          // slot reads thrown away and repeated because the expert cache was changing slots (planner / fill / write-back in flight): not events
    uint64_t activity_skipped = 0;          // slots given up for one pass because the cache never went quiet (the next pass looks again)
    uint64_t stale_ignored = 0;             // suspects whose content was far (>1% of the bits) from the file blob: slot relabelled under the scrub, ignored
    double ram_pass_s = 0, vram_pass_s = 0, dense_pass_s = 0;   // last full-pass wall times
};

// Optional PLE row cache (ple_direct.cpp owns it). The PLE file carries only a table-wide SHA-256, no per-row checksum,
// and re-reading 512 B per cached row would take SSD IOPS the PLE prefetch needs. So the cache keeps a shadow CRC32C of every row, taken
// when the row enters it (from the SSD read), and check_slot() compares the cached bytes with it under the cache's own lock. A damaged
// row is dropped from the cache (the next lookup re-reads it from the file), so repair needs no quiescent point.
struct PleCacheView {
    size_t capacity = 0;                                            // slots
    // 0 = empty slot, 1 = row verified, 2 = row damaged (already dropped from the cache). Thread-safe against the PLE reader.
    // On 2 the cache also reports the CRC32C it expected and the 256 damaged bytes (either pointer may be null), which lets the scrub
    // name the flipped bits (CRC32C locates any 1- or 2-bit damage of a 256-byte row).
    std::function<int(size_t slot, uint32_t* row, uint32_t* crc_expected, uint8_t* damaged256)> check_slot;
};

class IntegrityScrub {
public:
    IntegrityScrub();
    ~IntegrityScrub();
    IntegrityScrub(const IntegrityScrub&) = delete;
    IntegrityScrub& operator=(const IntegrityScrub&) = delete;

    // Binds to a loaded model (sidecar sums + dense table) and an initialised ExpertCache (exclusive tiers: RAM pool + VRAM slots;
    // full-RAM mode has no RAM pool and only the VRAM slots are scrubbed). `cache` may be null (dense weights only).
    // No GPU work. Disk work (once, before any decode): the dense table, and the zero padding of every expert slot, which is a property of the FILE VERSION:
    // a valid pad stamp `<sidecar>.pad` (keyed by size, mtime, header CRC, sidecar SHA-256) = zero reads, else one 4 KiB direct read per expert (8 readers, ~1.5 s) and
    // the stamp is written. The scrub never reads the model file while decoding (only to repair a confirmed event).
    bool init(const LoadedModel& model, ExpertCache* cache, const ScrubOptions& opt, std::string& err);
    void set_ple_cache(const PleCacheView& v);   // before start()
    void start();                                // no-op when disabled
    void stop();                                 // joins the threads; safe to call twice

    // Everything once, as fast as it goes, while no request runs: the computer has slept, say. False with `why`: something on the card is not what it was, so nothing there can be trusted, conversations neither. Damage
    // in RAM waits for apply_repairs(). True as well where nothing can be compared (the check is off).
    bool verify(std::string& why);

    // Engine hook: true when a confirmed mismatch waits for a repair (one relaxed atomic load).
    bool repair_pending() const { return pending_.load(std::memory_order_relaxed) != 0; }
    // Rewrites every queued blob. PRECONDITION: no kernel or copy that reads or writes expert slots / dense weights is in flight
    // (the caller drained its streams). Returns the number of repairs applied.
    int apply_repairs();

    ScrubStats stats() const;
    // "scrub: passes R/V/D/P, events N, repaired M, unrepaired K | ..." (R = RAM pass, V = VRAM expert pass, D = dense pass, P = PLE pass).
    // "" when disabled. stop() writes it to the event log by itself, so the engine only has to call stop() (and may print it too).
    std::string summary() const;
    bool running() const { return running_.load(); }

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::atomic<int> pending_{0};
    std::atomic<bool> running_{false};
};

// ---- GPU CRC32C ----
// Raw register (init 0, no inversion) of `bytes` at device pointer `p`, computed on `stream`, written (as 32 bits) to the device word
// `d_out`. `d_tmp` is 16 bytes of device scratch per call. Block count is the number of thread blocks the kernel uses.
bool gpu_crc_init(std::string& err);
// Enqueues zero + kernel; the register of the whole buffer is in d_res->reg afterwards.
// act_min_inv / act_max: with `d_act` given to gpu_crc_slot, every block reads the cache activity word before its first byte and after its last one;
// act_max = the largest value seen, 0x7fffffff - act_min_inv the smallest. The read was inside one quiet window iff act_max is even and equal to that minimum.
struct GpuCrcResult { uint32_t reg; int32_t gid; int32_t act_min_inv; uint32_t n; int32_t act_max; int32_t pad1[3]; };
void gpu_crc_range(const void* d_ptr, uint64_t bytes, int blocks, GpuCrcResult* d_res, cudaStream_t s);
// Expert slot: the kernel reads the slot's gid from `d_slot_gid[slot]` itself, takes copy_bytes from `d_cbytes[gid]` and reports both.
void gpu_crc_slot(const uint8_t* d_slot_base, const int32_t* d_slot_gid, int slot, const uint32_t* d_cbytes,
                  int n_gids, int blocks, GpuCrcResult* d_res, cudaStream_t s, const int32_t* d_act = nullptr);

}  // namespace bfuzed
