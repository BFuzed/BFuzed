// Runtime integrity scrub (see integrity_scrub.hpp for the design and the engine contract).
#include "memory/integrity_scrub.hpp"
#include "cache/direct_file.hpp"

#include "weights/dense16.hpp"
#include "weights/hcc_access.hpp"
#include "weights/bq_transcode.hpp"
#include "per_device.hpp"
#include "expert_cache.hpp"
#include "lora/lora_merge.hpp"
#include "model_loader.hpp"
#include "weights/f16sum.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/os.hpp"
#include "util/console.hpp"
#ifdef _WIN32
#include <intrin.h>
#else
#include <immintrin.h>
#include <cmath>
#include <ctime>
#endif

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------------
// CRC32C arithmetic (zlib crc32_combine math, polynomial 0x82F63B78 reflected). Mirrors the device functions in the .cu.
// ---------------------------------------------------------------------------------------------------------------------------
namespace crcmath {
namespace {
constexpr uint32_t kPoly = 0x82F63B78u;
uint32_t g_x2n[64];   // x^(2^k): NO wrap at 32 (the order of x mod the CRC32C polynomial does not divide 2^32 - 1)
bool g_x2n_ready = false;
void init_x2n() {
    if (g_x2n_ready) return;
    g_x2n[0] = 1u << 30;   // x^1
    for (int k = 1; k < 64; ++k) g_x2n[k] = mul(g_x2n[k - 1], g_x2n[k - 1]);
    g_x2n_ready = true;
}
struct X2nInit { X2nInit() { init_x2n(); } } g_x2n_init;   // before main; the tables are read-only afterwards
}  // namespace

uint32_t mul(uint32_t a, uint32_t b) {
    if (a == 0) return 0;
    uint32_t m = 1u << 31, p = 0;
    for (;;) {
        if (a & m) {
            p ^= b;
            if ((a & (m - 1)) == 0) break;
        }
        m >>= 1;
        b = (b & 1) ? (b >> 1) ^ kPoly : b >> 1;
    }
    return p;
}
uint32_t x_pow8(uint64_t n) {
    init_x2n();
    uint32_t p = 1u << 31;
    uint32_t k = 3;
    while (n) {
        if (n & 1) p = mul(g_x2n[k & 63], p);
        n >>= 1;
        ++k;
    }
    return p;
}
uint32_t shift(uint32_t reg, uint64_t nbytes) { return mul(reg, x_pow8(nbytes)); }
uint32_t reg_from_raw0(uint32_t raw0, uint64_t n) { return raw0 ^ shift(0xFFFFFFFFu, n); }
}  // namespace crcmath

namespace {
// ---------------------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------------------
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Sleep that does not depend on the global timer resolution (Sleep(1) can take 15 ms): a per-thread high-resolution waitable timer.
void sleep_ms(double ms) {
    if (ms <= 0) return;
#ifndef _WIN32
    timespec ts{static_cast<time_t>(ms / 1000.0), static_cast<long>(std::fmod(ms, 1000.0) * 1e6)};
    nanosleep(&ts, nullptr);
    return;
#else
    static thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (!timer) { Sleep(static_cast<DWORD>(ms + 0.5)); return; }
    LARGE_INTEGER due;
    due.QuadPart = -static_cast<LONGLONG>(ms * 10000.0);   // 100 ns units, relative
    if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, INFINITE);
    else Sleep(static_cast<DWORD>(ms + 0.5));
#endif
}

struct AlignedFree { void operator()(uint8_t* p) const { if (p) VirtualFree(p, 0, MEM_RELEASE); } };
using AlignedBuf = std::shared_ptr<uint8_t>;
AlignedBuf alloc_aligned(size_t bytes) {
    void* p = VirtualAlloc(nullptr, std::max<size_t>(bytes, 4096), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return AlignedBuf(static_cast<uint8_t*>(p), AlignedFree());
}

// Positioned reads. `direct` = FILE_FLAG_NO_BUFFERING (offset, length and buffer 4 KiB aligned): the bytes come from the SSD, never from
// the OS file cache (which lives in the same non-ECC RAM).
// Every positioned read of the MODEL file by the scrub is counted (all instances of the process): the contract is that start() .. stop() issues none except the
// repair of a confirmed event or the investigation of a SUSPECT copy (read_good_expert / read_good_dense: a stable CRC mismatch is compared with the file blob). ScrubStats::file_reads_since_start reports it.
std::atomic<uint64_t> g_scrub_file_reads{0};

struct FileReader {
    HANDLE h = INVALID_HANDLE_VALUE;
    bool direct = false;
    bool open(const std::string& path, bool direct_io) {
        close();
        direct = direct_io && !cached_reads_for(path);   // a start that reads the model file through the cache (cache/direct_file.hpp)
        h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                        direct ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL, nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    void close() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    }
    ~FileReader() { close(); }
    bool read_at(uint64_t off, void* dst, size_t len) {
        g_scrub_file_reads.fetch_add(1, std::memory_order_relaxed);
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (len > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len, 16u << 20));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, &ov) || got == 0) return false;
            p += got;
            off += got;
            len -= got;
        }
        return true;
    }
    // Any offset / length (direct handle: widened to 4 KiB pages through a temporary buffer).
    bool read_range(uint64_t off, void* dst, size_t len) {
        if (!direct) return read_at(off, dst, len);
        const uint64_t a0 = off & ~4095ull, a1 = (off + len + 4095) & ~4095ull;
        AlignedBuf tmp = alloc_aligned(static_cast<size_t>(a1 - a0));
        if (!tmp || !read_at(a0, tmp.get(), static_cast<size_t>(a1 - a0))) return false;
        std::memcpy(dst, tmp.get() + (off - a0), len);
        return true;
    }
};

struct DiffInfo {
    uint64_t bits = 0, bytes = 0;
    int64_t first = -1;
    uint8_t first_xor = 0;
    uint64_t lines = 0;   // 64-byte lines touched
    int n_pairs = 0;      // the first differing bytes: offset and xor mask
    uint32_t pair_off[8] = {};
    uint8_t pair_xor[8] = {};
    void add_pair(int64_t off, uint8_t x) {
        if (n_pairs < 8) { pair_off[n_pairs] = static_cast<uint32_t>(off); pair_xor[n_pairs] = x; ++n_pairs; }
    }
};
// a = observed, b = good; both n bytes.
DiffInfo diff_blobs(const uint8_t* a, const uint8_t* b, size_t n) {
    DiffInfo d;
    int64_t last_line = -1;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t x, y;
        std::memcpy(&x, a + i, 8);
        std::memcpy(&y, b + i, 8);
        const uint64_t z = x ^ y;
        if (!z) continue;
        for (int k = 0; k < 8; ++k) {
            const uint8_t zb = static_cast<uint8_t>(z >> (8 * k));
            if (!zb) continue;
            d.bits += static_cast<uint64_t>(__popcnt(zb));
            ++d.bytes;
            if (d.first < 0) { d.first = static_cast<int64_t>(i + k); d.first_xor = zb; }
            d.add_pair(static_cast<int64_t>(i + k), zb);
            const int64_t line = static_cast<int64_t>((i + k) >> 6);
            if (line != last_line) { ++d.lines; last_line = line; }
        }
    }
    for (; i < n; ++i) {
        const uint8_t zb = a[i] ^ b[i];
        if (!zb) continue;
        d.bits += static_cast<uint64_t>(__popcnt(zb));
        ++d.bytes;
        if (d.first < 0) { d.first = static_cast<int64_t>(i); d.first_xor = zb; }
        d.add_pair(static_cast<int64_t>(i), zb);
        const int64_t line = static_cast<int64_t>(i >> 6);
        if (line != last_line) { ++d.lines; last_line = line; }
    }
    return d;
}

// A damaged 256-byte PLE row: CRC32C is linear, so crc(damaged) ^ expected is the CRC of the flip pattern alone. Any 1- or 2-bit pattern has a
// unique syndrome among the 2048 single-bit ones (2048^2/2 pairs against 2^32 syndromes), so such damage is located exactly. false = 3+ bits
// (or the shadow CRC itself was hit): nothing is claimed.
bool locate_flips(const uint8_t* dmg, uint32_t expected, DiffInfo& d) {
    const uint32_t syn = crc32c(dmg, 256) ^ expected;
    uint8_t zero[256] = {}, pat[256] = {};
    const uint32_t c0 = crc32c(zero, 256);
    uint32_t single[2048];
    for (int j = 0; j < 2048; ++j) {
        pat[j >> 3] = static_cast<uint8_t>(1u << (j & 7));
        single[j] = crc32c(pat, 256) ^ c0;
        pat[j >> 3] = 0;
    }
    int a = -1, b = -1;
    for (int j = 0; j < 2048 && a < 0; ++j) if (single[j] == syn) a = j;
    if (a < 0) {
        std::unordered_map<uint32_t, int> at;
        at.reserve(4096);
        for (int j = 0; j < 2048; ++j) at.emplace(single[j], j);
        for (int j = 0; j < 2048 && a < 0; ++j) {
            auto it = at.find(syn ^ single[j]);
            if (it != at.end() && it->second > j) { a = j; b = it->second; }
        }
    }
    if (a < 0) return false;
    d.bits = (b < 0) ? 1 : 2;
    const int pos[2] = {a, b};
    int64_t last_line = -1;
    for (int k = 0; k < (b < 0 ? 1 : 2); ++k) {
        const int byte = pos[k] >> 3;
        const uint8_t m = static_cast<uint8_t>(1u << (pos[k] & 7));
        if (d.n_pairs > 0 && d.pair_off[d.n_pairs - 1] == static_cast<uint32_t>(byte)) { d.pair_xor[d.n_pairs - 1] |= m; continue; }
        if (d.first < 0) { d.first = byte; d.first_xor = m; }
        d.add_pair(byte, m);
        ++d.bytes;
        if ((byte >> 6) != last_line) { ++d.lines; last_line = byte >> 6; }
    }
    return true;
}

enum class Tier : int { Ram = 0, Vram = 1, Dense = 2, Ple = 3 };

enum class DenseKind { Verbatim, Decoded, Hcc };

// Decode the stored blob of a dense tensor (already on the device, `rows` x `cols`, `file_codec` = its codec id in the file) to the raw
// BF16 matrix `dst`: the loader's own decoders (codec 2: Dict3B kernel; codec 5: wm_decompress, the one decoder of the quantized levels).
// Returns false when this build has no decoder for the codec, so a repair is refused instead of writing wrong bytes.
static bool decode_stored_dense(uint32_t file_codec, const void* dev_blob, uint64_t blob_bytes, uint32_t rows, uint32_t cols, uint16_t* dst) {
    if (file_codec == kCodecTensorDict3B) {
        launch_dense16_decompress(dev_blob, dst, static_cast<int>(rows), static_cast<int>(cols), nullptr);
        return cudaDeviceSynchronize() == cudaSuccess;
    }
    if (file_codec == kCodecBFuzedQ) {
        if (!wm_decompress_supported(Codec::BFuzedQ)) return false;
        wm_decompress(WeightMatrix(dev_blob, rows, cols, Codec::BFuzedQ, blob_bytes), dst, nullptr);
        return cudaDeviceSynchronize() == cudaSuccess;
    }
    return false;
}
struct DenseSeg {
    std::string name;
    const uint8_t* ptr = nullptr;      // device
    uint64_t bytes = 0;
    uint32_t golden = 0;               // crc32c of the bytes as they must be
    bool have_ref = false;             // derived tensors: reference taken
    bool transcoded = false;           // Decoded kind whose VRAM copy is the load-time form-4 transcode of the file's form-0 blob (the repair transcodes again)
    int file_idx = -1;                 // index in the dense table (sidecar)
    DenseKind kind = DenseKind::Verbatim;
    uint32_t rows = 0, cols = 0;
    uint64_t file_off = 0, file_len = 0;   // stored bytes in the model file
    uint32_t file_codec = 0;               // codec_id of the stored blob in the file (Dict3B: decode before a rebuild)
    const std::vector<lora::Piece>* adapters = nullptr;   // merged into it by the loader: its bytes are not those of the file, so its reference is taken at start() and a repair merges them again
};

// When a copy was last verified clean (wall time, the engine's decode-step counter at that moment, the gid it held). Answers "could the
// damaged copy have been used since the last clean check": the cache stamps every committed use of an expert in `last[gid]`.
struct Stamp {
    double t = -1;
    int32_t win = -1;
    int32_t gid = -1;
};

struct Suspect {
    Tier tier = Tier::Ram;
    int slot = -1;
    int gid = -1;        // expert gid, or the dense segment index
    uint32_t seen = 0;   // observed value (register / crc) of the first sighting
    double due = 0;      // earliest time of the re-check
    int tries = 0;
    AlignedBuf snap;     // experts: the bytes of the copy at the first sighting (forensics when the damage heals before the re-check)
    double t_first = 0;
    uint32_t pass_no = 0;   // number of the tier pass that found it
};

struct Repair {
    Tier tier = Tier::Ram;
    int slot = -1, gid = -1;           // gid = expert gid, or the dense segment index
    AlignedBuf good;                   // verified bytes from the file (total_bytes for experts; stored bytes for dense)
    size_t good_bytes = 0;
    uint64_t bits = 0;
    uint64_t event_id = 0;             // the event line this repair belongs to
    std::string where;                 // "RAM ix=4146 gid=9884 (L38 E156)": the place, repeated on the outcome line
    double t_detect = 0;
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------
struct IntegrityScrub::Impl {
    const LoadedModel* model = nullptr;
    ExpertCache* cache = nullptr;
    ScrubOptions opt;
    bool bound = false;
    bool prepared = false;
    std::atomic<bool> stop{false};
    std::thread th_ram, th_gpu;
    Activity always;                                                    // of an engine that says nothing about it: requests run
    Activity* act = &always;
    // verify(): the threads read everything once, without a pause, and say up to which question they have answered
    std::atomic<uint64_t> asked{0}, card_answered{0}, ram_answered{0};
    std::atomic<uint64_t> card_damage{0};                               // copies on the card that were confirmed as damaged
    std::atomic<bool> card_out{false};                                  // the card's thread has ended
    uint64_t reads_at_init = 0, reads_at_start = 0, reads_at_stop = 0;   // g_scrub_file_reads when init() / start() / stop() ran

    // events
    std::mutex ev_mtx;
    std::vector<std::string> events;
    // One complete line per call.
    void emit(const std::string& s) {
        std::lock_guard<std::mutex> lk(ev_mtx);
        if (events.size() < 256) events.push_back(s);
        if (opt.on_event) opt.on_event(s);
        else console::detail("%s\n", console::reason(s));
    }
    std::atomic<uint64_t> event_seq{0};
    // Everything an event line carries (see log_event).
    struct EvIn {
        Tier tier = Tier::Ram;
        int slot = -1, gid = -1;
        std::string what;                 // dense tensor name / PLE row text
        uint32_t pass_no = 0;
        const DiffInfo* d = nullptr;      // null = no byte-level diff available
        std::string diff_note;            // why there is none
        std::string persistent;           // "yes (...)" / "no (...)"
        std::string live;                 // RAM tier: which copy is the live one
        std::string used;                 // could the copy have been used since the last clean check
        std::string repair;               // "queued" / "none needed" / "NO (...)" / "done (...)"
    };

    static const char* pass_letter(Tier t) { return t == Tier::Ram ? "R" : t == Tier::Vram ? "V" : t == Tier::Dense ? "D" : "P"; }
    std::string place_text(Tier t, int slot, const std::string& what) const {
        switch (t) {
            case Tier::Ram: return "RAM ix=" + std::to_string(slot);
            case Tier::Vram: return "VRAM slot=" + std::to_string(slot);
            case Tier::Dense: return "dense tensor '" + what + "'";
            default: return "PLE row " + what;
        }
    }
    std::string expert_text(int gid) const {
        return "gid=" + std::to_string(gid) + " (L" + std::to_string(gid / kNumExperts) + " E" + std::to_string(gid % kNumExperts) + ")";
    }
    // The event line: self-contained, one line. Fields: id, the tier pass that found it, where (tier + index / tensor / row), what it holds,
    // the damage (first byte, bytes / bits / 64-byte lines that differ, the first (offset:xor) pairs), whether it persisted at the re-read,
    // which copy is live, whether the copy could have been used since its last clean check, and the repair state.
    uint64_t log_event(const EvIn& e, [[maybe_unused]] Repair* r = nullptr) {
        const uint64_t id = ++event_seq;
        char b[1400];
        std::string s = "scrub EVENT #" + std::to_string(id) + " pass=" + pass_letter(e.tier) + "#" + std::to_string(e.pass_no) + " tier=" +
                        place_text(e.tier, e.slot, e.what);
        if (e.gid >= 0 && (e.tier == Tier::Ram || e.tier == Tier::Vram)) s += " " + expert_text(e.gid);
        if (e.d && e.d->bits > 0) {
            std::snprintf(b, sizeof(b), " first_byte=%lld bytes=%llu bits=%llu lines64=%llu diffs=[", static_cast<long long>(e.d->first),
                          static_cast<unsigned long long>(e.d->bytes), static_cast<unsigned long long>(e.d->bits), static_cast<unsigned long long>(e.d->lines));
            s += b;
            for (int i = 0; i < e.d->n_pairs; ++i) {
                std::snprintf(b, sizeof(b), "%s%u:%02x", i ? " " : "", e.d->pair_off[i], e.d->pair_xor[i]);
                s += b;
            }
            if (e.d->bytes > static_cast<uint64_t>(e.d->n_pairs)) s += " ...";
            s += "]";
        } else {
            s += " diff=n/a" + (e.diff_note.empty() ? std::string() : " (" + e.diff_note + ")");
        }
        s += " persistent=" + e.persistent;
        if (!e.live.empty()) s += " live=" + e.live;
        s += " used_since_clean=" + e.used + " repair=" + e.repair;
        emit(s);
        return id;
    }
    // Second line of an event whose repair ran later (apply_repairs): same id and place, so it also reads alone.
    void resolve_event(const Repair& r, const char* verdict, const std::string& note) {
        char b[96];
        std::snprintf(b, sizeof(b), " after %.2f s", now_s() - r.t_detect);
        std::string s = "scrub EVENT #" + std::to_string(r.event_id) + " RESOLVED repaired=" + verdict + " tier=" + r.where + ": " + note + b;
        emit(s);
        if (opt.on_event) return;
        if (std::strcmp(verdict, "yes") == 0) console::warn("A damaged weight in memory was repaired from the model file; if it repeats, test the RAM\n");
        if (std::strcmp(verdict, "NO") == 0) console::problem("A damaged weight in memory could not be repaired: load the model again; if it repeats, test the RAM\n");
    }

    // stats (atomics: written by the scrub threads, read by anyone)
    std::atomic<uint64_t> ram_bytes{0}, ram_passes{0}, ram_slots{0}, vram_bytes{0}, vram_slots{0}, vram_passes{0};
    std::atomic<uint64_t> dense_bytes{0}, dense_tensors{0}, dense_passes{0}, ple_rows{0}, ple_passes{0};
    std::atomic<double> ple_pass_s{0};
    std::atomic<uint64_t> mismatches{0}, transient{0}, repairs{0}, unrepaired{0}, derived_dense{0}, far_ignored{0};
    std::atomic<uint64_t> n_events{0}, n_events_transient{0};
    std::atomic<uint64_t> layout_discards{0};   // reads thrown away because the ExpertCache layout epoch moved (never events, never transients)
    // ---- layout epoch ----
    const LayoutEpoch* epoch = nullptr;         // the cache's seqlock (null: no cache / no device tables)
    uint32_t holder_ep = 0;                     // epoch of the holder snapshot ram_pass works from
    uint32_t confirm_ep = 0;                    // epoch a suspect re-check started in
    // An even epoch (no layout write in flight); waits for the writer. Returns the current value when stopping.
    uint32_t epoch_even() {
        if (!epoch) return 0;
        for (;;) {
            const uint32_t e = epoch->read_begin();
            if (!(e & 1u) || stop.load(std::memory_order_relaxed)) return e;
            Sleep(1);
        }
    }
    bool ep_ok(uint32_t e) const { return !epoch || epoch->read_ok(e); }

    // ---- cache activity seqlock ----
    // DeviceCacheView::act_seq is odd while a plan with misses changes the cache tables and its fill kernel copies / publishes (VRAM fills, RAM slot file reads), and it
    // changes value at every entry into and exit from that window. A read of an expert slot (the CRC, the snapshot, the holder / slot_gid it is judged by) is trusted only
    // when it ran inside one even value of the word and, for a RAM slot, no write-back that outlives the window still fills the slot (DeviceCacheView::pend_slot).
    // Without the word (no cache) every read is trusted.
    // A VRAM slot read needs no host call for it: the CRC kernel reads the word itself (before the first byte, after the last) and reports whether the read was quiet.
    // A RAM slot (CPU CRC) and the bytes copied for a suspect are checked with one stream-ordered copy of the word before and one after.
    static constexpr int kActTries = 16;          // quiet-window attempts for the first read of a RAM slot (about 5 ms)
    static constexpr int kActTriesConfirm = 64;   // ... for the re-read of a suspect
    static constexpr int kActTriesVram = 4;       // ... for a VRAM slot (each attempt is a whole slice: the retries are paced, never a storm of launches)
    bool vq_quiet = true;                         // set by vram_check: the CRC kernel's read of the word was inside one quiet window
    std::atomic<uint64_t> act_retries{0}, act_skipped{0};   // reads thrown away because the cache was active / slots given up for this pass
    int32_t* h_act = nullptr;                     // pinned: [0] the word, [1..16] pend_slot
    // true = quiet; `a` = the word. ram_slot >= 0: that RAM slot must not be listed in pend_slot.
    bool act_quiet(uint32_t& a, int ram_slot) {
        a = 0;
        if (!dv.act_seq || !h_act) return true;
        std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
        const bool pend = ram_slot >= 0 && dv.pend_slot;
        if (cudaMemcpyAsync(h_act, dv.act_seq, 4, cudaMemcpyDeviceToHost, gs) != cudaSuccess) return false;
        if (pend && cudaMemcpyAsync(h_act + 1, dv.pend_slot, 16 * 4, cudaMemcpyDeviceToHost, gs) != cudaSuccess) return false;
        if (!wait_gpu()) return false;
        a = static_cast<uint32_t>(h_act[0]);
        if (a & 1u) return false;
        if (pend)
            for (int i = 0; i < 16; ++i)
                if (h_act[1 + i] == ram_slot) return false;
        return true;
    }
    bool act_same(uint32_t a) {
        if (!dv.act_seq || !h_act) return true;
        int32_t w = 0;
        return read_dev_i32(dv.act_seq, w) && static_cast<uint32_t>(w) == a;
    }
    // Runs `f` (the read of one slot with everything it is judged by) until it ran without cache activity. false = no quiet window within `tries` attempts (or stopping).
    template <class F>
    bool quiet_read(int ram_slot, int tries, F&& f) {
        for (int t = 0; t < tries && !stop.load(std::memory_order_relaxed); ++t) {
            uint32_t a = 0;
            if (act_quiet(a, ram_slot)) {
                f();
                if (act_same(a)) return true;
            }
            act_retries++;
            sleep_ms(t < 8 ? 0.1 : 0.5);
        }
        return false;
    }
    // Same loop for the VRAM slice: `f` runs vram_check (which sets vq_quiet) and may copy bytes inside a host-checked window (it clears vq_quiet when that window was not quiet).
    template <class F>
    bool vram_quiet_read(int tries, F&& f) {
        for (int t = 0; t < tries && !stop.load(std::memory_order_relaxed); ++t) {
            vq_quiet = true;
            f();
            if (vq_quiet) return true;
            act_retries++;
            sleep_ms(0.5);
        }
        return false;
    }
    // Copies the bytes of a VRAM slot inside a quiet window checked by the host; clears vq_quiet when there was none.
    bool vram_copy_quiet(int slot, int gid, AlignedBuf& out) {
        uint32_t a = 0;
        out.reset();
        if (!act_quiet(a, -1)) { vq_quiet = false; return false; }
        out = alloc_aligned(cbytes[gid]);
        if (!out || !fetch_device(class_slot_ptr(dv.pool, dv.cls, slot), cbytes[gid], out.get())) { out.reset(); return false; }
        if (!act_same(a)) { vq_quiet = false; out.reset(); return false; }
        return true;
    }
    // GPU scratch (stream gs, event gev, d_res / h_res, h_gid) is shared by the RAM thread, the GPU thread and apply_repairs().
    // Recursive: the layout quiesce (ExpertCache::LayoutWrite) holds it for a whole layout mutation / apply_repairs() on the engine thread, which
    // itself calls the locked helpers below.
    std::recursive_mutex gpu_mtx;
    // clean-check stamps per RAM pool slot / VRAM slot / dense tensor, and the decode-step counter as the scrub threads last saw it
    std::vector<Stamp> ram_stamp, vram_stamp, dense_stamp;
    int32_t win_ram = -1, win_gpu = -1;
    std::atomic<double> ram_pass_s{0}, vram_pass_s{0}, dense_pass_s{0};

    // ---- experts ----
    int n_gids = 0;
    std::vector<uint32_t> cbytes, pad, xn, xp;     // copy bytes, padding bytes, x^(8 cbytes), x^(8 pad)
    std::unique_ptr<std::atomic<uint8_t>[]> pad_state;   // per expert slot: 0 = not checked yet, 1 = padding in the file is all zero, 2 = not (or unreadable)
    std::atomic<bool> pads_ready{false};
    std::string model_path;
    DeviceCacheView dv{};
    int pool_slots = 0;
    int expert_slots = 0;
    // Host reads of the RAM pool take ram_mtx; a layout writer (retire / restore of RAM chunks frees and re-allocates them) holds it through the layout quiesce,
    // so no read is in flight on a chunk that is freed, and the pointer of a slot is always asked of the cache (a restored chunk has a new address).
    std::recursive_mutex ram_mtx;
    const uint8_t* ram_ptr(int slot) const { return cache ? cache->ram_blob_at(slot) : nullptr; }
    uint32_t* d_cbytes = nullptr;

    // ---- dense ----
    std::vector<DenseSeg> dense;
    std::vector<BFuzedDenseEntry> dtable;

    // ---- repair queue ----
    std::mutex rep_mtx;
    std::vector<Repair> reps;
    std::vector<std::pair<std::pair<int, int>, double>> far_seen;   // (tier,slot) -> time of the last "not near" verdict
    std::mutex far_mtx;

    // ---- PLE ----
    PleCacheView ple;
    bool have_ple = false;

    // ---- GPU resources of the scrub ----
    cudaStream_t gs = nullptr;
    cudaEvent_t gev = nullptr;
    GpuCrcResult* d_res = nullptr;
    GpuCrcResult* h_res = nullptr;
    bool gpu_ready = false;
    int32_t* h_gid = nullptr;     // pinned scratch for 4-byte device reads
    int32_t* h_holder = nullptr;  // pinned staging of the holder table (pageable async copies would synchronize)

    ~Impl() {
        if (gev) cudaEventDestroy(gev);
        if (gs) cudaStreamDestroy(gs);
        if (d_res) cudaFree(d_res);
        if (h_res) cudaFreeHost(h_res);
        if (d_cbytes) cudaFree(d_cbytes);
        if (h_gid) cudaFreeHost(h_gid);
        if (h_act) cudaFreeHost(h_act);
        if (h_holder) cudaFreeHost(h_holder);
    }

    uint32_t expert_target(int gid) const { return ~model->sums.experts[gid]; }   // register after the whole slot (prefix + zero pad)

    // -------------------------------------------------------------------------------------------------------------------------
    bool init_gpu(std::string& err) {
        if (gpu_ready) return true;
        if (!gpu_crc_init(err)) return false;
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);   // lo = lowest priority (numerically greatest)
        if (cudaStreamCreateWithPriority(&gs, cudaStreamNonBlocking, lo) != cudaSuccess ||
            cudaEventCreateWithFlags(&gev, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_res), sizeof(GpuCrcResult)) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_res), sizeof(GpuCrcResult), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_gid), 64, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_act), 128, cudaHostAllocDefault) != cudaSuccess ||
            (pool_slots > 0 && cudaHostAlloc(reinterpret_cast<void**>(&h_holder), static_cast<size_t>(pool_slots) * 4, cudaHostAllocDefault) != cudaSuccess)) {
            err = "scrub: GPU resources";
            return false;
        }
        if (n_gids > 0) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_cbytes), n_gids * 4) != cudaSuccess ||
                cudaMemcpy(d_cbytes, cbytes.data(), n_gids * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "scrub: cbytes table";
                return false;
            }
        }
        gpu_ready = true;
        return true;
    }

    bool wait_gpu() {
        if (cudaEventRecord(gev, gs) != cudaSuccess) return false;
        return cudaEventSynchronize(gev) == cudaSuccess;
    }
    // Slot CRC on the GPU. Returns false on a CUDA error.
    bool gpu_slot(int slot, GpuCrcResult& out) {
        std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
        gpu_crc_slot(class_slot_ptr(dv.pool, dv.cls, slot), dv.slot_gid, slot, d_cbytes, n_gids, opt.gpu_blocks, d_res, gs, dv.act_seq);
        cudaMemcpyAsync(h_res, d_res, sizeof(GpuCrcResult), cudaMemcpyDeviceToHost, gs);
        if (!wait_gpu()) return false;
        out = *h_res;
        return true;
    }
    // raw0 register of [p, p+n) (n <= 8 MiB).
    bool gpu_range(const void* p, uint64_t n, uint32_t& raw0) {
        std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
        gpu_crc_range(p, n, opt.gpu_blocks, d_res, gs);
        cudaMemcpyAsync(h_res, d_res, sizeof(GpuCrcResult), cudaMemcpyDeviceToHost, gs);
        if (!wait_gpu()) return false;
        raw0 = h_res->reg;
        return true;
    }
    // Whole range of any size: raw0 of the concatenation of 1 MiB slices.
    bool gpu_range_big(const void* p, uint64_t n, uint32_t& raw0) {
        raw0 = 0;
        const uint64_t sl = std::max<uint64_t>(opt.dense_slice_bytes, 1u << 16);
        for (uint64_t off = 0; off < n; off += sl) {
            const uint64_t len = std::min(sl, n - off);
            uint32_t r = 0;
            if (!gpu_range(static_cast<const uint8_t*>(p) + off, len, r)) return false;
            raw0 ^= crcmath::mul(r, crcmath::x_pow8(n - (off + len)));
        }
        return true;
    }
    uint32_t crc_of_raw0(uint32_t raw0, uint64_t n) const { return ~crcmath::reg_from_raw0(raw0, n); }

    bool fetch_device(const void* d, size_t n, uint8_t* host) {
        std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
        return cudaMemcpyAsync(host, d, n, cudaMemcpyDeviceToHost, gs) == cudaSuccess && wait_gpu();
    }
    // One 4-byte device word (cache tables: window counter, last use, gid -> slot ...). false = not available.
    bool read_dev_i32(const void* d, int32_t& out) {
        if (!d || !gs) return false;
        std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
        if (cudaMemcpyAsync(h_gid, d, 4, cudaMemcpyDeviceToHost, gs) != cudaSuccess || !wait_gpu()) return false;
        out = h_gid[0];
        return true;
    }
    // Could the damaged copy have been used since its last clean check? `last_use` stamps are committed uses only (rows kept by the accept
    // step); a speculative row that was later rejected is not counted. Dense weights are read by every token.
    std::string used_text(Tier tier, int gid, const Stamp& st) {
        int32_t now_win = -1;
        if (st.t < 0) return "unknown (no clean check of this copy has completed yet)";
        if (!read_dev_i32(dv.window, now_win) || st.win < 0) return "unknown (the cache's step counter is not readable)";
        char b[200];
        const double ago = now_s() - st.t;
        if (tier == Tier::Dense) {
            std::snprintf(b, sizeof(b), "%s (clean_at_step=%d now_step=%d, %.1f s since the last clean check; dense weights are read every token)",
                          now_win > st.win ? "yes" : "no", st.win, now_win, ago);
            return b;
        }
        int32_t last = -1;
        if (gid < 0 || !read_dev_i32(dv.last ? dv.last + gid : nullptr, last)) return "unknown (the cache's last-use table is not readable)";
        std::snprintf(b, sizeof(b), "%s (last_use_step=%d clean_at_step=%d now_step=%d, %.1f s since the last clean check%s)", last > st.win ? "yes" : "no",
                      last, st.win, now_win, ago, st.gid != gid ? "; the slot held another expert at that check" : "");
        return b;
    }

    // -------------------------------------------------------------------------------------------------------------------------
    bool bind(std::string& err) {
        model_path = model->model_path;
        n_gids = static_cast<int>(model->expert_table.size());
        if (model->verify_integrity == false || model->sums.empty()) { err = "scrub: the model has no sidecar sums (verify_integrity off)"; return false; }
        if (model->sums.experts.size() != model->expert_table.size()) { err = "scrub: sidecar does not match the expert table"; return false; }
        cbytes.resize(n_gids); pad.resize(n_gids); xn.resize(n_gids); xp.resize(n_gids);
        for (int g = 0; g < n_gids; ++g) {
            const BFuzedExpertEntry& e = model->expert_table[g];
            cbytes[g] = e.dn_offset + e.dn_bytes;
            pad[g] = e.total_bytes - cbytes[g];
            xn[g] = crcmath::x_pow8(cbytes[g]);
            xp[g] = crcmath::x_pow8(pad[g]);
        }
        pad_state.reset(new std::atomic<uint8_t>[n_gids]);
        for (int g = 0; g < n_gids; ++g) pad_state[g].store(0);
        // cache views
        if (cache && cache->device_capable()) {
            dv = cache->device_view();
            epoch = &cache->layout_epoch();
            if (!dv.holder || !dv.slot_gid || !dv.ram_ptr) { err = "scrub: the expert cache has no device tables"; return false; }
            expert_slots = cache->expert_slots();
            const ExpertCacheStats st = cache->stats();
            pool_slots = st.ram_pool_slots;
            std::vector<uint8_t*> alias(pool_slots);
            if (pool_slots > 0) {
                cudaError_t e = cudaMemcpy(alias.data(), dv.ram_ptr, static_cast<size_t>(pool_slots) * sizeof(uint8_t*), cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) { err = "scrub: cannot read the RAM pool table"; return false; }
            }
            ram_stamp.assign(pool_slots, Stamp{});
            vram_stamp.assign(std::max(0, dv.num_slots), Stamp{});
            for (int s = 0; s < pool_slots; ++s) {
                cudaPointerAttributes a{};
                if (cudaPointerGetAttributes(&a, alias[s]) != cudaSuccess || !a.hostPointer) {
                    cudaGetLastError();
                    err = "scrub: a RAM pool slot has no host pointer";
                    return false;
                }
                (void)a;
            }
        } else {
            opt.scrub_ram = opt.scrub_vram = false;   // full-RAM tiers / no device tables: experts are not scrubbed here
        }
        // dense table + segments (read around the OS file cache, like every read of the model file: no page of it stays in the standby list)
        FileReader fr;
        if (!fr.open(model_path, true)) { err = "scrub: cannot open the model file"; return false; }
        dtable.resize(model->header.n_dense_tensors);
        if (!fr.read_range(model->header.dense_table_offset, dtable.data(), dtable.size() * sizeof(BFuzedDenseEntry))) {
            err = "scrub: cannot read the dense table";
            return false;
        }
        std::unordered_map<std::string, int> by_name;
        for (size_t i = 0; i < dtable.size(); ++i) by_name.emplace(std::string(dtable[i].name), static_cast<int>(i));
        for (const LoadedModel::WeightBinding& b : model->weight_bindings) {
            const WeightMatrix& w = *b.twin;
            if (!w.valid()) continue;
            auto it = by_name.find(b.name);
            if (it == by_name.end()) continue;
            const BFuzedDenseEntry& de = dtable[it->second];
            DenseSeg s;
            s.name = b.name;
            s.file_idx = it->second;
            s.rows = b.rows;
            s.cols = b.cols;
            s.file_off = de.file_offset;
            s.file_len = de.byte_len;
            s.file_codec = de.codec_id;
            s.ptr = static_cast<const uint8_t*>(w.blob_for(w.codec()));
            if (!s.ptr) continue;
            s.adapters = model->lora_plan ? model->lora_plan->dense_pieces(b.name) : nullptr;
            if (w.codec() == Codec::Hcc13) {
                s.kind = DenseKind::Hcc;
                s.bytes = w.stored_bytes();
            } else if ((de.codec_id == kCodecTensorDict3B && w.codec() != Codec::Dense16) ||
                       (de.codec_id == kCodecBFuzedQ && w.codec() != Codec::BFuzedQ)) {
                // decoded at load (codec 2 / codec 5): the VRAM copy is the decoded BF16, the file holds the coded blob -> derived reference
                s.kind = DenseKind::Decoded;
                s.bytes = de.raw_byte_len;
            } else if (const BFuzedQDense* qd = (de.codec_id == kCodecBFuzedQ) ? bfuzedq_dense_find(s.ptr) : nullptr; qd && qd->transcoded) {
                // transcoded at load (form 0 -> form 4): the VRAM copy is not the file's blob -> derived reference taken at start(), like a decoded twin
                s.kind = DenseKind::Decoded;
                s.bytes = qd->bytes;
                s.transcoded = true;
            } else {
                s.kind = DenseKind::Verbatim;
                s.bytes = s.adapters ? w.stored_bytes() : de.byte_len;
                s.golden = model->sums.dense[it->second];
            }
            if (s.bytes == 0) continue;
            dense.push_back(std::move(s));
        }
        dense_stamp.assign(dense.size(), Stamp{});
        if (opt.scrub_ram || opt.scrub_vram) load_paddings();   // zero padding of every expert slot, once, before any decode (stamp: no file read at all)
        else pads_ready.store(true);
        bound = true;
        return true;
    }

    // Everything that needs the GPU once: references of derived tensors (the zero padding of the expert slots is load_paddings(), run by init()).
    bool prepare(std::string& err) {
        if (prepared) return true;
        const double t_prep = now_s();
        if (!init_gpu(err)) return false;
        if (opt.scrub_dense) {
            for (DenseSeg& s : dense) {
                if (s.kind == DenseKind::Verbatim && !s.adapters) continue;
                uint32_t raw0 = 0;
                if (!gpu_range_big(s.ptr, s.bytes, raw0)) { err = "scrub: reference pass failed"; return false; }
                s.golden = crc_of_raw0(raw0, s.bytes);
                if (!s.have_ref) { s.have_ref = true; ++derived_dense; }
            }
        }
        if (stop.load()) { err = "stopped"; return false; }          // aborted half-way: nothing is marked ready, the next start() redoes it
        prepared = true;
        { char b[160]; std::snprintf(b, sizeof(b), "scrub: ready after %.2f s (%llu derived dense references)",
                                     now_s() - t_prep, static_cast<unsigned long long>(derived_dense.load())); emit(b); }
        return true;
    }

    // ---- zero padding of every expert slot (NO file I/O during decode) ----
    // The sidecar CRC of an expert covers the whole 4 KiB-aligned slot incl. its zero padding, while a RAM / VRAM copy holds only `copy_bytes`; the scrub compares
    // CRC(prefix) extended by `pad` zero bytes with the sidecar, so the padding must be zero in the FILE. That is a property of the file VERSION, not of a run:
    // a file that carries its checksums says it itself (F16Sums::padding). Else it is established ONCE, before the engine decodes (init()), and remembered next to the sidecar in a stamp keyed like the
    // loader's "whole file verified" stamp (size, mtime, header CRC, sidecar SHA-256). A valid stamp = zero file reads. Without one the 10240 4 KiB pages are read here with several direct-I/O
    // readers (before decode, never beside it) and the stamp is written. padding_ok() is a table lookup.
    struct PadStamp {
        char magic[8];            // "F16PAD01"
        uint64_t model_bytes, model_mtime;
        uint32_t header_crc, n_gids;
        uint8_t manifest[32];     // SHA-256 of the sidecar (F16Sums::manifest)
        uint32_t table_crc;       // CRC32C of the n_gids state bytes that follow
        uint32_t reserved;
    };
    std::string pad_stamp_path() const { return (model->sum_path.empty() ? f16sum_default_path(model_path) : model->sum_path) + ".pad"; }
    bool pad_stamp_load(uint64_t bytes, uint64_t mtime) {
        FILE* f = std::fopen(pad_stamp_path().c_str(), "rb");
        if (!f) return false;
        PadStamp h{};
        std::vector<uint8_t> tab(static_cast<size_t>(n_gids));
        bool ok = std::fread(&h, sizeof(h), 1, f) == 1 && (n_gids == 0 || std::fread(tab.data(), 1, tab.size(), f) == tab.size());
        std::fclose(f);
        if (!ok || std::memcmp(h.magic, "F16PAD01", 8) != 0 || h.model_bytes != bytes || h.model_mtime != mtime || h.n_gids != static_cast<uint32_t>(n_gids) ||
            h.header_crc != model->sums.hdr.header_crc || std::memcmp(h.manifest, model->sums.manifest, 32) != 0 || h.table_crc != crc32c(tab.data(), tab.size())) return false;
        for (uint8_t v : tab) if (v != 1 && v != 2) return false;
        for (int g = 0; g < n_gids; ++g) pad_state[g].store(tab[g]);
        return true;
    }
    void pad_stamp_save(uint64_t bytes, uint64_t mtime) {
        std::vector<uint8_t> tab(static_cast<size_t>(n_gids));
        for (int g = 0; g < n_gids; ++g) tab[g] = pad_state[g].load();
        PadStamp h{};
        std::memcpy(h.magic, "F16PAD01", 8);
        h.model_bytes = bytes; h.model_mtime = mtime; h.header_crc = model->sums.hdr.header_crc; h.n_gids = static_cast<uint32_t>(n_gids);
        std::memcpy(h.manifest, model->sums.manifest, 32);
        h.table_crc = crc32c(tab.data(), tab.size());
        const std::string path = pad_stamp_path(), tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        const bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 && std::fwrite(tab.data(), 1, tab.size(), f) == tab.size();
        std::fclose(f);
        if (!ok || !MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) DeleteFileA(tmp.c_str());   // a lost stamp only means the next start checks again
    }
    // 1 = padding of expert g is zero in the file, 2 = not zero, 3 = unreadable (never stamped).
    int pad_check_one(FileReader& fr, uint8_t* page, int g) const {
        if (pad[g] == 0) return 1;
        if (pad[g] > 4096) return 2;
        const BFuzedExpertEntry& e = model->expert_table[g];
        if (!fr.read_at(e.file_offset + e.total_bytes - 4096, page, 4096)) return 3;
        for (size_t i = 4096 - pad[g]; i < 4096; ++i)
            if (page[i] != 0) return 2;
        return 1;
    }
    void load_paddings() {
        const double t0 = now_s();
        if (const std::vector<uint8_t>& known = model->sums.padding; !known.empty()) {
            int zero = 0;
            for (int g = 0; g < n_gids; ++g) pad_state[g].store(known[static_cast<size_t>(g)]), zero += known[static_cast<size_t>(g)] == 1;
            emit("scrub: the model file says which paddings of its " + std::to_string(n_gids) + " expert slots are zero: " + std::to_string(zero) + " (0 file reads)");
            pads_ready.store(true);
            return;
        }
        uint64_t bytes = 0, mtime = 0;
        const bool have_id = f16_file_identity(model_path, bytes, mtime);
        if (have_id && pad_stamp_load(bytes, mtime)) {
            char b[200];
            std::snprintf(b, sizeof(b), "scrub: zero padding of %d expert slots known from the pad stamp (0 file reads, %.3f s)", n_gids, now_s() - t0);
            emit(b);
            pads_ready.store(true);
            return;
        }
        const int n_readers = std::max(1, std::min(8, n_gids));
        std::atomic<int> next{0}, n_bad{0}, n_unreadable{0};
        auto reader = [&]() {
            FileReader fr;
            AlignedBuf page = alloc_aligned(4096);
            const bool open_ok = fr.open(model_path, true) && page;
            for (int g; (g = next.fetch_add(1)) < n_gids;) {
                const int r = open_ok ? pad_check_one(fr, page.get(), g) : 3;
                if (r == 1) { pad_state[g].store(1); continue; }
                pad_state[g].store(2);
                if (r == 3) ++n_unreadable; else ++n_bad;
                if (r == 3 || n_bad.load() <= 8)
                    emit("warning: the padding of expert gid " + std::to_string(g) + (r == 3 ? " could not be read from" : " is not zero in") + " the model file: that slot is not scrubbed");
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < n_readers; ++i) th.emplace_back(reader);
        for (std::thread& t : th) t.join();
        bool saved = false;
        if (have_id && n_unreadable.load() == 0) { pad_stamp_save(bytes, mtime); saved = true; }
        char b[260];
        std::snprintf(b, sizeof(b), "scrub: zero padding of %d expert slots checked in the model file before decode: %d not zero, %d unreadable, %d readers, %.2f s; pad stamp %s",
                      n_gids, n_bad.load(), n_unreadable.load(), n_readers, now_s() - t0, saved ? "written" : "NOT written");
        emit(b);
        pads_ready.store(true);
    }
    // A table lookup (state 0 = the pad pass has not run: not scrubbed). Never touches the file.
    bool padding_ok(int g) const { return pad_state[g].load(std::memory_order_relaxed) == 1; }

    // -------------------------------------------------------------------------------------------------------------------------
    // good bytes of an expert from the file (direct I/O), verified against the sidecar; up to 3 attempts.
    bool read_good_expert(int gid, AlignedBuf& out) {
        const BFuzedExpertEntry& e = model->expert_table[gid];
        FileReader fr;
        if (!fr.open(model_path, true)) return false;
        AlignedBuf b = alloc_aligned(e.total_bytes);
        for (int t = 0; t < 3; ++t) {
            if (fr.read_at(e.file_offset, b.get(), e.total_bytes) && crc32c(b.get(), e.total_bytes) == model->sums.experts[gid]) {
                out = b;
                return true;
            }
            Sleep(20);
        }
        return false;
    }
    // The adapters merged into the file's bytes of a tensor, as the loader has done it. The output head takes 3.5 GB of RAM for a moment.
    bool merge_again(const DenseSeg& s, AlignedBuf& b) {
        try {
            std::vector<uint8_t> merged;
            std::string why;
            if (s.kind != DenseKind::Verbatim || !lora::merge_dense_tensor(dtable[s.file_idx], b.get(), *s.adapters, 0, merged, nullptr, why) || merged.size() != s.bytes) return false;
            b = alloc_aligned(merged.size());
            if (b) std::memcpy(b.get(), merged.data(), merged.size());
            return b != nullptr;
        } catch (const std::exception&) {
            return false;
        }
    }
    bool read_good_dense(const DenseSeg& s, AlignedBuf& out) {
        FileReader fr;
        if (!fr.open(model_path, true)) return false;
        AlignedBuf b = alloc_aligned(s.file_len);
        for (int t = 0; t < 3; ++t) {
            if (fr.read_range(s.file_off, b.get(), s.file_len) && crc32c(b.get(), s.file_len) == model->sums.dense[s.file_idx]) {
                out = b;
                return !s.adapters || merge_again(s, out);
            }
            Sleep(20);
        }
        return false;
    }

    bool recently_far(Tier t, int slot) {
        std::lock_guard<std::mutex> lk(far_mtx);
        const double n = now_s();
        for (auto& f : far_seen)
            if (f.first.first == static_cast<int>(t) && f.first.second == slot && n - f.second < 120.0) return true;
        return false;
    }
    void note_far(Tier t, int slot) {
        std::lock_guard<std::mutex> lk(far_mtx);
        const double n = now_s();
        for (auto& f : far_seen)
            if (f.first.first == static_cast<int>(t) && f.first.second == slot) { f.second = n; return; }
        if (far_seen.size() > 4096) far_seen.clear();
        far_seen.push_back({{static_cast<int>(t), slot}, n});
    }
    bool already_queued(Tier t, int slot, int gid) {
        std::lock_guard<std::mutex> lk(rep_mtx);
        for (const Repair& r : reps)
            if (r.tier == t && r.slot == slot && r.gid == gid) return true;
        return false;
    }
    void queue_repair(Repair&& r) {
        std::lock_guard<std::mutex> lk(rep_mtx);
        reps.push_back(std::move(r));
    }

    Stamp stamp_of(Tier t, int slot) const {
        const std::vector<Stamp>& v = (t == Tier::Ram) ? ram_stamp : vram_stamp;
        return (slot >= 0 && slot < static_cast<int>(v.size())) ? v[slot] : Stamp{};
    }
    std::string live_text(Tier tier, int gid) {
        if (tier != Tier::Ram) return "VRAM";
        int32_t e2s = -2;
        if (!read_dev_i32(dv.e2s ? dv.e2s + gid : nullptr, e2s)) return "unknown";
        return e2s < 0 ? "RAM" : "VRAM slot " + std::to_string(e2s) + " (this RAM copy is stale-valid: it is read only after that expert is evicted)";
    }
    // Snapshot of an expert copy at the first sighting, for the forensic diff when the damage heals before the re-check.
    AlignedBuf snapshot(Tier tier, int slot, int gid) {
        AlignedBuf b = alloc_aligned(cbytes[gid]);
        if (!b) return b;
        if (tier == Tier::Ram) {
            std::lock_guard<std::recursive_mutex> lk(ram_mtx);
            const uint8_t* rp = ram_ptr(slot);
            if (!rp) return AlignedBuf();
            std::memcpy(b.get(), rp, cbytes[gid]);
        }
        else if (!fetch_device(class_slot_ptr(dv.pool, dv.cls, slot), cbytes[gid], b.get())) return AlignedBuf();
        return b;
    }

    // Confirms a stable mismatch of an expert copy: compares the bytes with the file blob, logs the event and queues the repair.
    // `cur` = host-visible bytes of the copy (RAM slot, or a staging copy of the VRAM slot), cbytes[gid] long.
    void confirm_expert(Tier tier, const Suspect& s, const uint8_t* cur) {
        const int slot = s.slot, gid = s.gid;
        if (already_queued(tier, slot, gid)) return;                // seen again before the engine's quiescent point: one event per fault
        AlignedBuf good;
        EvIn e;
        e.tier = tier; e.slot = slot; e.gid = gid; e.pass_no = s.pass_no;
        e.persistent = "yes (same CRC at the re-read " + std::to_string(static_cast<int>((now_s() - s.t_first) * 1000.0 + 0.5)) + " ms later)";
        e.live = live_text(tier, gid);
        e.used = used_text(tier, gid, stamp_of(tier, slot));
        if (!read_good_expert(gid, good)) {
            card_damage += tier != Tier::Ram;
            mismatches++;
            unrepaired++;
            n_events++;
            e.diff_note = "the model file copy was not read";
            e.repair = "NO (the model file copy does not verify against the sidecar either)";
            log_event(e);
            return;
        }
        const DiffInfo d = diff_blobs(cur, good.get(), cbytes[gid]);
        if (d.bits == 0) { transient++; return; }                   // it matches now: it was being rewritten
        const uint64_t total_bits = static_cast<uint64_t>(cbytes[gid]) * 8;
        if (d.bits * 100 > total_bits) {                            // > 1% of the bits differ: not this expert (stale mapping)
            far_ignored++;
            note_far(tier, slot);
            return;
        }
        mismatches++;
        n_events++;
        card_damage += tier != Tier::Ram;
        e.d = &d;
        e.repair = "queued";
        Repair r;
        r.tier = tier; r.slot = slot; r.gid = gid; r.good = good; r.good_bytes = model->expert_table[gid].total_bytes; r.bits = d.bits;
        r.where = place_text(tier, slot, "") + " " + expert_text(gid);
        r.t_detect = now_s();
        r.event_id = log_event(e, &r);
        queue_repair(std::move(r));
        pending_ref->store(1, std::memory_order_relaxed);
        if (opt.wake) opt.wake();
    }
    std::atomic<int>* pending_ref = nullptr;

    // The mismatch of an expert copy was gone (or kept changing) at the re-read. A cache slot that is rewritten while the scrub reads it looks
    // like this and is benign; a flip that heals, or a flaky read, looks the same. The first-sighting snapshot decides: damage of a few bits
    // against the model file while the slot kept the same expert is logged (nothing to repair); anything else is only counted.
    void transient_expert(Tier tier, const Suspect& s, const std::string& why) {
        transient++;
        if (!s.snap) return;
        AlignedBuf good;
        if (!read_good_expert(s.gid, good)) return;
        const DiffInfo d = diff_blobs(s.snap.get(), good.get(), cbytes[s.gid]);
        if (d.bits == 0 || d.bits * 100 > static_cast<uint64_t>(cbytes[s.gid]) * 8) return;
        n_events++;
        n_events_transient++;
        EvIn e;
        e.tier = tier; e.slot = s.slot; e.gid = s.gid; e.pass_no = s.pass_no; e.d = &d;
        e.persistent = "no (" + why + ")";
        e.live = live_text(tier, s.gid);
        e.used = used_text(tier, s.gid, stamp_of(tier, s.slot));
        e.repair = "none needed (the copy is clean again; it is NOT known why it differed at the first read)";
        log_event(e);
    }

    bool device_mode_ok() const { return cache && cache->in_device_mode(); }

    // --- RAM tier -----------------------------------------------------------------------------------------------------------
    // Host CRC of one pool slot against its holder; true = ok / skipped, false = mismatch (value in `seen`).
    bool ram_check(int slot, int gid, uint32_t& seen) {
        std::lock_guard<std::recursive_mutex> lk(ram_mtx);
        const uint8_t* rp = ram_ptr(slot);
        if (!rp) { seen = expert_target(gid); return true; }                        // the chunk is given back: nothing to read (the layout epoch discards the pass anyway)
        const uint32_t crc = crc32c(rp, cbytes[gid]);                               // prefix CRC
        const uint32_t f = crcmath::mul(~crc, xp[gid]);                             // register after prefix + zero pad
        seen = f;
        return f == expert_target(gid);
    }
    // true = settled (transient / confirmed / ignored), false = still changing: look again later
    bool ram_confirm(Suspect& s) {
        uint32_t seen = 0;
        bool clean = true, moved = false;
        AlignedBuf cur;   // a private copy of the bytes, taken in the same quiet window as the CRC: a confirmed event is compared with this, not with the live slot
        const bool got = quiet_read(s.slot, kActTriesConfirm, [&] {
            int32_t h = -2;
            cur.reset();
            moved = !read_dev_i32(dv.holder + s.slot, h) || h != s.gid;
            if (moved) return;
            clean = ram_check(s.slot, s.gid, seen);
            if (!clean && seen == s.seen) cur = snapshot(Tier::Ram, s.slot, s.gid);
        });
        if (!got) { act_skipped++; return true; }                                   // no quiet window: this pass cannot judge it (a real fault is seen again by the next pass)
        if (!ep_ok(confirm_ep)) { layout_discards++; return true; }                 // the layout moved under the re-read: the result means nothing
        if (moved) { transient++; return true; }                                    // the slot holds another expert now: it was rewritten
        if (clean) { transient_expert(Tier::Ram, s, "the copy was clean at the re-read"); return true; }
        if (seen != s.seen) {                                                       // rewritten by the cache meanwhile
            s.seen = seen;
            if (s.tries < 3) return false;
            transient_expert(Tier::Ram, s, "the CRC kept changing over 3 re-reads");
            return true;
        }
        if (!cur) { act_skipped++; return true; }
        confirm_expert(Tier::Ram, s, cur.get());
        return true;
    }

    // --- VRAM experts ---------------------------------------------------------------------------------------------------------
    // returns: 1 ok, 0 mismatch (seen set), -1 skipped (empty slot / in flux / error)
    int vram_check(int slot, int& gid_out, uint32_t& seen) {
        GpuCrcResult r{};
        if (!gpu_slot(slot, r)) return -1;
        vq_quiet = !dv.act_seq || ((r.act_max & 1) == 0 && r.act_max == 0x7fffffff - r.act_min_inv);
        gid_out = r.gid;
        if (r.gid < 0 || r.gid >= n_gids || !padding_ok(r.gid)) return -1;
        const uint32_t S = r.reg ^ crcmath::mul(0xFFFFFFFFu, xn[r.gid]);            // register after the prefix
        const uint32_t f = crcmath::mul(S, xp[r.gid]);
        seen = f;
        return f == expert_target(r.gid) ? 1 : 0;
    }
    bool vram_confirm(Suspect& s) {
        int gid = -1;
        uint32_t seen = 0;
        int rc = -1;
        AlignedBuf cur;   // the bytes of a persistent mismatch, copied in the same quiet window as the CRC
        const bool got = vram_quiet_read(kActTriesVram, [&] {
            cur.reset();
            rc = vram_check(s.slot, gid, seen);
            if (vq_quiet && rc == 0 && gid == s.gid && seen == s.seen) vram_copy_quiet(s.slot, gid, cur);
        });
        if (!got) { act_skipped++; return true; }                                   // no quiet window: this pass cannot judge it (a real fault is seen again by the next pass)
        if (!ep_ok(confirm_ep)) { layout_discards++; return true; }                 // the layout moved under the re-read: the result means nothing
        if (rc < 0 || gid != s.gid) { transient++; return true; }                   // the slot holds another expert now: it was rewritten
        if (rc == 1) { transient_expert(Tier::Vram, s, "the copy was clean at the re-read"); return true; }
        if (seen != s.seen) {
            s.seen = seen;
            if (s.tries < 3) return false;
            transient_expert(Tier::Vram, s, "the CRC kept changing over 3 re-reads");
            return true;
        }
        if (!cur) return true;
        confirm_expert(Tier::Vram, s, cur.get());
        return true;
    }

    // --- dense --------------------------------------------------------------------------------------------------------------
    bool dense_full(const DenseSeg& s, uint32_t& crc) {
        uint32_t raw0 = 0;
        if (!gpu_range_big(s.ptr, s.bytes, raw0)) return false;
        crc = crc_of_raw0(raw0, s.bytes);
        return true;
    }
    bool dense_confirm(Suspect& s) {
        DenseSeg& seg = dense[s.gid];
        if (already_queued(Tier::Dense, -1, s.gid)) return true;
        uint32_t crc = 0;
        if (!dense_full(seg, crc)) return true;
        EvIn e;
        e.tier = Tier::Dense; e.slot = -1; e.what = seg.name; e.pass_no = s.pass_no;
        e.used = used_text(Tier::Dense, -1, dense_stamp[s.gid]);
        char nb[160];
        if (crc == seg.golden) {
            // Dense weights are never rewritten while the engine runs, so a mismatch that heals is a real soft error (or a bad read), not a race.
            transient++;
            n_events++;
            n_events_transient++;
            std::snprintf(nb, sizeof(nb), "no (the first read gave CRC %08x, the re-read %08x as expected)", s.seen, crc);
            e.persistent = nb;
            e.diff_note = "bytes not captured at the first read";
            e.repair = "none needed (the copy is clean again; it is NOT known why it differed at the first read)";
            log_event(e);
            return true;
        }
        AlignedBuf cur = alloc_aligned(seg.bytes);
        if (!fetch_device(seg.ptr, seg.bytes, cur.get())) return true;
        AlignedBuf good;
        DiffInfo d;
        ++card_damage;
        e.persistent = "yes (the full re-read gives the same wrong CRC)";
        if (seg.kind == DenseKind::Verbatim) {
            if (!read_good_dense(seg, good)) {
                mismatches++; unrepaired++; n_events++;
                e.diff_note = "the model file copy was not read";
                e.repair = "NO (the model file copy does not verify against the sidecar either)";
                log_event(e);
                return true;
            }
            d = diff_blobs(cur.get(), good.get(), seg.bytes);
            e.d = &d;
        } else {
            d.bits = 1;   // derived tensors: no byte reference without re-decoding; the repair path decodes
            std::snprintf(nb, sizeof(nb), "%s copy: CRC %08x != reference %08x", seg.kind == DenseKind::Decoded ? "decoded" : "HCC", crc, seg.golden);
            e.diff_note = nb;
        }
        mismatches++;
        n_events++;
        Repair r;
        r.tier = Tier::Dense; r.slot = -1; r.gid = s.gid; r.good = good; r.good_bytes = seg.file_len; r.bits = d.bits;
        r.where = place_text(Tier::Dense, -1, seg.name);
        r.t_detect = now_s();
        if ((seg.kind == DenseKind::Decoded || seg.kind == DenseKind::Hcc) && !read_good_dense(seg, r.good)) {
            unrepaired++;
            e.repair = "NO (the model file copy does not verify against the sidecar)";
            log_event(e);
            return true;
        }
        e.repair = "queued";
        r.event_id = log_event(e, &r);
        queue_repair(std::move(r));
        pending_ref->store(1, std::memory_order_relaxed);
        if (opt.wake) opt.wake();
        return true;
    }

    // Per-tensor slice accumulation state of the dense scan.
    struct DenseCursor { size_t seg = 0; uint64_t off = 0; uint32_t raw0 = 0; bool under_way() const { return seg || off; } } dcur;
    ScrubPass tensors;

    // One dense slice (<= dense_slice_bytes). Returns the number of bytes scanned (0 = nothing to scan, or the card has refused a call).
    uint64_t dense_step(std::vector<Suspect>& sus) {
        if (dense.empty()) return 0;
        if (!dcur.under_way()) tensors.begin(*act, now_s());
        DenseSeg& s = dense[dcur.seg];
        const uint64_t len = std::min<uint64_t>(opt.dense_slice_bytes, s.bytes - dcur.off);
        uint32_t r = 0;
        if (!gpu_range(s.ptr + dcur.off, len, r)) return 0;
        dcur.raw0 ^= crcmath::mul(r, crcmath::x_pow8(s.bytes - (dcur.off + len)));
        dcur.off += len;
        dense_bytes += len;
        if (dcur.off >= s.bytes) {
            const uint32_t crc = crc_of_raw0(dcur.raw0, s.bytes);
            ++dense_tensors;
            if (crc != s.golden) {
                Suspect su;
                su.tier = Tier::Dense; su.gid = static_cast<int>(dcur.seg); su.seen = crc; su.due = now_s() + 0.03;
                su.t_first = now_s(); su.pass_no = static_cast<uint32_t>(dense_passes.load() + 1);
                sus.push_back(su);
            } else {
                dense_stamp[dcur.seg] = Stamp{now_s(), win_gpu, -1};
            }
            dcur.seg++; dcur.off = 0; dcur.raw0 = 0;
            if (dcur.seg >= dense.size()) { dcur = DenseCursor{}; dense_passes++; dense_pass_s = now_s() - tensors.since; }
        }
        return len;
    }

    // -------------------------------------------------------------------------------------------------------------------------
    // The snapshot is valid for the layout epoch it was taken in (holder_ep): a layout write moves experts between RAM slots.
    void refresh_holder(std::vector<int32_t>& holder) {
        for (;;) {
            const uint32_t e0 = epoch_even();
            holder.resize(pool_slots);
            if (pool_slots > 0 && h_holder) {
                std::lock_guard<std::recursive_mutex> lk(gpu_mtx);
                cudaMemcpyAsync(h_holder, dv.holder, static_cast<size_t>(pool_slots) * 4, cudaMemcpyDeviceToHost, gs);
                wait_gpu();
                std::memcpy(holder.data(), h_holder, static_cast<size_t>(pool_slots) * 4);
            }
            int32_t w = -1;
            if (read_dev_i32(dv.window, w)) win_ram = w;
            holder_ep = e0;
            if (ep_ok(e0) || stop.load(std::memory_order_relaxed)) return;
            layout_discards++;
        }
    }

    // One pass over the RAM pool. `throttle`: pace to opt.ram_pass_seconds, faster while no request runs.
    void ram_pass(bool throttle, std::vector<Suspect>& sus) {
        if (pool_slots == 0) return;
        std::vector<int32_t> holder;
        refresh_holder(holder);
        uint64_t total = 0;
        for (int s = 0; s < pool_slots; ++s) if (holder[s] >= 0 && holder[s] < n_gids) total += cbytes[holder[s]];
        const double t0 = now_s();
        double due = t0;
        uint64_t done = 0;
        const double rate = throttle && opt.ram_pass_seconds > 0 ? static_cast<double>(total) / opt.ram_pass_seconds : 0.0;
        for (int s = 0; s < pool_slots && !stop.load(std::memory_order_relaxed); ++s) {
            if ((s & 255) == 255 || !ep_ok(holder_ep)) refresh_holder(holder);   // (also when a layout write invalidated the snapshot)
            const int g = holder[s];
            if (g < 0 || g >= n_gids || !padding_ok(g)) continue;
            if (throttle && !device_mode_ok()) {                                      // host path (prefill): the tables are stale
                if (!act->working()) return;                                          // and stay so until the next request
                Sleep(20);
                --s;
                continue;
            }
            uint32_t seen = 0;
            int gg = -1;                // the holder as it is at the read (the snapshot above may be older than a plan)
            bool ram_ok = true;
            AlignedBuf snap;            // first-sighting bytes of a mismatch, copied in the same quiet window as the CRC
            const bool got = quiet_read(s, kActTries, [&] {
                int32_t h = -2;
                snap.reset();
                ram_ok = true;
                gg = read_dev_i32(dv.holder + s, h) ? h : -1;
                if (gg < 0 || gg >= n_gids || !padding_ok(gg)) return;
                ram_ok = ram_check(s, gg, seen);
                if (!ram_ok) snap = snapshot(Tier::Ram, s, gg);
            });
            if (!ep_ok(holder_ep)) { layout_discards++; --s; continue; }          // the layout moved during the check: look at this slot again
            if (!got) { act_skipped++; continue; }                                // the cache never went quiet: the slot is looked at again by the next pass
            if (gg < 0 || gg >= n_gids || !padding_ok(gg)) continue;              // the slot changed hands since the snapshot
            if (!ram_ok) {
                Suspect su;
                su.tier = Tier::Ram; su.slot = s; su.gid = gg; su.seen = seen; su.due = now_s() + 0.03;
                su.t_first = now_s(); su.pass_no = static_cast<uint32_t>(ram_passes.load() + 1);
                su.snap = snap;
                sus.push_back(std::move(su));
            } else {
                ram_stamp[s] = Stamp{now_s(), win_ram, gg};
            }
            done += cbytes[gg];
            ram_bytes += cbytes[gg];
            ram_slots++;
            if (rate > 0 && asked.load() == ram_answered.load()) {
                due = std::max(due, now_s() - kScrubLate) + cbytes[gg] / (act->working() ? rate : rate * kScrubRestSpeed);
                if (const double ahead = due - now_s(); ahead > 0.0005) sleep_ms(ahead * 1000.0);
            }
            if (!sus.empty() && sus.front().due <= now_s()) run_suspects(sus, false);
        }
        if (done > 0 && !stop.load()) { ram_pass_s = now_s() - t0; ram_passes++; }
    }

    // One pass over the PLE row cache (batches of 1024 slots, a short sleep between batches so the reader's lock is never held long).
    void ple_pass(bool throttle) {
        if (!have_ple || stop.load(std::memory_order_relaxed)) return;
        const double t0 = now_s();
        for (size_t base = 0; base < ple.capacity && !stop.load(std::memory_order_relaxed); base += 1024) {
            const size_t end = std::min(ple.capacity, base + 1024);
            for (size_t s = base; s < end; ++s) {
                uint32_t row = 0, expect = 0;
                uint8_t dmg[256] = {};
                const int rc = ple.check_slot(s, &row, &expect, dmg);
                if (rc == 1) ple_rows++;
                else if (rc == 2) {
                    mismatches++;
                    repairs++;
                    n_events++;
                    DiffInfo d;
                    const bool located = locate_flips(dmg, expect, d);
                    EvIn e;
                    e.tier = Tier::Ple; e.slot = static_cast<int>(s); e.pass_no = static_cast<uint32_t>(ple_passes.load() + 1);
                    e.what = std::to_string(row) + " (cache slot " + std::to_string(s) + ")";
                    char nb[160];
                    std::snprintf(nb, sizeof(nb), "3 or more bits differ, or the shadow CRC itself was hit: CRC of the cached bytes %08x, expected %08x",
                                  crc32c(dmg, 256), expect);
                    if (located) e.d = &d; else e.diff_note = nb;
                    e.persistent = "n/a (the row is dropped at the first sighting; the CRC taken when it was read from the file is the reference)";
                    e.used = "unknown (the PLE row cache carries no use stamp)";
                    e.repair = "done (row dropped from the cache; it is re-read from the PLE file on its next use)";
                    log_event(e);
                }
            }
            if (throttle) sleep_ms(1.0);
        }
        ple_pass_s = now_s() - t0;
        ple_passes++;
    }

    // Re-checks every due suspect (all of them when `all`, waiting for their due time).
    void run_suspects(std::vector<Suspect>& sus, bool all) {
        std::vector<Suspect> keep;
        for (Suspect& s : sus) {
            if (!all && s.due > now_s()) { keep.push_back(s); continue; }
            if (all && s.due > now_s()) sleep_ms((s.due - now_s()) * 1000.0 + 1.0);
            ++s.tries;
            bool settled = true;
            confirm_ep = epoch_even();
            if (s.tier == Tier::Ram) { if (!recently_far(Tier::Ram, s.slot)) settled = ram_confirm(s); }
            else if (s.tier == Tier::Vram) { if (!recently_far(Tier::Vram, s.slot)) settled = vram_confirm(s); }
            else settled = dense_confirm(s);
            if (!settled) { s.due = now_s() + 0.03; keep.push_back(s); }
        }
        sus.swap(keep);
        if (all && !sus.empty()) run_suspects(sus, true);   // (bounded: tries < 3 settles every suspect)
    }

    // One VRAM expert slot.
    void vram_step(int slot, std::vector<Suspect>& sus) {
        int gid = -1;
        uint32_t seen = 0;
        int rc = -1;
        AlignedBuf snap;   // first-sighting bytes of a mismatch, copied in the same quiet window as the CRC
        const uint32_t ep = epoch_even();
        const bool got = vram_quiet_read(kActTriesVram, [&] {
            snap.reset();
            rc = vram_check(slot, gid, seen);
            if (vq_quiet && rc == 0) vram_copy_quiet(slot, gid, snap);
        });
        if (!ep_ok(ep)) { layout_discards++; return; }   // a layout write overlapped the read (slot may have moved / been rewritten): drop it silently
        if (!got) { act_skipped++; return; }             // the cache never went quiet: the slot is looked at again by the next pass
        if (rc < 0) return;
        vram_bytes += cbytes[gid];
        vram_slots++;
        if (rc == 0) {
            Suspect su;
            su.tier = Tier::Vram; su.slot = slot; su.gid = gid; su.seen = seen; su.due = now_s() + 0.03;
            su.t_first = now_s(); su.pass_no = static_cast<uint32_t>(vram_passes.load() + 1);
            su.snap = snap;
            sus.push_back(std::move(su));
        } else if (slot < static_cast<int>(vram_stamp.size())) {
            vram_stamp[slot] = Stamp{now_s(), win_gpu, gid};
        }
    }

    // -------------------------------------------------------------------------------------------------------------------------
    void ram_thread() {
        cudaSetDevice(kMainDevice);
        cudaStreamCaptureMode cm = cudaStreamCaptureModeRelaxed;   // this thread may make 'unsafe' CUDA calls while the engine captures a graph
        cudaThreadExchangeStreamCaptureMode(&cm);
        SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        if (opt.ram_core >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << opt.ram_core);
        const bool do_ram = opt.scrub_ram && pool_slots > 0;
        if (do_ram) while (!pads_ready.load() && !stop.load()) Sleep(20);
        std::vector<Suspect> sus;
        ScrubPass slots, rows;
        while (!stop.load()) {
            const uint64_t begun = act->begun();
            if (const uint64_t ask = asked.load(); ask != ram_answered.load()) {
                SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);                                         // somebody waits for this pass; a thread in the background gets nothing of a busy computer
                if (do_ram && device_mode_ok()) ram_pass(false, sus);
                ple_pass(false);
                run_suspects(sus, true);
                SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
                ram_answered = ask;
                act->wake();
                continue;
            }
            bool did = false;
            if (do_ram && device_mode_ok() && slots.due(*act, false, now_s())) {
                const uint64_t b0 = ram_bytes.load();
                slots.begin(*act, now_s());
                ram_pass(true, sus);
                run_suspects(sus, false);
                did = ram_bytes.load() != b0;
            }
            if (have_ple && now_s() - rows.since >= opt.ram_pass_seconds && rows.due(*act, false, now_s())) {
                rows.begin(*act, now_s());
                ple_pass(true);
                did = true;
            }
            if (did || stop.load()) continue;
            const auto changed = [&] { return stop.load() || act->begun() != begun || asked.load() != ram_answered.load(); };
            if (act->working()) {                                             // nothing to read right now
                act->wait([&] { return changed() || !act->working(); }, do_ram ? 0.1 : std::max(0.1, rows.since + opt.ram_pass_seconds - now_s()));
                continue;
            }
            run_suspects(sus, true);
            slots.work = rows.work = begun;
            if (opt.wake) opt.wake();
            act->wait(changed);
            behind_rest();
        }
    }

    // Everything on the card, one slice behind the other. It ends early when several copies are damaged: then the card has lost its memory, and more need not be known.
    void card_at_once(std::vector<Suspect>& sus) {
        dcur = DenseCursor{};
        const int limit = opt.scrub_vram && cache && device_mode_ok() ? std::min(cache->expert_slots(), dv.num_slots) : 0;
        for (int s = 0; s < limit && !stop.load() && sus.size() < 4; ++s) vram_step(s, sus);
        uint64_t left = 0;
        if (opt.scrub_dense) for (const DenseSeg& s : dense) left += s.bytes;
        for (uint64_t n = 1; left && n && !stop.load() && sus.size() < 4; left -= n) n = dense_step(sus);
        dcur = DenseCursor{};
        run_suspects(sus, true);
    }

    // Requests run again: the first one has the engine for itself for a moment, unless it ends before.
    void behind_rest() {
        act->wait([&] { return stop.load() || !act->working(); }, kScrubBehind);
    }

    void gpu_thread() {
        cudaSetDevice(kMainDevice);
        cudaStreamCaptureMode cm = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&cm);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        const struct Out { Impl& i; ~Out() { i.card_out = true, i.act->wake(); } } out{*this};                             // nobody waits for it any more
        std::string err;
        if (!prepare(err)) { if (!stop.load()) emit("scrub GPU thread: " + err); return; }
        std::vector<Suspect> sus;
        ScrubPass slots;
        int slot = 0;
        uint64_t n = 0;
        double due = now_s();
        const double period = 1.0 / std::max(1, opt.gpu_slices_per_s);
        const uint64_t every = static_cast<uint64_t>(std::max(2, opt.dense_turn_every));
        while (!stop.load()) {
            const bool working = act->working();
            const uint64_t begun = act->begun();
            if (const uint64_t ask = asked.load(); ask != card_answered.load()) {
                card_at_once(sus);
                slot = 0;
                card_answered = ask;
                act->wake();
                continue;
            }
            const int limit = opt.scrub_vram && cache ? std::min(cache->expert_slots(), dv.num_slots) : 0;
            const bool tables = limit <= 0 || device_mode_ok();
            if (working && !tables) { Sleep(20); continue; }
            if (slot >= limit) slot = 0;                                      // conversations have taken slots meanwhile
            const bool experts = limit > 0 && tables && slots.due(*act, slot > 0, now_s());
            const bool weights = opt.scrub_dense && !dense.empty() && tensors.due(*act, dcur.under_way(), now_s());
            if (!experts && !weights) {
                run_suspects(sus, true);
                slots.work = tensors.work = begun;
                slot = 0;
                if (opt.wake) opt.wake();
                act->wait([&] { return stop.load() || act->begun() != begun || asked.load() != card_answered.load(); });
                behind_rest();
                due = now_s();
                continue;
            }
            if ((n & 63) == 0) { int32_t w = -1; if (read_dev_i32(dv.window, w)) win_gpu = w; }
            if (experts && !(weights && n % every == every - 1)) {
                if (!slot) slots.begin(*act, now_s());
                vram_step(slot, sus);
                if (++slot >= limit) { slot = 0; vram_passes++; vram_pass_s = now_s() - slots.since; }
            } else if (dense_step(sus) == 0) {
                emit("scrub GPU thread: the card has refused a call");
                return;
            }
            if (!sus.empty() && sus.front().due <= now_s()) run_suspects(sus, false);
            ++n;
            // while requests run so many slices a second, else one behind the other: the sooner the card can rest
            due = std::max(due, now_s() - kScrubLate) + (working ? period : 0.0);
            if (const double ahead = due - now_s(); ahead > 0.0003) sleep_ms(ahead * 1000.0);
        }
    }

    // -------------------------------------------------------------------------------------------------------------------------
    int apply() {
        std::vector<Repair> work;
        {
            std::lock_guard<std::mutex> lk(rep_mtx);
            work.swap(reps);
        }
        int applied = 0;
        std::vector<Repair> deferred;
        std::string err;
        if (!init_gpu(err)) {
            std::lock_guard<std::mutex> lk(rep_mtx);
            for (auto& r : work) reps.push_back(std::move(r));
            return 0;
        }
        for (Repair& r : work) {
            if (r.tier == Tier::Ram || r.tier == Tier::Vram) {
                if (!device_mode_ok()) { deferred.push_back(std::move(r)); continue; }   // the tables are not authoritative now: later
                const int gid = r.gid;
                const size_t cb = cbytes[gid];
                if (r.tier == Tier::Ram) {
                    int32_t h = -2;
                    cudaMemcpy(&h, dv.holder + r.slot, 4, cudaMemcpyDeviceToHost);
                    if (h != gid) { transient++; resolve_event(r, "not needed", "RAM slot " + std::to_string(r.slot) + " was reassigned before the repair"); continue; }
                    uint32_t seen = 0;
                    if (ram_check(r.slot, gid, seen)) { transient++; resolve_event(r, "not needed", "the copy is fine again"); continue; }          // it is fine again
                    uint8_t* rw = const_cast<uint8_t*>(ram_ptr(r.slot));
                    if (!rw) { transient++; resolve_event(r, "not needed", "the RAM chunk of slot " + std::to_string(r.slot) + " was given back before the repair"); continue; }
                    std::memcpy(rw, r.good.get(), cb);
                    MemoryBarrier();
                    if (ram_check(r.slot, gid, seen)) { repairs++; ++applied; resolve_event(r, "yes", "rewritten from the model file (direct I/O, sidecar-verified), CRC verified"); }
                    else { unrepaired++; resolve_event(r, "NO", "the slot still fails its CRC after the rewrite"); }
                } else {
                    int32_t h = -2;
                    if (r.slot >= cache->expert_slots()) { transient++; resolve_event(r, "not needed", "VRAM slot out of range"); continue; }
                    cudaMemcpy(&h, dv.slot_gid + r.slot, 4, cudaMemcpyDeviceToHost);
                    if (h != gid) { transient++; resolve_event(r, "not needed", "VRAM slot " + std::to_string(r.slot) + " was reassigned before the repair"); continue; }
                    int g2 = -1;
                    uint32_t seen = 0;
                    if (vram_check(r.slot, g2, seen) == 1) { transient++; resolve_event(r, "not needed", "the copy is fine again"); continue; }
                    cudaMemcpy(class_slot_ptr(dv.pool, dv.cls, r.slot), r.good.get(), cb, cudaMemcpyHostToDevice);
                    cudaDeviceSynchronize();
                    if (vram_check(r.slot, g2, seen) == 1) { repairs++; ++applied; resolve_event(r, "yes", "rewritten from the model file (direct I/O, sidecar-verified), CRC verified"); }
                    else { unrepaired++; resolve_event(r, "NO", "the slot still fails its CRC after the rewrite"); }
                }
            } else if (r.tier == Tier::Dense) {
                DenseSeg& s = dense[r.gid];
                uint32_t crc = 0;
                if (dense_full(s, crc) && crc == s.golden) { transient++; resolve_event(r, "not needed", "the tensor is fine again"); continue; }
                bool ok = false;
                if (s.kind == DenseKind::Verbatim) {
                    ok = cudaMemcpy(const_cast<uint8_t*>(s.ptr), r.good.get(), s.bytes, cudaMemcpyHostToDevice) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
                } else if (s.kind == DenseKind::Hcc) {
                    // HCC copy: the file holds the matrix as raw BF16 (or as a Dict3B blob, decoded first); re-encode into the SAME blob (hc_comp_rebuild verifies the round trip).
                    void* tmp = nullptr;
                    uint16_t* raw = nullptr;
                    if (cudaMalloc(&tmp, s.file_len + 4096) == cudaSuccess) {
                        if (cudaMemcpy(tmp, r.good.get(), s.file_len, cudaMemcpyHostToDevice) == cudaSuccess) {
                            if (s.file_codec == kCodecTensorDict3B || s.file_codec == kCodecBFuzedQ) {
                                if (cudaMalloc(reinterpret_cast<void**>(&raw), static_cast<size_t>(s.rows) * s.cols * 2 + 4096) == cudaSuccess) {
                                    ok = decode_stored_dense(s.file_codec, tmp, s.file_len, s.rows, s.cols, raw);
                                }
                            } else if (s.file_len == static_cast<uint64_t>(s.rows) * s.cols * 2) {
                                raw = static_cast<uint16_t*>(tmp);
                                ok = true;
                            }
                            ok = ok && hc_comp_rebuild(s.ptr, raw, nullptr);
                        }
                        if (raw && raw != tmp) cudaFree(raw);
                        cudaFree(tmp);
                    }
                } else if (s.transcoded) {   // transcoded twin: the file's form-0 blob is transcoded again and replaces the damaged form-4 blob (same size)
                    void* f4 = nullptr;
                    size_t f4_bytes = 0;
                    std::string terr;
                    if (bq_transcode_f0_to_f4_alloc(r.good.get(), s.file_len, &f4, &f4_bytes, nullptr, terr, nullptr)) {
                        ok = f4_bytes == s.bytes && cudaMemcpy(const_cast<uint8_t*>(s.ptr), f4, s.bytes, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                             cudaDeviceSynchronize() == cudaSuccess;
                        bq_transcode_free(f4);
                    }
                } else {   // decoded twin: stored blob -> decode into the arena slot (as the loader does)
                    void* tmp = nullptr;
                    if (cudaMalloc(&tmp, s.file_len + 4096) == cudaSuccess) {
                        if (cudaMemcpy(tmp, r.good.get(), s.file_len, cudaMemcpyHostToDevice) == cudaSuccess) {
                            ok = decode_stored_dense(s.file_codec, tmp, s.file_len, s.rows, s.cols,
                                                     reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(s.ptr)));
                        }
                        cudaFree(tmp);
                    }
                }
                if (ok && dense_full(s, crc) && crc == s.golden) { repairs++; ++applied; resolve_event(r, "yes", "rewritten from the model file, CRC verified"); }
                else { unrepaired++; resolve_event(r, "NO", "the tensor still fails its CRC after the rewrite"); }
            }
        }
        {
            std::lock_guard<std::mutex> lk(rep_mtx);
            for (auto& r : deferred) reps.push_back(std::move(r));
            pending_ref->store(reps.empty() ? 0 : 1, std::memory_order_relaxed);
        }
        return applied;
    }
};

// ---------------------------------------------------------------------------------------------------------------------------
IntegrityScrub::IntegrityScrub() : p_(new Impl) { p_->pending_ref = &pending_; }
IntegrityScrub::~IntegrityScrub() { stop(); }

bool IntegrityScrub::init(const LoadedModel& model, ExpertCache* cache, const ScrubOptions& opt, std::string& err) {
    p_->model = &model;
    p_->cache = cache;
    p_->opt = opt;
    if (opt.activity) p_->act = opt.activity;
    p_->reads_at_init = g_scrub_file_reads.load();
    if (!opt.enabled) return true;
    return p_->bind(err);
}
void IntegrityScrub::set_ple_cache(const PleCacheView& v) { p_->ple = v; p_->have_ple = v.capacity > 0 && static_cast<bool>(v.check_slot); }

void IntegrityScrub::start() {
    if (!p_->opt.enabled || !p_->bound || running_.exchange(true)) return;
    p_->stop.store(false);
    p_->reads_at_start = g_scrub_file_reads.load();
    if (p_->cache) {   // layout writers (ExpertCache::LayoutWrite) hold the scrub's GPU mutex: no CRC kernel is in flight across a boundary change
        Impl* im = p_.get();
        p_->cache->set_layout_quiesce([im](bool lock) {
            if (lock) { im->gpu_mtx.lock(); im->ram_mtx.lock(); }   // always in this order; the scrub never waits for the GPU mutex while it holds the RAM one
            else { im->ram_mtx.unlock(); im->gpu_mtx.unlock(); }
        });
    }
    p_->th_gpu = std::thread([this] { p_->gpu_thread(); });
    if ((p_->opt.scrub_ram && p_->pool_slots > 0) || p_->have_ple) p_->th_ram = std::thread([this] { p_->ram_thread(); });
}
void IntegrityScrub::stop() {
    if (!running_.exchange(false)) return;
    p_->stop.store(true);
    p_->act->wake();
    if (p_->th_ram.joinable()) p_->th_ram.join();
    if (p_->th_gpu.joinable()) p_->th_gpu.join();
    if (p_->cache) p_->cache->set_layout_quiesce(nullptr);
    p_->reads_at_stop = g_scrub_file_reads.load();
    p_->emit(summary());
}
bool IntegrityScrub::verify(std::string& why) {
    Impl& i = *p_;
    if (!running_.load()) return true;
    const uint64_t before = i.card_damage.load(), ask = ++i.asked;
    i.act->wake();
    i.act->wait([&] { return (i.card_answered.load() >= ask || i.card_out.load()) && (i.ram_answered.load() >= ask || !i.th_ram.joinable()); });
    const uint64_t n = i.card_damage.load() - before;
    if (n) why = std::to_string(n) + (n == 1 ? " part of the model in VRAM is not what it was" : " parts of the model in VRAM are not what they were");
    return n == 0;
}

int IntegrityScrub::apply_repairs() {
    if (!p_->bound) return 0;
    if (!p_->cache) return p_->apply();
    ExpertCache::LayoutWrite lw(*p_->cache);   // repairs rewrite slots / RAM copies: the scrub reads nothing until it is over
    return p_->apply();
}

ScrubStats IntegrityScrub::stats() const {
    ScrubStats s;
    const Impl& i = *p_;
    s.ram_bytes = i.ram_bytes; s.ram_passes = i.ram_passes; s.ram_slots = i.ram_slots;
    s.vram_bytes = i.vram_bytes; s.vram_slots = i.vram_slots; s.vram_passes = i.vram_passes;
    s.dense_bytes = i.dense_bytes; s.dense_tensors = i.dense_tensors; s.dense_passes = i.dense_passes;
    s.ple_rows = i.ple_rows;
    s.mismatches = i.mismatches; s.transient = i.transient; s.repairs = i.repairs; s.unrepaired = i.unrepaired;
    s.events = i.n_events; s.events_transient = i.n_events_transient; s.ple_passes = i.ple_passes;
    {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(i.rep_mtx));
        s.pending = i.reps.size();
    }
    s.derived_dense = i.derived_dense;
    s.layout_discards = i.layout_discards;
    s.activity_retries = i.act_retries; s.activity_skipped = i.act_skipped;
    s.stale_ignored = i.far_ignored;
    s.file_reads_before_start = i.reads_at_start >= i.reads_at_init ? i.reads_at_start - i.reads_at_init : 0;
    s.file_reads_since_start = (running_.load() ? g_scrub_file_reads.load() : i.reads_at_stop) - i.reads_at_start;
    s.ram_pass_s = i.ram_pass_s; s.vram_pass_s = i.vram_pass_s; s.dense_pass_s = i.dense_pass_s;
    return s;
}

std::string IntegrityScrub::summary() const {
    if (!p_->opt.enabled) return "";
    const ScrubStats s = stats();
    std::string more;
    bool damaged = s.events != 0;
    char b[1000];
    // K counts every confirmed damage that is not repaired, including repairs that were queued and never applied.
    std::snprintf(b, sizeof(b),
                  "scrub: passes %llu/%llu/%llu/%llu, events %llu, repaired %llu, unrepaired %llu | RAM %.1f GB, VRAM experts %.1f GB, dense %.1f GB, PLE rows %llu; "
                  "transient (benign or healed) %llu, of which logged %llu, pending repairs %llu | file reads before start %llu, since start %llu (suspect checks and repairs only), stale-mapping suspects ignored %llu%s%s",
                  static_cast<unsigned long long>(s.ram_passes), static_cast<unsigned long long>(s.vram_passes),
                  static_cast<unsigned long long>(s.dense_passes), static_cast<unsigned long long>(s.ple_passes),
                  static_cast<unsigned long long>(s.events), static_cast<unsigned long long>(s.repairs),
                  static_cast<unsigned long long>(s.unrepaired + s.pending), s.ram_bytes / 1e9, s.vram_bytes / 1e9, s.dense_bytes / 1e9,
                  static_cast<unsigned long long>(s.ple_rows), static_cast<unsigned long long>(s.transient),
                  static_cast<unsigned long long>(s.events_transient), static_cast<unsigned long long>(s.pending),
                  static_cast<unsigned long long>(s.file_reads_before_start),
                  static_cast<unsigned long long>(s.file_reads_since_start), static_cast<unsigned long long>(s.stale_ignored),
                  more.c_str(), damaged ? "  *** MEMORY CORRUPTION WAS DETECTED ***" : "");
    return b;
}

}  // namespace bfuzed
