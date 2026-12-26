#pragma once
// Startup memory contract: how much VRAM and RAM the engine may take, from the user's --vram / --ram (or the defaults) and the
// state of the machine. Pure host code: the machine is described by two probe structs, so every decision is testable on made-up
// machines.
//
//   --vram <GB|P%>   ceiling on what the engine allocates on the card. Default: free memory at start minus a margin.
//   --ram  <GB|P%>   ceiling on what the engine takes from host RAM. Default: available memory minus the reserve.
//   --ram-reserve <GB|P%>   RAM the machine keeps available for the system and the desktop (the plan's margin and the RAM watcher's
//                    reserve). Default: 5 % of the machine's RAM, at least 1.5 GB, at most 8 GB.
//
// GB means 2^30 bytes (GiB), MB means 2^20 bytes (MiB); a bare number is GB; P% is a percentage of the card's total memory / of
// the machine's physical RAM.
//
// A default margin / reserve may shrink, down to a floor, when it alone keeps the musts from fitting. An explicit value is never shrunk:
// if it does not fit, or asks for more than the machine can give, the resolver refuses with the numbers and the options.
#include <cstdint>
#include <functional>
#include <string>

namespace bfuzed {
constexpr uint64_t kMemGiB = 1ull << 30;
constexpr uint64_t kMemMiB = 1ull << 20;

// ---- size parsing ----------------------------------------------------------------------------------------------------------
struct MemSpec {
    bool given = false;     // the option was on the command line
    bool percent = false;   // value is a percentage (0, 100]
    double value = 0.0;     // GiB, or percent
};

// Accepts "24", "24GB", "24G", "24GiB", "512MB", "512M", "512MiB", "0.5GB", "75%" (case-insensitive, no spaces). Zero, negative,
// non-numeric, an unknown unit and a percentage above 100 are rejected with a message in `err`.
bool parse_mem_spec(const std::string& text, MemSpec& out, std::string& err);

// Bytes the spec asks for, given the machine's total (used for percentages).
uint64_t mem_spec_bytes(const MemSpec& spec, uint64_t total_bytes);

// ---- machine description ---------------------------------------------------------------------------------------------------
struct HostProbe {
    uint64_t total = 0;            // physical RAM
    uint64_t avail_phys = 0;       // can be reused at once (standby + free + zero lists)
    uint64_t avail_commit = 0;     // commit headroom (page file included)
    uint64_t pin_room = UINT64_MAX;  // how much more page-locked memory the OS lets this process register (UINT64_MAX = unknown)
};

struct DeviceProbe {
    uint64_t total = 0;
    uint64_t free = 0;
    uint64_t held = 0;    // of what is not free: the engine's own by now. Only for the sentences, where a need counts it, too
};

// ---- policy: the numbers of the contract -----------------------------------------------------------------------------------
struct MemPolicy {
    double vram_margin_gib = 1.5;        // default: kept free on the card
    double vram_margin_floor_gib = 1.0;  // a default margin never shrinks below this
    double vram_hard_floor_gib = 0.25;   // an explicit --vram never leaves less than this free
    // The RAM reserve (what stays available after the engine has taken its share): by default a share of the machine's RAM between a
    // minimum and a maximum; --ram-reserve (ram_reserve) replaces it and is never shrunk.
    double ram_reserve_frac = 0.05;      // default reserve = this share of the machine's RAM ...
    double ram_reserve_min_gib = 1.5;    // ... at least this ...
    double ram_reserve_max_gib = 8.0;    // ... at most this
    double ram_margin_floor_gib = 1.0;   // a default reserve may shrink, when the musts do not fit, to max(this, ram_margin_floor_frac * total), never above the reserve itself
    double ram_margin_floor_frac = 0.02;
    MemSpec ram_reserve;                 // --ram-reserve (given = explicit)
    // The engine's own host memory that is not the expert pool and still comes after the plan (staging, buffers of the first requests, vision
    // when it is used). The plan leaves it free on top of the reserve, so a loaded and idle engine keeps reserve + this available.
    double ram_later_gib = 1.5;
};

// What the engine must be able to place for the chosen caps (computed by the caller from the planner). `short_bytes` is 0 when
// the caps are enough; `need_bytes` is the cap at which they would be; `detail` names the parts for the refusal text.
struct MustsResult {
    uint64_t short_bytes = 0;
    uint64_t need_bytes = 0;
    std::string detail;
};
using VramMusts = std::function<MustsResult(uint64_t vram_cap)>;
using RamMusts = std::function<MustsResult(uint64_t ram_cap, uint64_t pinned_cap)>;

// ---- results ---------------------------------------------------------------------------------------------------------------
struct VramBudget {
    uint64_t cap = 0;               // what the engine may allocate
    double margin_gib = 0.0;        // what stays free of the card's free memory (for an explicit cap: free - cap)
    bool margin_degraded = false;
    bool explicit_cap = false;
    uint64_t max_possible = 0;      // free minus the hard floor
};

struct RamBudget {
    uint64_t cap = 0;               // all host memory the engine may take
    uint64_t pinned_cap = 0;        // ... of which page-locked (cap limited by the pin room)
    double margin_gib = 0.0;        // default cap: what stays available (the reserve, possibly shrunk to fit)
    bool margin_degraded = false;
    bool explicit_cap = false;
    uint64_t max_possible = 0;
    uint64_t reserve_bytes = 0;     // the reserve in force: what the plan and the RAM watcher keep available (also with an explicit --ram)
    bool reserve_explicit = false;  // --ram-reserve was given
};

// The default RAM reserve of a machine with `total_bytes` of RAM: ram_reserve_frac of it, clamped to [ram_reserve_min_gib, ram_reserve_max_gib].
uint64_t default_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes);
// The reserve the policy asks for on this machine: --ram-reserve when given (a percentage is of the machine's RAM), else the default.
uint64_t requested_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes);
// What of it has to stay at the very least: all of one that somebody has set, else the floor to which the default one shrinks for a start that would not fit otherwise.
uint64_t least_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes);

// Each returns true and fills `out`, or returns false with the full refusal text in `err`.
bool resolve_vram(const MemSpec& spec, const DeviceProbe& dev, const MemPolicy& pol, const VramMusts& musts, VramBudget& out,
                  std::string& err);
bool resolve_ram(const MemSpec& spec, const HostProbe& host, const MemPolicy& pol, const RamMusts& musts, RamBudget& out,
                 std::string& err);

// One-line summaries for the start-up log (both GiB and MiB).
std::string describe_vram(const VramBudget& b, const DeviceProbe& dev);
std::string describe_ram(const RamBudget& b, const HostProbe& host);

// Number formatting shared by the messages: "21.4 GB (21,914 MiB)".
std::string format_mem(uint64_t bytes);
std::string format_gb(uint64_t bytes);                        // "11.8 GB", for sentences

// Available RAM for planning: what can be reused at once, limited by the commit headroom.
inline uint64_t host_available(const HostProbe& h) { return h.avail_phys < h.avail_commit ? h.avail_phys : h.avail_commit; }

}  // namespace bfuzed
