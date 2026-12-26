// Startup memory contract (memory/memory_contract.hpp): size parsing, margin resolution, refusal texts. Pure host code.
#include "memory/memory_contract.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "util/console.hpp"

namespace bfuzed {
namespace {
double to_gib(uint64_t b) { return static_cast<double>(b) / static_cast<double>(kMemGiB); }
uint64_t gib_to_bytes(double g) { return g <= 0.0 ? 0 : static_cast<uint64_t>(g * static_cast<double>(kMemGiB)); }
uint64_t sub_floor0(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

std::string with_commas(uint64_t v) {
    std::string d = std::to_string(v), out;
    const int n = static_cast<int>(d.size());
    for (int i = 0; i < n; ++i) {
        out += d[static_cast<size_t>(i)];
        if ((n - 1 - i) % 3 == 0 && i != n - 1) out += ',';
    }
    return out;
}

std::string gb(double g) {
    char b[48];
    std::snprintf(b, sizeof(b), "%.1f GB", g);
    return b;
}

std::string most(uint64_t bytes) {                            // as a value for --vram and --ram: never more than there is
    char b[48];
    std::snprintf(b, sizeof(b), "%.1f", std::floor(to_gib(bytes) * 10.0) / 10.0);
    return b;
}

// Largest cap in [lo, hi] for which `fits` holds, given that it does not hold at lo and does at hi (monotone). Resolution 1 MiB.
template <class Fits>
uint64_t smallest_passing_cap(uint64_t lo, uint64_t hi, Fits fits) {
    while (hi - lo > kMemMiB) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (fits(mid)) hi = mid; else lo = mid;
    }
    return hi;
}

}  // namespace

bool parse_mem_spec(const std::string& text, MemSpec& out, std::string& err) {
    if (text.empty()) { err = "empty value"; return false; }
    size_t i = 0;
    while (i < text.size() && (std::isdigit(static_cast<unsigned char>(text[i])) || text[i] == '.')) ++i;
    if (i == 0) { err = "'" + text + "' is not a size: expected a number, e.g. 24, 24GB, 512MiB or 75%"; return false; }
    const std::string num = text.substr(0, i);
    if (std::count(num.begin(), num.end(), '.') > 1) { err = "'" + text + "' is not a number"; return false; }
    const double v = std::strtod(num.c_str(), nullptr);
    if (!(v > 0.0) || !std::isfinite(v)) { err = "'" + text + "': the size must be greater than zero"; return false; }
    std::string unit = text.substr(i);
    for (char& c : unit) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    MemSpec r;
    r.given = true;
    r.value = v;
    if (unit == "%") {
        if (v > 100.0) { err = "'" + text + "': a percentage cannot be above 100"; return false; }
        r.percent = true;
    } else if (unit.empty() || unit == "g" || unit == "gb" || unit == "gib") {
        // GiB
    } else if (unit == "m" || unit == "mb" || unit == "mib") {
        r.value = v / 1024.0;
    } else {
        err = "'" + text + "': unknown unit '" + text.substr(i) + "' (use GB, GiB, MB, MiB or %)";
        return false;
    }
    out = r;
    return true;
}

uint64_t mem_spec_bytes(const MemSpec& spec, uint64_t total_bytes) {
    if (!spec.given) return 0;
    if (spec.percent) return static_cast<uint64_t>(static_cast<double>(total_bytes) * spec.value / 100.0);
    return gib_to_bytes(spec.value);
}

std::string format_mem(uint64_t bytes) {
    char b[96];
    std::snprintf(b, sizeof(b), "%.1f GB (%s MiB)", to_gib(bytes), with_commas(bytes / kMemMiB).c_str());
    return b;
}

std::string format_gb(uint64_t bytes) { return gb(to_gib(bytes)); }

uint64_t default_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes) {
    const double want = to_gib(total_bytes) * pol.ram_reserve_frac;
    return gib_to_bytes(std::min(pol.ram_reserve_max_gib, std::max(pol.ram_reserve_min_gib, want)));
}

uint64_t requested_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes) {
    return pol.ram_reserve.given ? mem_spec_bytes(pol.ram_reserve, total_bytes) : default_ram_reserve_bytes(pol, total_bytes);
}

uint64_t least_ram_reserve_bytes(const MemPolicy& pol, uint64_t total_bytes) {
    const uint64_t reserve = requested_ram_reserve_bytes(pol, total_bytes);
    return pol.ram_reserve.given ? reserve : std::min(reserve, gib_to_bytes(std::max(pol.ram_margin_floor_gib, to_gib(total_bytes) * pol.ram_margin_floor_frac)));
}

bool resolve_vram(const MemSpec& spec, const DeviceProbe& dev, const MemPolicy& pol, const VramMusts& musts, VramBudget& out,
                  std::string& err) {
    VramBudget r;
    r.max_possible = sub_floor0(dev.free, gib_to_bytes(pol.vram_hard_floor_gib));
    auto refuse = [&](const MustsResult& m, const std::string& reason) {
        if (!m.detail.empty()) console::detail("  [memory] at least %s of VRAM: %s\n", console::ours(format_mem(m.need_bytes)), console::ours(m.detail));
        err = "Not enough GPU memory to start: " + reason + "\nOptions: " +
              (r.max_possible + dev.held >= m.need_bytes ? "--vram " + most(r.max_possible + dev.held) + " | " : std::string()) + "close other GPU programs | a shorter --ctx-size | --kv int8 | a smaller level";
        return false;
    };
    if (r.max_possible == 0) {
        err = "Not enough GPU memory to start: only " + gb(to_gib(dev.free)) + " of " + gb(to_gib(dev.total)) + " are free, " + gb(pol.vram_hard_floor_gib) + " must stay free\nOptions: close other GPU programs";
        return false;
    }
    if (spec.given) {
        const uint64_t want = mem_spec_bytes(spec, dev.total);
        if (want > r.max_possible) {
            err = "--vram asks for " + gb(to_gib(want + dev.held)) + ", the card has " + gb(to_gib(dev.free + dev.held)) + " free of " + gb(to_gib(dev.total)) + "; at most " + gb(to_gib(r.max_possible + dev.held)) +
                  " can be used\nOptions: --vram " + most(r.max_possible + dev.held) + " | close other GPU programs";
            return false;
        }
        r.cap = want;
        r.explicit_cap = true;
        r.margin_gib = to_gib(sub_floor0(dev.free, want));
        const MustsResult m = musts(r.cap);
        if (m.short_bytes > 0) return refuse(m, "--vram allows " + gb(to_gib(m.need_bytes - m.short_bytes)) + ", needs at least " + gb(to_gib(m.need_bytes)));   // (need_bytes counts what the engine already holds, so does this)
        out = r;
        return true;
    }
    const uint64_t cap_default = std::min(sub_floor0(dev.free, gib_to_bytes(pol.vram_margin_gib)), r.max_possible);
    r.cap = cap_default;
    r.margin_gib = pol.vram_margin_gib;
    MustsResult m = musts(cap_default);
    if (m.short_bytes > 0) {
        const uint64_t cap_floor = std::min(sub_floor0(dev.free, gib_to_bytes(pol.vram_margin_floor_gib)), r.max_possible);
        MustsResult mf = cap_floor > cap_default ? musts(cap_floor) : m;
        if (cap_floor <= cap_default || mf.short_bytes > 0) {
            return refuse(mf, "needs at least " + gb(to_gib(mf.need_bytes)) + " of VRAM, the card has " + gb(to_gib(dev.free + dev.held)) + " free of " + gb(to_gib(dev.total)));
        }
        r.cap = smallest_passing_cap(cap_default, cap_floor, [&](uint64_t c) { return musts(c).short_bytes == 0; });
        r.margin_gib = to_gib(sub_floor0(dev.free, r.cap));
        r.margin_degraded = true;
    }
    out = r;
    return true;
}

bool resolve_ram(const MemSpec& spec, const HostProbe& host, const MemPolicy& pol, const RamMusts& musts, RamBudget& out,
                 std::string& err) {
    RamBudget r;
    const uint64_t avail = host_available(host);
    const uint64_t reserve = requested_ram_reserve_bytes(pol, host.total);
    r.reserve_bytes = reserve;
    r.reserve_explicit = pol.ram_reserve.given;
    // What must stay available at the very least: beside an explicit --ram the whole reserve.
    const uint64_t hard_floor = spec.given ? reserve : least_ram_reserve_bytes(pol, host.total);
    r.max_possible = sub_floor0(avail, hard_floor);
    auto pinned_of = [&](uint64_t cap) { return std::min(cap, host.pin_room); };
    auto refuse = [&](const MustsResult& m, const std::string& has) {
        console::detail("  [memory] about %s of RAM%s%s; %s can be locked\n", console::ours(format_mem(m.need_bytes)), m.detail.empty() ? "" : ": ", console::ours(m.detail),
                        console::ours(host.pin_room == UINT64_MAX ? std::string("all of it") : format_mem(host.pin_room)));
        err = "Not enough free RAM to start: needs about " + gb(to_gib(m.need_bytes)) + ", " + has + "\nOptions: " +
              (r.max_possible >= m.need_bytes ? "--ram " + most(r.max_possible) + " | " : std::string()) + "close other programs | a shorter --ctx-size | more VRAM for the model" +
              (pol.ram_reserve.given ? " | a smaller --ram-reserve" : "");
        return false;
    };
    if (r.max_possible == 0) {
        err = "Not enough free RAM to start: only " + gb(to_gib(avail)) + " of " + gb(to_gib(host.total)) + " are free, " + gb(to_gib(hard_floor)) + " must stay free\nOptions: close other programs";
        return false;
    }
    if (spec.given) {
        const uint64_t want = mem_spec_bytes(spec, host.total);
        if (want > r.max_possible) {
            err = "--ram asks for " + gb(to_gib(want)) + ", but only " + gb(to_gib(avail)) + " of " + gb(to_gib(host.total)) + " are free; at most " + gb(to_gib(r.max_possible)) +
                  " can be used\nOptions: --ram " + most(r.max_possible) + " | close other programs";
            return false;
        }
        r.cap = want;
        r.pinned_cap = pinned_of(want);
        r.explicit_cap = true;
        const MustsResult m = musts(r.cap, r.pinned_cap);
        if (m.short_bytes > 0) return refuse(m, "--ram allows " + gb(to_gib(r.cap)) + (r.pinned_cap < r.cap ? ", " + gb(to_gib(r.pinned_cap)) + " of it can be locked" : std::string()));
        out = r;
        return true;
    }
    const uint64_t cap_default = std::min(sub_floor0(avail, reserve), r.max_possible);
    r.cap = cap_default;
    r.pinned_cap = pinned_of(cap_default);
    r.margin_gib = to_gib(reserve);
    MustsResult m = musts(r.cap, r.pinned_cap);
    if (m.short_bytes > 0) {
        const uint64_t cap_floor = std::min(sub_floor0(avail, hard_floor), r.max_possible);
        MustsResult mf = cap_floor > cap_default ? musts(cap_floor, pinned_of(cap_floor)) : m;
        if (cap_floor <= cap_default || mf.short_bytes > 0) {
            const bool locked = host.pin_room < std::min(cap_floor, mf.need_bytes);        // the system lets a program lock less than there is
            return refuse(mf, locked && mf.need_bytes <= cap_floor ? "but only " + gb(to_gib(host.pin_room)) + " can be page-locked"
                                                                   : "but only " + gb(to_gib(avail)) + " of " + gb(to_gib(host.total)) + " are free" + (locked ? ", " + gb(to_gib(host.pin_room)) + " can be page-locked" : std::string()));
        }
        r.cap = smallest_passing_cap(cap_default, cap_floor, [&](uint64_t c) { return musts(c, pinned_of(c)).short_bytes == 0; });
        r.pinned_cap = pinned_of(r.cap);
        r.margin_gib = to_gib(sub_floor0(avail, r.cap));
        r.reserve_bytes = sub_floor0(avail, r.cap);   // the reserve in force is what the shrunk plan leaves
        r.margin_degraded = true;
    }
    out = r;
    return true;
}

std::string describe_vram(const VramBudget& b, const DeviceProbe& dev) {
    char buf[320];
    if (b.explicit_cap)
        std::snprintf(buf, sizeof(buf), "VRAM: card %s, free %s, cap %s (--vram)", format_mem(dev.total).c_str(), format_mem(dev.free).c_str(),
                      format_mem(b.cap).c_str());
    else
        std::snprintf(buf, sizeof(buf), "VRAM: card %s, free %s, cap %s = free - %.2f GB margin%s", format_mem(dev.total).c_str(),
                      format_mem(dev.free).c_str(), format_mem(b.cap).c_str(), b.margin_gib, b.margin_degraded ? " (margin reduced to fit)" : "");
    return buf;
}

std::string describe_ram(const RamBudget& b, const HostProbe& host) {
    char buf[560];
    const std::string pin = host.pin_room == UINT64_MAX ? std::string("unknown") : format_mem(host.pin_room);
    const double reserve_gib = to_gib(b.reserve_bytes);
    const double share = host.total ? 100.0 * static_cast<double>(b.reserve_bytes) / static_cast<double>(host.total) : 0.0;
    char how[160];   // how the reserve was chosen
    if (b.reserve_explicit) std::snprintf(how, sizeof(how), "--ram-reserve");
    else if (b.margin_degraded) std::snprintf(how, sizeof(how), "default 5%% of RAM reduced to fit, now %.1f%%", share);
    else std::snprintf(how, sizeof(how), "default: 5%% of RAM, at least 1.5 GB, at most 8 GB");
    if (b.explicit_cap)
        std::snprintf(buf, sizeof(buf), "RAM: total %s, available %s, cap %s (--ram), reserve %.2f GB (%s), page-lock room %s", format_mem(host.total).c_str(),
                      format_mem(host_available(host)).c_str(), format_mem(b.cap).c_str(), reserve_gib, how, pin.c_str());
    else
        std::snprintf(buf, sizeof(buf), "RAM: total %s, available %s, cap %s = available - %.2f GB reserve (%s), page-lock room %s",
                      format_mem(host.total).c_str(), format_mem(host_available(host)).c_str(), format_mem(b.cap).c_str(), reserve_gib, how, pin.c_str());
    return buf;
}

}  // namespace bfuzed
