#include "dense/place.hpp"

#include <algorithm>
#include <cstdio>

namespace bfuzed::dense {
namespace {
// The parts in `from` that leave their place when a share of `n` / kShares of their bytes does: the share is carried along the reading order and a part goes as soon as the
// carried bytes cover it, so what goes is spread evenly, and the first one comes late enough for its copy to be under way.
constexpr int kShares = 512;
void choose(const std::vector<Part>& parts, const std::vector<char>& from, int n, std::vector<char>& out) {
    uint64_t carry = 0;                                       // in units of 1 / kShares byte
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& p = parts[i];
        out[i] = 0;
        if (!from[i]) continue;
        carry += p.bytes * static_cast<uint64_t>(n);
        if (carry >= p.bytes * kShares) {
            carry -= p.bytes * kShares;
            out[i] = 1;
        }
    }
}

// A slot that has room for all that may have to leave the card later: the most that a step reads of parts with memory of their own.
uint64_t slot_for_own(const std::vector<Part>& parts) {
    uint64_t most = 0, sum = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        sum = (i && parts[i].step == parts[i - 1].step ? sum : 0) + (parts[i].own ? part_span(parts[i].bytes) : 0);
        most = std::max(most, sum);
    }
    return most;
}

uint64_t on_card(const Placement& p) { return p.card_bytes + p.own_bytes + p.slot_bytes * std::min<uint64_t>(kSlots, p.unit.size()); }

}  // namespace

// Units: a step's parts belong together, and steps that follow each other share a unit while it stays within a slot, which has to hold the largest step anyway.
Placement lay_out(const std::vector<Part>& parts, const std::vector<char>& ram, uint64_t slot_bytes) {
    Placement r;
    r.part.resize(parts.size());
    r.slot_bytes = slot_bytes;
    struct StepSum { int step; uint64_t bytes; };
    std::vector<StepSum> steps;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (!ram[i]) {
            if (parts[i].own) { r.own_bytes += own_span(parts[i].bytes); continue; }
            r.part[i].at = r.card_bytes;
            r.card_bytes += part_span(parts[i].bytes);
            continue;
        }
        if (steps.empty() || steps.back().step != parts[i].step) steps.push_back({parts[i].step, 0});
        r.part[i].at = steps.back().bytes;                    // inside its step until the steps have their places
        steps.back().bytes += part_span(parts[i].bytes);
        r.slot_bytes = std::max(r.slot_bytes, steps.back().bytes);
    }
    std::vector<std::pair<int, uint64_t>> where;              // of each step: its unit, its first byte there
    for (const StepSum& s : steps) {
        if (r.unit.empty() || s.step != r.unit.back().last + 1 || r.unit.back().bytes + s.bytes > r.slot_bytes) {
            r.unit.push_back({s.step, s.step, 0, r.ram_bytes});
        }
        Unit& u = r.unit.back();
        where.push_back({static_cast<int>(r.unit.size()) - 1, u.bytes});
        u.last = s.step;
        u.bytes += s.bytes;
        r.ram_bytes += s.bytes;
    }
    size_t k = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (!ram[i]) continue;
        while (steps[k].step != parts[i].step) ++k;
        r.part[i].unit = where[k].first;
        r.part[i].at += where[k].second;
    }
    return r;
}

std::vector<char> can_leave(const std::vector<Part>& parts, const std::vector<char>& ram, uint64_t slot_bytes) {
    std::vector<char> r(parts.size(), 0);
    for (size_t a = 0, b = 0; a < parts.size(); a = b) {      // the parts of a step
        uint64_t there = 0;
        for (b = a; b < parts.size() && parts[b].step == parts[a].step; ++b) there += ram[b] ? part_span(parts[b].bytes) : 0;
        for (size_t i = a; i < b; ++i) {
            const uint64_t span = part_span(parts[i].bytes);
            if (ram[i] || !parts[i].own || there + span > slot_bytes) continue;
            r[i] = 1;
            there += span;
        }
    }
    return r;
}

std::vector<char> spread(const std::vector<Part>& parts, const std::vector<char>& from, uint64_t bytes, bool at_least) {
    std::vector<char> r(parts.size(), 0);
    for (int k = 1; k <= kShares; ++k) {                      // shares from the smallest up, or from the largest down
        choose(parts, from, at_least ? k : kShares + 1 - k, r);
        uint64_t sum = 0;
        for (size_t i = 0; i < parts.size(); ++i) sum += r[i] ? own_span(parts[i].bytes) : 0;
        if (at_least ? sum >= bytes : sum <= bytes) break;
    }
    return r;
}

namespace {
struct StepBytes { int step; uint64_t bytes; };
// on_card(lay_out(parts, ram, slot)), counted without laying anything out: the search below asks some thousand times. `steps` is memory for it.
uint64_t count_on_card(const std::vector<Part>& parts, const std::vector<char>& ram, uint64_t slot, std::vector<StepBytes>& steps) {
    uint64_t card = 0;
    steps.clear();
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& p = parts[i];
        if (!ram[i]) { card += p.own ? own_span(p.bytes) : part_span(p.bytes); continue; }
        if (steps.empty() || steps.back().step != p.step) steps.push_back({p.step, 0});
        steps.back().bytes += part_span(p.bytes);
        slot = std::max(slot, steps.back().bytes);
    }
    uint64_t units = 0, filled = 0;
    int last = 0;
    for (const StepBytes& s : steps) {
        if (!units || s.step != last + 1 || filled + s.bytes > slot) ++units, filled = 0;
        if (units >= kSlots) break;
        last = s.step, filled += s.bytes;
    }
    return card + slot * std::min<uint64_t>(kSlots, units);
}

}  // namespace

Placement place(const std::vector<Part>& parts, uint64_t room) {
    std::vector<char> ram(parts.size(), 0), small(parts.size(), 0);
    Placement best = lay_out(parts, ram, 0);
    if (on_card(best) <= room) return best;
    const uint64_t whole = on_card(best), slot = slot_for_own(parts);
    std::vector<uint64_t> caps;                               // sizes a slot may have: a very large part in RAM (the head's) makes the slots cost more than it frees
    for (const Part& p : parts)
        if (p.movable) caps.push_back(p.bytes);
    std::sort(caps.begin(), caps.end());
    caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
    if (caps.size() > 64) {                                   // sizes that differ by a little (compressed matrices) are one class
        std::vector<uint64_t> few;
        for (uint64_t c : caps)
            if (few.empty() || c > few.back() + few.back() / 16) few.push_back(c);
            else few.back() = c;
        caps.swap(few);
    }
    bool found = false;
    uint64_t least = whole;
    std::vector<StepBytes> steps;
    for (uint64_t cap : caps) {
        uint64_t movable = 0, rounded = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            small[i] = parts[i].movable && parts[i].bytes <= cap;
            if (small[i]) movable += parts[i].bytes, rounded += (parts[i].own ? own_span(parts[i].bytes) : part_span(parts[i].bytes)) - parts[i].bytes;
        }
        // A share of n frees n / kShares of the bytes at the most, and what their places were rounded up by: smaller shares than this cannot be enough.
        const double wanted = static_cast<double>(whole - room) - static_cast<double>(rounded);
        const int from = std::clamp(static_cast<int>(wanted / static_cast<double>(movable) * kShares), 1, kShares);
        for (int n = from; n <= kShares; ++n) {
            choose(parts, small, n, ram);
            const uint64_t size = count_on_card(parts, ram, slot, steps);
            least = std::min(least, size);
            if (size > room) continue;
            Placement p = lay_out(parts, ram, slot);
            if (!found || p.ram_bytes < best.ram_bytes) best = std::move(p);
            found = true;
            break;                                            // a larger share only moves more
        }
    }
    if (!found) {
        char line[200];
        std::snprintf(line, sizeof line, "the model needs %.2f GB of VRAM with everything that can lie in RAM there, and %.2f GB are free for it", static_cast<double>(least) / 1e9,
                      static_cast<double>(room) / 1e9);
        best.error = line;
    }
    return best;
}

}  // namespace bfuzed::dense
