#pragma once
// Slot size classes of the expert pool (host only).
//
// Experts of a quantised level differ in size (1.3 .. 4.5 MB in one file). One slot size = the largest expert wastes up to 60 % of the
// memory. choose_size_classes picks the K slot sizes that waste the fewest bytes (dynamic programming over the sorted distinct sizes);
// an expert lives in a slot of its own class or of a larger one.
//
// The partition: at most `max_classes` slot sizes, or more
// (up to `hard_cap`) while some unit would waste more than `max_slack` of its own size.
// On top of it: when ONE class (all slots as large as the largest expert) already wastes at most `single_class_slack` of the experts'
// bytes, the file gets one class (the lossless level: all experts within 1 %) and the pool is the plain equal-slot pool.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace bfuzed {
inline constexpr int kMaxSlotClasses = 8;

struct SizeClasses {
    std::vector<uint64_t> bytes;   // [class] slot bytes, descending (index 0 = largest, count()-1 = smallest)
    std::vector<int> of;           // [unit] its class (largest index whose bytes >= unit), -1 for a unit of size 0
    double worst_slack = 0.0;      // the largest (slot - unit) / unit
    double total_slack = 0.0;      // (slot bytes of all units - their bytes) / their bytes
    int count() const { return static_cast<int>(bytes.size()); }
};

struct SizeClassOptions {
    int max_classes = 4;
    int class_cap = kMaxSlotClasses;
    double max_slack = 0.10;
    double single_class_slack = 0.02;
};

inline SizeClasses choose_size_classes(const std::vector<uint64_t>& unit_bytes, int max_classes, double max_slack, int hard_cap) {
    SizeClasses out;
    out.of.assign(unit_bytes.size(), -1);
    std::map<uint64_t, uint64_t> count;
    for (uint64_t b : unit_bytes)
        if (b) ++count[b];
    if (count.empty()) return out;
    std::vector<uint64_t> s, c;
    for (const auto& kv : count) {
        s.push_back(kv.first);
        c.push_back(kv.second);
    }
    const int n = static_cast<int>(s.size());
    // cost(i, j): the bytes wasted when the sizes i..j share the slot size s[j]
    std::vector<double> pre_n(static_cast<size_t>(n) + 1, 0), pre_b(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < n; ++i) {
        pre_n[static_cast<size_t>(i) + 1] = pre_n[static_cast<size_t>(i)] + static_cast<double>(c[static_cast<size_t>(i)]);
        pre_b[static_cast<size_t>(i) + 1] = pre_b[static_cast<size_t>(i)] + static_cast<double>(c[static_cast<size_t>(i)]) * static_cast<double>(s[static_cast<size_t>(i)]);
    }
    const auto cost = [&](int i, int j) {
        return static_cast<double>(s[static_cast<size_t>(j)]) * (pre_n[static_cast<size_t>(j) + 1] - pre_n[static_cast<size_t>(i)]) -
               (pre_b[static_cast<size_t>(j) + 1] - pre_b[static_cast<size_t>(i)]);
    };
    const int cap = std::min(std::max(hard_cap, 1), n);
    std::vector<std::vector<double>> best(static_cast<size_t>(cap) + 1, std::vector<double>(static_cast<size_t>(n), std::numeric_limits<double>::max()));
    std::vector<std::vector<int>> from(static_cast<size_t>(cap) + 1, std::vector<int>(static_cast<size_t>(n), 0));
    for (int j = 0; j < n; ++j) best[1][static_cast<size_t>(j)] = cost(0, j);
    for (int k = 2; k <= cap; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 1; i <= j; ++i) {
                const double v = best[static_cast<size_t>(k) - 1][static_cast<size_t>(i) - 1] + cost(i, j);
                if (v < best[static_cast<size_t>(k)][static_cast<size_t>(j)]) {
                    best[static_cast<size_t>(k)][static_cast<size_t>(j)] = v;
                    from[static_cast<size_t>(k)][static_cast<size_t>(j)] = i;
                }
            }
    // the class tops of the k-class solution, and the worst slack of it
    const auto tops_of = [&](int k) {
        std::vector<int> tops;
        for (int j = n - 1, left = k; j >= 0 && left > 0; --left) {
            tops.push_back(j);
            j = left > 1 ? from[static_cast<size_t>(left)][static_cast<size_t>(j)] - 1 : -1;
        }
        std::reverse(tops.begin(), tops.end());
        return tops;
    };
    const auto worst_of = [&](const std::vector<int>& tops) {
        double w = 0;
        int lo = 0;
        for (int t : tops) {
            w = std::max(w, static_cast<double>(s[static_cast<size_t>(t)] - s[static_cast<size_t>(lo)]) / static_cast<double>(s[static_cast<size_t>(lo)]));
            lo = t + 1;
        }
        return w;
    };
    int k = std::min(std::max(max_classes, 1), cap);
    while (k < cap && worst_of(tops_of(k)) > max_slack) ++k;
    const std::vector<int> tops = tops_of(k);
    out.worst_slack = worst_of(tops);
    out.total_slack = best[static_cast<size_t>(k)][static_cast<size_t>(n) - 1] / pre_b[static_cast<size_t>(n)];
    std::vector<uint64_t> asc;
    asc.reserve(tops.size());
    for (int t : tops) asc.push_back(s[static_cast<size_t>(t)]);
    const int ncls = static_cast<int>(asc.size());
    out.bytes.resize(static_cast<size_t>(ncls));
    for (int c = 0; c < ncls; ++c) out.bytes[static_cast<size_t>(c)] = asc[static_cast<size_t>(ncls - 1 - c)];
    for (size_t u = 0; u < unit_bytes.size(); ++u) {
        if (unit_bytes[u]) {
            const int ca = static_cast<int>(std::lower_bound(asc.begin(), asc.end(), unit_bytes[u]) - asc.begin());
            out.of[u] = ncls - 1 - ca;
        }
    }
    return out;
}

// The classes of an expert table: `unit_bytes[gid]` = the 4 KiB-aligned size of the expert (0 = not loaded). One class when that alone
// wastes at most `single_class_slack`.
inline SizeClasses choose_expert_classes(const std::vector<uint64_t>& unit_bytes, const SizeClassOptions& o = SizeClassOptions{}) {
    const SizeClasses one = choose_size_classes(unit_bytes, 1, 1e30, 1);
    if (one.bytes.empty() || one.total_slack <= o.single_class_slack) return one;
    return choose_size_classes(unit_bytes, o.max_classes, o.max_slack, std::min(o.class_cap, kMaxSlotClasses));
}

}  // namespace bfuzed
