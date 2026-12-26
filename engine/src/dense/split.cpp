#include "dense/split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace bfuzed::dense {
namespace {
// Time in units of 1e-15 s, whole numbers: sums of equal cards then come out equal whatever the cut, and the second rule decides.
struct Cost {
    uint64_t sum = std::numeric_limits<uint64_t>::max(), longest = 0;
    bool operator<(const Cost& o) const { return sum != o.sum ? sum < o.sum : longest < o.longest; }
    bool possible() const { return sum != std::numeric_limits<uint64_t>::max(); }
};
uint64_t per_byte(double gbps) { return static_cast<uint64_t>(std::llround(1e6 / gbps)); }
constexpr uint64_t kGiven = 33;                               // the 33rd part of a window's time is given for a more even cut

}  // namespace

double window_speed(double memory_gbps, double sm_ghz, int major, double bytes) {
    const double weights = major >= 12 ? 8.5 : 6;             // of a cycle in an SM
    return memory_gbps > 0 && sm_ghz > 0 && bytes > 0 ? 1 / std::hypot(1 / memory_gbps, 1 / (weights * sm_ghz * bytes)) : memory_gbps;
}

Split split_layers(const std::vector<SplitLayer>& layers, const std::vector<SplitCard>& cards) {
    Split out;
    const size_t n = layers.size(), m = cards.size();
    if (!n || !m || m > kMaxCards) { out.error = std::to_string(n) + " layers for " + std::to_string(m) + " cards"; return out; }
    std::vector<uint64_t> w(n + 1, 0), move(n + 1, 0), cache(n + 1, 0);                                              // summed below each layer
    for (size_t l = 0; l < n; ++l) w[l + 1] = w[l] + layers[l].weights, move[l + 1] = move[l] + layers[l].movable, cache[l + 1] = cache[l] + layers[l].cache;
    double top = 1;
    for (const SplitCard& c : cards) top = std::max(top, c.speed);
    const auto stage_of = [&](size_t c, size_t a, size_t b, Stage& s) {                                              // layers [a, b) on card c; false when they do not fit
        s.device = cards[c].device;
        s.first = static_cast<int>(a), s.last = static_cast<int>(b);
        s.weights = w[b] - w[a], s.cache = cache[b] - cache[a];
        const uint64_t need = s.weights + s.cache;
        s.in_ram = need > cards[c].room ? need - cards[c].room : 0;
        s.spare = s.in_ram ? 0 : cards[c].room - need;
        return s.in_ram == 0 || (cards[c].bus > 0 && s.in_ram <= move[b] - move[a]);
    };
    const auto time_of = [&](size_t c, const Stage& s) {
        return (s.weights - s.in_ram + cards[c].beside) * per_byte(cards[c].speed > 0 ? cards[c].speed : top) + (s.in_ram ? s.in_ram * per_byte(cards[c].bus) : 0);
    };
    // The best cut without a stage longer than `limit`. best[c][l]: the first c cards hold the first l layers; from[c][l]: where card c - 1 starts; `times`: gets every stage there could be
    std::vector<std::vector<Cost>> best;
    std::vector<std::vector<size_t>> from(m + 1, std::vector<size_t>(n + 1, 0));
    const auto solve = [&](uint64_t limit, std::vector<uint64_t>* times = nullptr) {
        best.assign(m + 1, std::vector<Cost>(n + 1));
        best[0][0] = {0, 0};
        for (size_t c = 0; c < m; ++c)
            for (size_t l = c == 0 ? 1 : 0; l <= n; ++l)      // the main card runs a layer at least
                for (size_t a = 0; a <= l; ++a) {
                    const Cost& before = best[c][a];
                    if (!before.possible()) continue;
                    Cost x = before;
                    Stage s;
                    if (l > a || c == 0) {
                        if (!stage_of(c, a, l, s)) continue;
                        const uint64_t t = time_of(c, s);
                        if (times) times->push_back(t);
                        if (t > limit) continue;
                        x = {before.sum + t, std::max(before.longest, t)};
                    }
                    if (x < best[c + 1][l]) best[c + 1][l] = x, from[c + 1][l] = a;
                }
        return best[m][n];
    };
    std::vector<uint64_t> times;
    const Cost least = solve(std::numeric_limits<uint64_t>::max(), &times);
    if (least.possible()) {                                   // the shortest limit under which a window takes no more than what is given
        std::sort(times.begin(), times.end());
        const auto enough = [&](uint64_t limit) { const Cost x = solve(limit); return x.possible() && x.sum <= least.sum + least.sum / kGiven; };
        solve(*std::partition_point(times.begin(), times.end(), [&](uint64_t limit) { return !enough(limit); }));
    }
    if (!best[m][n].possible()) {
        uint64_t room = 0, need = w[n] + cache[n];
        bool streams = false;
        for (const SplitCard& c : cards) room += c.room, streams |= c.bus > 0;
        char line[240];
        std::snprintf(line, sizeof line, "the layers and their caches take %.2f GB%s, and the %zu card%s together %.2f GB of room for them; no cut fits", static_cast<double>(need) / 1e9,
                      streams && move[n] ? " (even with all that can stream in RAM too much)" : "", m, m > 1 ? "s have" : " has", static_cast<double>(room) / 1e9);
        out.error = line;
        return out;
    }
    for (size_t c = m, l = n; c > 0; --c) {
        const size_t a = from[c][l];
        Stage s;
        if (l > a) stage_of(c - 1, a, l, s), out.stage.push_back(s);
        l = a;
    }
    std::reverse(out.stage.begin(), out.stage.end());
    out.ms = static_cast<double>(best[m][n].sum) * 1e-12;
    return out;
}

Split split_layers(const std::vector<SplitLayer>& least, const std::vector<SplitLayer>& wished, const std::vector<SplitCard>& cards, bool alone) {
    const auto divide = [&](const std::vector<SplitLayer>& layers) {
        Split s;
        if (alone && !cards.empty()) {
            SplitCard main = cards[0];
            main.bus = 0;                                     // nothing streams
            s = split_layers(layers, {main});
        }
        return s.stage.empty() ? split_layers(layers, cards) : s;
    };
    const Split s = divide(least);
    if (!s.error.empty() || wished.empty() || (alone && s.stage.size() == 1)) return s;
    const Split roomy = divide(wished);
    const bool streams = std::any_of(roomy.stage.begin(), roomy.stage.end(), [](const Stage& x) { return x.in_ram > 0; });
    return roomy.error.empty() && !streams && roomy.ms <= 1.1 * s.ms ? roomy : s;
}

}  // namespace bfuzed::dense
