#pragma once
// How the second card's experts take part in a prompt's chunk. Read: the main card reads them as it reads every expert it does not hold, ahead of the
// layer that needs them, and multiplies all rows itself. Rows: the second card multiplies the chunk's rows of some of them and sends the results; every
// layer then waits for the way there and back, but fewer bytes cross the main card's link. Which is faster depends on the cards, the link, the size of an
// expert and of the chunk, so both ways are measured, for each size of chunk, and the faster one runs. Pure host code.
#include <algorithm>
#include <cstdint>

namespace bfuzed::peer {
enum class PromptWay { Read = 0, Rows = 1 };

// The way to begin with: rows only when what the main card would have to read for a layer takes its link longer than the layer's own work.
// `compute_tps`: the main card's prompt speed with nothing to read, tokens a second over all layers.
inline PromptWay first_prompt_way(double tokens, double read_bytes_per_layer, double link_gbps, double compute_tps, int layers) {
    if (link_gbps <= 0 || compute_tps <= 0) return PromptWay::Read;
    return read_bytes_per_layer / (link_gbps * 1e9) > tokens / compute_tps / layers ? PromptWay::Rows : PromptWay::Read;
}

class PromptWays {
public:
    static constexpr int kAgain = 32;   // chunks of a size between two trials of the slower way: what lies on which card changes with the conversation

    PromptWay next(int tokens, PromptWay first) {
        Size& s = of(tokens);
        ++s.chunks;
        const int f = static_cast<int>(first);
        if (!s.n[f]) return first;
        if (!s.n[1 - f]) return static_cast<PromptWay>(1 - f);
        const int best = s.time[1] < s.time[0] ? 1 : 0;
        if (s.chunks < s.trial) return static_cast<PromptWay>(best);
        s.trial = s.chunks + kAgain;
        return static_cast<PromptWay>(1 - best);
    }

    // A chunk of `tokens` took `time` (any unit) a token and layer.
    void measured(int tokens, PromptWay way, double time) {
        if (!(time > 0)) return;
        Size& s = of(tokens);
        const int w = static_cast<int>(way);
        s.time[w] = s.n[w] ? 0.5 * (s.time[w] + time) : time;
        if (!s.n[w]++ && s.n[1 - w]) s.trial = s.chunks + kAgain;
    }

    double time(int tokens, PromptWay way) const { return size_[index(tokens)].time[static_cast<int>(way)]; }   // 0: not measured

private:
    struct Size {
        double time[2] = {};
        int64_t n[2] = {}, chunks = 0, trial = kAgain;
    };
    static int index(int tokens) {   // 1,025 to 2,048 tokens are one size, 2,049 to 4,096 the next
        int i = 0;
        while (i < 19 && (1 << i) < tokens) ++i;
        return i;
    }
    Size& of(int tokens) { return size_[index(tokens)]; }
    Size size_[20];
};

}  // namespace bfuzed::peer
