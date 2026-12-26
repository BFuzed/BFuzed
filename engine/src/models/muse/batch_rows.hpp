#pragma once
// Who gets how many rows of the next window. Pure host code, a function of numbers. Every conversation has its anchor's row, every further row goes to the draft that is most likely kept.
//
// A window reads every weight once, however many rows it has: up to about 32 rows the card's memory sets its time and rows are nearly free, above them every eight rows cost the
// same again. So the number of rows is the one that gives the most tokens a millisecond by the measured times below; that also says when drafts stop to pay, which is when the
// conversations alone fill the free rows and the drafter's own passes cost more than their drafts bring. The drafter's blocks are as long as the drafts are worth their share of its
// passes: four conversations with whole blocks fill one, sixteen with blocks of four rows.
#include "dense/product.hpp"
#include "models/muse/drafter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <vector>

namespace bfuzed::muse {
inline constexpr int kRowStep = 8;                            // the Tensor Cores compute rows by eights: a window has a multiple of it
inline constexpr int kLeastRows = 2;                          // of a conversation in a window with drafts

struct WindowCosts {                                          // milliseconds
    std::array<double, dense::kMaxRows / kRowStep + 1> window{};   // [rows / 8]
    std::array<double, kPassRows / kRowStep + 1> draft{};          // of the drafter's pass with so many rows, [rows / 8]
    double context = 0;                                            // of taking a window's rows into the drafters' contexts
    // Over several cards, of `window`: what the main card has to do, its layers and the head, and the longest part of a later one. Zeros: there is one card
    std::array<double, dense::kMaxRows / kRowStep + 1> main{}, later{};

    double drafts(int n, int block) const {                   // of the drafts of n conversations in blocks of so many rows
        double t = 0;
        for (int rows = n * block; rows > 0; rows -= kPassRows) t += draft[static_cast<size_t>((std::min(rows, kPassRows) + kRowStep - 1) / kRowStep)];
        return t;
    }
    // Of windows that overlap, each with the drafts of n conversations behind it: one follows the other as soon as the busiest card is free.
    WindowCosts overlapping(int n, int block) const {
        WindowCosts t = *this;
        for (size_t i = 0; i < window.size(); ++i) t.window[i] = std::max(main[i], later[i] - context - drafts(n, block));
        return t;
    }
};

struct Chances {                                              // of a conversation's drafts
    int most = dense::kRows;                                  // rows it can use: its budget, the end of its context, a grammar; at most kBlock of a path, kTreeRows of a tree
    std::array<float, kTreeRows - 1> kept{};                  // of a path: that drafts 0 .. j are all kept; of a tree: that its row j + 1 is; falling. Before the first drafts: ordinary text's
    int block = kBlock;                                       // rows of the block the drafts are of: `kept` knows no more of them. Then
    std::array<float, kDrafts> path{};                        // that drafts 0 .. j of the likeliest path are all kept, behind the block's end as if it went on like that
    Chances() {
        float all = 1;
        for (float& k : kept) k = all *= 0.7f;
        std::copy_n(kept.begin(), path.size(), path.begin());
    }
    void lean(const Chances& to, float share) {               // a running mean
        for (size_t j = 0; j < kept.size(); ++j) kept[j] += share * (to.kept[j] - kept[j]);
        for (size_t j = 0; j < path.size(); ++j) path[j] += share * (to.path[j] - path[j]);
        block = to.block;
    }
    // What drafts of blocks of `other` rows would bring more, or less, than these when the conversation has `rows` rows, on the average of several windows: about what the path does.
    double instead(int other, double rows) const {
        const auto sum = [&](int upto) {
            double all = 0;
            for (int j = 0; j < kDrafts; ++j) all += path[static_cast<size_t>(j)] * std::clamp(std::min<double>(rows, upto) - (j + 1), 0.0, 1.0);
            return all;
        };
        return sum(other) - sum(block);
    }
};

struct RowPlan {
    int rows = 0;                                             // of the window
    bool drafts = false;                                      // false: one row each, nobody drafts
    double rate = 0;                                          // expected tokens a millisecond
    int block = kBlock;                                       // rows of the drafter's blocks
};

inline int round_rows(int n) { return (n + kRowStep - 1) / kRowStep * kRowStep; }

// The chances of all drafts that could have a row, best first. Every conversation's first draft has one anyway.
inline std::vector<float> open_drafts(const std::vector<Chances>& c) {
    std::vector<float> open;
    for (const Chances& x : c)
        for (int j = kLeastRows - 1; j + 1 < x.most; ++j) open.push_back(x.kept[static_cast<size_t>(j)]);
    std::sort(open.begin(), open.end(), std::greater<float>());
    return open;
}

// The size of the next window for these conversations. `last`: what the one before was; a change between drafts and none has to be worth 5 %, because the drafters' contexts start anew after
// it, one of the blocks 2 %. `block`: the drafts at hand are of such blocks, and so will the next ones be; 0: the best length is part of the answer.
inline RowPlan plan_rows(const std::vector<Chances>& c, const WindowCosts& t, const RowPlan& last, int most = dense::kMaxRows, int block = 0) {
    const int n = static_cast<int>(c.size());
    RowPlan best;
    if (!n) return best;
    best.rows = std::min(round_rows(n), most);
    best.rate = std::min(n, best.rows) / t.window[static_cast<size_t>(best.rows / kRowStep)] * (last.drafts ? 1.0 : 1.05);
    best.block = last.block;
    if (n * kLeastRows > most) return best;
    const std::vector<float> open = open_drafts(c);
    double tokens = n;
    for (const Chances& x : c) tokens += x.most > 1 ? x.kept[0] : 0.f;
    size_t taken = 0;
    for (int rows = round_rows(n * kLeastRows); rows <= most; rows += kRowStep) {
        for (; taken < open.size() && static_cast<int>(taken) < rows - n * kLeastRows; ++taken) tokens += open[taken];
        for (int b = block ? block : kBlock; b >= (block ? block : kLeastRows); b /= 2) {
            double all = tokens;
            for (const Chances& x : c) all += block ? 0 : x.instead(b, std::min<double>(x.most, static_cast<double>(rows) / n));
            const double rate = all / (t.window[static_cast<size_t>(rows / kRowStep)] + t.context + t.drafts(n, b)) * (last.drafts ? 1.05 : 1.0) * (last.drafts && b == last.block ? 1.02 : 1.0);
            if (rate > best.rate) best = {rows, true, rate, b};
        }
    }
    return best;
}

// The rows of the next window of a conversation that has it alone and drafts in whole blocks, at most `most`: a path's 16 or as much more of a tree as is worth its time. Only 8 where the card's
// cores set the pace and not its memory, so that rows 9 to 16 cost more time than their drafts are worth (82 SMs: 57 ms against 34): it has to bring a tenth more tokens, and half of that to stay
// so. `last`: the rows of the window before.
inline int rows_alone(const Chances& c, const WindowCosts& t, int last, int most) {
    double tokens = 1, few = 0, best = 0;
    int rows = dense::kRows, at = 0;
    for (int n = kRowStep; n <= most; n += kRowStep) {
        for (; at + 1 < std::min(n, c.most); ++at) tokens += c.kept[static_cast<size_t>(at)];
        const double rate = tokens / (t.window[static_cast<size_t>(n / kRowStep)] + t.context + t.drafts(1, kBlock));
        if (n < dense::kRows) few = rate;
        else if (rate > best) best = rate, rows = n;
    }
    return few > best * (last == kRowStep ? 1.05 : 1.1) ? kRowStep : rows;
}

// Over several cards: into how many windows the conversations are divided, `most` that overlap or one for all of them. Windows that overlap come at the pace of the busiest card, but each reads all
// weights for its few rows, where one window for all reads them once. Cards with equal parts of the layers have as much to do and overlap well; beside one that has most of them they do not.
// `last` as above; `now`: the answer before, a change has to be worth 3 %.
inline int windows_for(const std::vector<Chances>& c, const WindowCosts& t, const RowPlan& last, int most, int rows, int now) {
    if (most < 2 || c.size() < 2 || t.main[1] <= 0) return most;
    const size_t each = (c.size() + static_cast<size_t>(most) - 1) / static_cast<size_t>(most);
    const std::vector<Chances> part(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(each));
    const double one = plan_rows(c, t, last, rows).rate;
    const double many = plan_rows(part, t.overlapping(static_cast<int>(each), last.block), last, rows).rate * static_cast<double>(c.size()) / static_cast<double>(each * static_cast<size_t>(most));
    return many > one * (now > 1 ? 0.97 : 1.03) ? most : 1;
}

// The rows of every conversation in a window of `rows` rows with drafts: kLeastRows each, the others in the order of the chances.
inline std::vector<int> share_rows(const std::vector<Chances>& c, int rows) {
    std::vector<int> r(c.size(), kLeastRows);
    for (int left = rows - static_cast<int>(c.size()) * kLeastRows; left > 0; --left) {
        size_t best = c.size();
        for (size_t i = 0; i < c.size(); ++i)
            if (r[i] < c[i].most && (best == c.size() || c[i].kept[static_cast<size_t>(r[i]) - 1] > c[best].kept[static_cast<size_t>(r[best]) - 1])) best = i;
        if (best == c.size()) break;
        ++r[best];
    }
    return r;
}

}  // namespace bfuzed::muse
