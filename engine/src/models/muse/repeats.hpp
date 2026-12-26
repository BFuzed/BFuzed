#pragma once
// Drafts from the conversation itself (--suffix-draft): where its last tokens stood before, what followed them may well follow again: a file that is written once more with a change in
// it, a quote, a list. The index is the one of both models, runtime/suffix_drafter.hpp. What a proposal is worth is said here in tokens and set against the drafter's by the measured times of windows. Pure host code.
//
//   * A window of 64 rows takes less than half as long again as one of 24: once a copy goes well, 63 tokens of it are checked at a time.
//   * Only which rows a window checks depends on it. Every token is the model's own choice, so a reply is the same with these drafts, with the drafter's and with none.
#include "models/muse/batch_rows.hpp"
#include "runtime/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace bfuzed::muse {
class Repeats {
public:
    static constexpr int kMost = dense::kMaxRows - 1;         // drafts of a window
    static constexpr int kLong = SuffixDrafter::LONG_ORDER;   // a match that may speak against an unsure drafter

    // `least`: tokens of a repeat that counts
    explicit Repeats(int least) : index_(least, 64, size_t{1} << 20) {}

    // The conversation, its last chosen token included, `most` tokens further into the index. True: all of it is there.
    bool read(const std::vector<int32_t>& text, size_t most) {
        const size_t n = std::min(most, text.size() - std::min(text.size(), index_.size()));
        if (n) index_.append(text.data() + index_.size(), n), offered_ = -1;
        return caught_up_ = index_.size() == text.size();
    }
    // The tokens that followed the longest earlier repeat of the conversation's end: how many, 0 while the index is behind.
    int offer() {
        if (offered_ >= 0) return offered_;
        int n = caught_up_ ? index_.propose(kMost, token_.data()) : 0;
        for (const int round = n; n && n < kMost; ++n) token_[static_cast<size_t>(n)] = token_[static_cast<size_t>(n - round)];                                              // the source has run into the end: it goes round
        return offered_ = static_cast<int>(std::find_if(token_.begin(), token_.begin() + n, [](int32_t t) { return t < 0 || t >= kVocab; }) - token_.begin());               // a picture's cells are no tokens
    }
    const int32_t* token() const { return token_.data(); }
    int match() const { return index_.last_match(); }         // tokens of the repeat behind the offer

    // The tokens a window brings on the average that checks the first `n` of them.
    double expect(int n) const {
        const double q = rate();
        double all = 1, chance = 1;
        for (int i = 0; i < n; ++i) all += chance *= q;
        return all;
    }
    // The same as the drafter says it of its drafts, for a window that has rows of several replies.
    Chances chances(int most) const {
        Chances c;
        const double q = rate();
        double all = 1;
        for (size_t j = 0; j < c.kept.size(); ++j) c.kept[j] = static_cast<int>(j) < offered_ ? static_cast<float>(all *= q) : 0.f;
        std::copy_n(c.kept.begin(), c.path.size(), c.path.begin());
        c.most = most;
        return c;
    }
    // How many of them a window of its own should check, at most `most`: the most tokens a millisecond, `rate` of them.
    int best(const WindowCosts& t, int most, double& rate) const {
        int best = 0;
        rate = 0;
        for (int rows = kRowStep; rows - kRowStep < most + 1; rows += kRowStep) {
            const int n = std::min(rows - 1, most);
            if (const double r = expect(n) / (t.window[static_cast<size_t>(rows / kRowStep)] + t.context); n > 0 && r > rate) best = n, rate = r;
        }
        return best;
    }
    // A window has checked some: `kept` of them were right, and behind them came a wrong one or not.
    void learn(int match, int kept, bool wrong) {
        Count& c = count_[bucket(match)];
        c.right = kFade * c.right + kept, c.wrong = kFade * c.wrong + wrong;
    }

private:
    struct Count { double right = 0, wrong = 0; };
    static constexpr double kFade = 0.97, kPriorWeight = 4;   // before a conversation has shown how its copies go: the longer the repeat, the likelier its continuation
    static constexpr std::array<double, 4> kPrior = {0.75, 0.88, 0.93, 0.96};
    static size_t bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }
    double rate() const {
        const size_t b = bucket(match());
        return (count_[b].right + kPriorWeight * kPrior[b]) / (count_[b].right + count_[b].wrong + kPriorWeight);
    }

    SuffixDrafter index_;
    std::array<int32_t, kMost> token_{};
    int offered_ = -1;                                        // < 0: not asked for since the conversation has grown
    bool caught_up_ = false;
    std::array<Count, 4> count_{};
};

}  // namespace bfuzed::muse
