#include "serve/budget_guard.hpp"

#include <cstring>

namespace bfuzed {
BudgetGuard::BudgetGuard(std::unique_ptr<TokenGuard> inner, BudgetConfig cfg, ThinkControl* control)
    : inner_(std::move(inner)), cfg_(std::move(cfg)), ctl_(control), armed_(cfg_.budget > 0) {
    if (ctl_ && ctl_->get() == ThinkPhase::Off) ctl_->set(ThinkPhase::Queued);
    if (cfg_.dialect) now_.phase = cfg_.dialect->phase();
    if (cfg_.close.empty()) cfg_.close.assign(1, cfg_.think_close);
}

void BudgetGuard::latch_ask() {
    if (ctl_ && ctl_->answer_now.load(std::memory_order_relaxed)) asked_ = true;
}

void BudgetGuard::publish() const {
    if (ctl_) ctl_->set(now_.phase.thinking || now_.phase.header ? ThinkPhase::Thinking : ThinkPhase::Answering);
}

// One committed token. The closing token ends the thinking; every other token while it is open is a thinking token whose bytes are followed so that
// the closing can wait for the end of a multi-byte character.
void BudgetGuard::step(Count& c, int32_t token) const {
    ++c.total;
    const bool open = c.phase.thinking;
    if (cfg_.dialect) cfg_.dialect->follow(c.phase, *cfg_.tok, token);
    else if (token == cfg_.think_close) c.phase.thinking = false;
    if (!open) return;
    if (!c.phase.thinking) {
        c.need = 0;
        return;
    }
    ++c.thought;
    if (!cfg_.piece) return;
    for (const char ch : cfg_.piece(token)) {
        const unsigned char b = static_cast<unsigned char>(ch);
        if ((b & 0xC0) == 0x80 && c.need > 0) --c.need;
        else if (b >= 0xF0 && b <= 0xF7) c.need = 3;
        else if (b >= 0xE0 && b <= 0xEF) c.need = 2;
        else if (b >= 0xC0 && b <= 0xDF) c.need = 1;
        else c.need = 0;
    }
}

bool BudgetGuard::due(const Count& c) const {
    if (no_room_ || !c.phase.thinking || c.need != 0) return false;
    return (armed_ && c.thought >= cfg_.budget) || asked_ || closed_;
}

// The closing is due: choose what to force. The wrap-up sentence only for a budget that ran out (never for answer-now) and only when it fits;
// otherwise the bare closing token, and when even that leaves no token for the answer, nothing at all.
void BudgetGuard::begin_closing() {
    const long long left = static_cast<long long>(cfg_.max_new) - now_.total;
    armed_ = false;
    const std::vector<int32_t>& close = closed_ && !cfg_.close_again.empty() ? cfg_.close_again : cfg_.close;
    if (!asked_ && !closed_ && cfg_.wrap_up_fits && !cfg_.wrap_up.empty() && left - static_cast<long long>(cfg_.wrap_up.size()) >= 1) {
        forced_ = cfg_.wrap_up;
    } else if (left - static_cast<long long>(close.size()) >= 1) {
        forced_ = close;
    } else {
        no_room_ = true;
        return;
    }
    closed_ = reopens();
    forcing_ = true;
    pos_ = 0;
}

int BudgetGuard::scan(const int32_t* rows, int n) {
    latch_ask();
    publish();
    int i = 0;
    while (i < n) {
        if (forcing_) {
            if (rows[i] != forced_[pos_]) return i;
            if (inner_ && inner_->scan(rows + i, 1) >= 0) return i;
            step(now_, rows[i]);
            ++i;
            if (++pos_ == forced_.size()) forcing_ = false;
            continue;
        }
        if (now_.phase.thinking || reopens()) {
            if (due(now_)) {
                begin_closing();
                continue;
            }
            // the rows up to and including the first one that closes the thinking or after which the closing falls due
            Count ahead = now_;
            int end = i;
            while (end < n) {
                step(ahead, rows[end]);
                ++end;
                if (ahead.phase.thinking != now_.phase.thinking || due(ahead)) break;
            }
            if (inner_) {
                const int r = inner_->scan(rows + i, end - i);
                if (r >= 0) {
                    for (int k = 0; k < r; ++k) step(now_, rows[i + k]);
                    publish();
                    return i + r;
                }
            }
            now_ = ahead;
            i = end;
            continue;
        }
        if (inner_) {
            const int r = inner_->scan(rows + i, n - i);
            if (r >= 0) {
                now_.total += r;
                publish();
                return i + r;
            }
        }
        now_.total += n - i;
        i = n;
    }
    publish();
    return -1;
}

bool BudgetGuard::fill_allowed(uint8_t* allow, size_t n_vocab) {
    if (!forcing_) return inner_ ? inner_->fill_allowed(allow, n_vocab) : false;
    std::memset(allow, 0, n_vocab);
    const int32_t t = forced_[pos_];
    if (t < 0 || static_cast<size_t>(t) >= n_vocab) return false;
    allow[t] = 1;
    return true;
}

bool BudgetGuard::take(int32_t token) {
    if (forcing_) {
        if (token != forced_[pos_]) return false;
        if (inner_ && !inner_->take(token)) return false;
        step(now_, token);
        if (++pos_ == forced_.size()) forcing_ = false;
        publish();
        return true;
    }
    if (inner_ && !inner_->take(token)) return false;
    step(now_, token);
    publish();
    return true;
}

int32_t BudgetGuard::best_allowed(const float* logits, size_t n_vocab) {
    if (forcing_) return forced_[pos_];
    return inner_ ? inner_->best_allowed(logits, n_vocab) : -1;
}

bool BudgetGuard::idle(int max_unobserved) {
    if (!idle_seen_) {
        idle_seen_ = true;
        latch_ask();
    }
    if (inner_ || forcing_) return false;
    if ((!now_.phase.thinking && !reopens()) || no_room_) return true;
    if (asked_ || closed_) return false;
    return !armed_ || static_cast<long long>(now_.thought) + max_unobserved < cfg_.budget;
}

void BudgetGuard::observe(int32_t token) {
    latch_ask();
    ++observed_;
    if (observed_ <= now_.total) return;   // scan or take has already counted this one
    step(now_, token);
    publish();
}

}  // namespace bfuzed
