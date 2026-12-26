#pragma once
// A constraint on the tokens of one request (a grammar), checked by the engine between the sampling of a window's rows and the commit of the
// kept rows. Implemented by the grammar layer; the engine only sees this interface.
#include <cstddef>
#include <cstdint>

namespace bfuzed {
class TokenGuard {
public:
    virtual ~TokenGuard() = default;
    // rows[0..n) are the tokens the accept stage would keep. Returns -1 when every row is allowed (the state has advanced over all of them),
    // else the first refused row r (the state has advanced over the rows before r).
    virtual int scan(const int32_t* rows, int n) = 0;
    // After a refused row: allow[id] = 1 for every token the constraint allows next (n_vocab entries). False when no token is allowed.
    virtual bool fill_allowed(uint8_t* allow, size_t n_vocab) = 0;
    // Feeds the token drawn under the mask; false when the constraint still refuses it.
    virtual bool take(int32_t token) = 0;
    // The likeliest allowed token of a row's raw logits (the last resort when a masked draw is refused); -1 if none.
    virtual int32_t best_allowed(const float* logits, size_t n_vocab) = 0;

    // A lazy guard may sit out the windows in which it cannot act: while it is lazy() and idle(), the engine runs the plain accept for a window (the same
    // picks as a guarded accept that passes every row, without the host waiting for the window) and the guard learns the committed tokens through observe().
    virtual bool lazy() const { return false; }
    // `max_unobserved`: the most tokens that can be committed without the guard having observed them when the window is launched (the rows of the windows in
    // flight, and this window's). True: the guard cannot act within them, so this window needs no guard. Decided on the engine thread only.
    virtual bool idle(int max_unobserved) { (void)max_unobserved; return false; }
    // A committed token, in order, from the port that delivers the tokens (also those the guard has scanned itself).
    virtual void observe(int32_t token) { (void)token; }
};

}  // namespace bfuzed
