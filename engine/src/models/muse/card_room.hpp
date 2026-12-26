#pragma once
// Other programs use the card as well. When they need memory there while the engine runs, it gives some back, and takes it again when they are done: how much, says the rule of the 35B's pool (memory/card_watch.hpp),
// from what is really free on the card (memory/card_free.hpp). What goes is the port's: low planes of a lossless model (Model::give_back), conversations (batch_port.hpp).
//
// Only where the driver moves memory to RAM and back when the card is full, and windows then take up to ten times as long (Windows, WSL2). Elsewhere a full card slows nobody down.
#include "memory/card_watch.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace bfuzed::muse {
class CardRoom {
public:
    // What the card asks for, in the place of the driver and the rule. `given`: bytes given back so far.
    using Script = std::function<int64_t(size_t card, uint64_t given)>;

    // `state`: what the engine has now, for the log.
    CardRoom(size_t card, std::function<std::string()> state, Script script = nullptr) : card_(card), state_(std::move(state)), script_(std::move(script)) {}
    ~CardRoom() { say(true); }
    CardRoom(const CardRoom&) = delete;
    CardRoom& operator=(const CardRoom&) = delete;

    // Asked as often as the caller likes, on the card that is current: the driver hears of it every 100 ms. Bytes to give back; negative: so many may be taken again; 0: nothing to do.
    int64_t wants(uint64_t given);
    double again() const;                                     // at rest: in how many seconds to ask again; < 0: this driver moves no memory, nobody has to ask
    bool looked() const { return looked_; }                   // the last call of wants() has asked the driver, and
    // so much was free beyond the least with which windows are as fast as ever; negative: so much has to go, whoever needs it. (Windows gives every process a budget, and the runtime's count is what is left of it. A reply
    // ran at full speed with 370 MiB left, and five to thirty times slower with nothing.)
    int64_t spare() const { return free_ - kLeast; }
    void did(int64_t bytes, double ms);                       // the caller gave back so much, or took it (negative), and the engine stood still meanwhile
    void cannot(const std::string& why);                      // there is nothing (more) to give: said once, until something was given again, and once a minute at most
    void later();                                             // giving has failed, and would again at once: wants() says 0 for some seconds

private:
    static constexpr int64_t kLeast = 512 << 20;
    void say(bool now);                                       // a line when a second has passed without a change, and a minute since the last one

    const size_t card_;
    std::function<std::string()> state_;
    Script script_;
    CardWatch watch_;
    uint64_t asked_ = 0, until_ = 0, changed_ = 0, said_ = 0, warned_ = 0;                                           // ms; until_: not asked before that
    bool looked_ = false, pages_ = true;
    int64_t free_ = 0;                                        // bytes, at the last look
    int64_t back_ = 0, again_ = 0;                            // bytes, since the last line
    double ms_ = 0;
    bool told_ = false;
};

}  // namespace bfuzed::muse
