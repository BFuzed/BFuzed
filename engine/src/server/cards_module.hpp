#pragma once
// The cards, the RAM and the processor: the topics "memory" (who holds how much of what) and "readings" (load, temperature, power), and what other parts ask about the cards.
//
// Nobody looks while nobody wants to know: a thread looks once a second while a model works or loads, every five seconds at rest, for some seconds after an engine has come or gone, and there is none otherwise. Windows tells the figures by itself
// (platform/cards.hpp); elsewhere the engine program does (`--cards`), started for as long as somebody looks. A driver that hangs holds up this thread and nothing else.
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "server/board.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
struct Card {
    int index = 0;                                            // as the driver counts them: --gpu takes this number
    std::string name, bus;                                    // "RTX 5090", "0000:01:00.0"
    bool supported = true;                                    // this program runs on it
    uint64_t total = 0, used = 0;                             // bytes
    uint64_t ram = 0;                                         // of the computer's RAM, what programs may lock for it; 0: no limit, or not known
    std::optional<double> load, temperature, power, power_limit, clock, pcie_in, pcie_out;                 // percent, degrees Celsius, watts, watts, MHz, bytes a second
    std::string slowed;                                       // "heat", "power": it runs slower than it could because of that; empty: it does not
    std::string link;                                         // "PCIe 5.0 x16": the best that it and its slot can do together; empty: not told
    uint64_t free() const { return total > used ? total - used : 0; }
};
struct CardHolder {                                           // another program with memory of a card
    int card = 0;
    std::string name;
    uint64_t bytes = 0;
    std::string path;                                         // of its file; empty: not known
};
struct Cards {
    std::string driver, why;                                  // why: there is no card to speak of, and the reason, for the user
    std::vector<Card> cards;
    std::vector<CardHolder> holders;                          // the largest first; one with memory of two cards stands here twice
    std::vector<std::string> others;                          // cards that nothing of ours runs on: it helps to say what was found
    double at = 0.0;                                          // rule clock; 0: nobody has looked yet
};

// Where the figures come from.
class CardSource {
public:
    virtual ~CardSource() = default;
    virtual void watch(bool on) = 0;                          // somebody looks from now on; nobody does any more
    virtual Cards look() = 0;
};
std::unique_ptr<CardSource> card_source(const std::string& engine_program);
bool read_cards(const std::string& line, Cards& out);         // a line of `bfuzed-engine --cards`

class CardsModule : public Module {
public:
    CardsModule(Board& board, Timers& timers, std::string engine_program);
    ~CardsModule() override;

    // How it is, at most so many seconds old. Waits for a look, a tenth of a second at the longest: then the last one that is known.
    Cards now(double age);
    void on_change(std::function<void()> f) { hearers_.push_back(std::move(f)); }                          // other cards than before, or known for the first time. While the server is put together
    void on_look(std::function<void(const Cards& c)> f) { lookers_.push_back(std::move(f)); }              // somebody has looked; on the thread that did
    std::function<std::string()> models_folder;               // whose drive the topic tells the free room of
    std::optional<Cards> all() const;                         // by the engine program's word: which there are, the driver, how they are connected; empty: it has not told yet
    uint64_t held(const std::string& bus) const;              // bytes that the engine that runs holds of this card, or of the RAM (""), by its own word
    uint64_t ours(const std::string& bus) const;              // the same while a model is on its way and has not said it yet, and while the driver still takes back what the last one held: with what is free, the room of a model

    // ---- what the keeper tells ----
    void engine_says(const Json& report);                     // {"memory": ...}, {"health": ...}
    void engine_gone();
    void engine_comes();                                      // a load has begun: what is taken from now on is its own
    void no_engine();                                         // it came to nothing: none runs, and none is on its way
    void look();                                              // something is different: one fresh reading now
    void working(bool on);                                    // a model loads or answers

    std::vector<Route> routes() override;                     // POST /v1/hardware/look
    void start() override;
    void stop() override;

private:
    struct Shared;                                            // what a thread that hangs may still touch
    void tick();                                              // the thread
    void put(const Cards& c);
    void ask();
    void begin_looking();
    void wanted(bool on);
    void look_at_all();                                       // which cards there are, by the engine program's word: once at the start, and when somebody asks

    Board& board_;
    Timers& timers_;
    const std::string program_;
    std::shared_ptr<Shared> s_;
    std::vector<std::function<void()>> hearers_;
    std::vector<std::function<void(const Cards&)>> lookers_;
};

}  // namespace bfuzed
