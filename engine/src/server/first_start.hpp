#pragma once
// The topic "start": what the interface shows while no model was ever loaded on this computer. One model is offered, with everything that one has to know before 70 GB are fetched, and a smaller one beside it; files
// that lie here already come first; and what stands in the way is said: no card that it runs on, a driver that is too old, no room, files of another kind. It is put together from the topics "library" and
// "catalog", and it is null for good as soon as a model was loaded once.
#include <functional>
#include <mutex>
#include <string>

#include "server/board.hpp"
#include "server/cards_module.hpp"
#include "server/routes.hpp"

namespace bfuzed {
// The topic, from the two others as they are.
// `usual`: the level that a request would load now, empty: none is complete. `needs`: what the smallest level needs, when none runs here: "12 GB of VRAM".
std::string first_start(const Json& library, const Json& catalog, const Cards& cards, const std::string& usual, const std::function<std::string()>& needs);

class FirstStart : public Module {
public:
    // `ever`: a model was loaded on this computer before.
    FirstStart(Board& board, CardsModule& cards, std::function<bool()> ever, std::function<std::string()> usual, std::function<std::string()> needs);
    void start() override { put(); }

private:
    void put();

    Board& board_;
    CardsModule& cards_;
    const std::function<bool()> ever_;
    const std::function<std::string()> usual_, needs_;
    std::mutex mu_;
};

}  // namespace bfuzed
