#pragma once
// The graphics cards by the system's own word (Windows): memory, load, temperature, power, clocks, and which program holds how much of a card's memory.
//
// The kernel is asked, as the task manager does it. No library of the driver is loaded and nothing is opened on a card: asking leaves nothing behind in this process and keeps no card awake. There is no
// thread; whoever wants to know asks, one thread at a time. A look takes about two milliseconds a card, nearly all of it for temperature and power. What the system does not tell stays empty.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed {
struct SystemCard {
    std::string name;                                         // "RTX 5090"
    std::string bus;                                          // its PCI address, as same_bus() compares it: "0000:01:00.0"
    uint64_t total = 0, used = 0;                             // bytes: what programs can have of it, and what all of them hold
    uint64_t ram = 0;                                         // of the computer's RAM, what the system lets programs lock for it ("shared GPU memory"); 0: not told
    std::optional<double> load;                               // percent of the time since the last call in which its busiest engine worked; empty at the first call
    std::optional<double> temperature, clock;                 // degrees Celsius, MHz of the shader units
    std::optional<double> power_share;                        // percent of the power it is made for (its default limit: the system knows no watts), at this very moment
    bool hot = false;                                         // so warm that it slows itself down
};

struct CardUser {                                             // a program that holds memory of a card, all of its processes together
    std::string program;                                      // its file
    std::string name;                                         // what the file says of itself ("Brave Browser"), else its name without the ending
    std::vector<uint32_t> processes;
    uint64_t bytes = 0;
};

class SystemCards {
public:
    SystemCards();
    ~SystemCards();
    SystemCards(const SystemCards&) = delete;
    SystemCards& operator=(const SystemCards&) = delete;

    std::vector<SystemCard> now();                            // NVIDIA's, in the order of their addresses, as nvidia-smi numbers them
    std::vector<std::string> others() const;                  // names of cards of other makers: nothing runs on them, but it helps to say what was found
    // Who holds memory of the card at this address, the largest first. Programs of the system and of other users cannot be asked and are not here: their share is what is missing to `used`.
    std::vector<CardUser> users(const std::string& bus, uint64_t least = 32u << 20);
    std::optional<uint64_t> held(uint32_t process, const std::string& bus = {});                            // by one process, of this card or of all; empty: it cannot be asked

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace bfuzed
