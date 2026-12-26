#pragma once
// How the computer is at this moment, for whoever looks after a server: the cards by the driver's word (its management library, which every driver brings; no CUDA is started), the processor, the memory.
// What the machine does not tell stays empty.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed {
struct CardNow {
    int index = 0;                                            // as nvidia-smi numbers it
    std::string name;                                         // "RTX 4090"
    std::string bus;                                          // its PCI address, as same_bus() compares it
    std::optional<double> load, temperature, power, power_limit, clock;                   // percent, degrees Celsius, watts, watts, MHz
    std::optional<double> to_card, from_card;                 // bytes a second over PCI Express
    uint64_t used = 0, free = 0, total = 0;                   // bytes; total 0: not told
    bool hot = false;                                         // it runs slower because of its temperature
};

class Computer {
public:
    Computer();
    ~Computer();
    Computer(const Computer&) = delete;
    Computer& operator=(const Computer&) = delete;

    // `transfers`: PCI Express as well; the driver measures that over 40 milliseconds a card, and the caller waits for it. One thread at a time.
    std::vector<CardNow> cards(bool transfers);
    std::vector<std::pair<std::string, double>> busy() const; // each card by its address, and how much of the last moment it worked, in percent: a call takes some hundredths of a millisecond
    std::string driver() const;                               // its version; empty: not told
    std::optional<double> processor();                        // percent of all cores since the last call

private:
    struct Driver;
    std::unique_ptr<Driver> d_;
    uint64_t busy_ = 0, all_ = 0;                             // of the processor, at the last call
};

bool same_bus(const std::string& a, const std::string& b);    // "0000:01:00.0" and "00000000:01:00.0" are one place
std::string system_name();                                    // "Windows 11", "Ubuntu 24.04.1 LTS"

}  // namespace bfuzed
