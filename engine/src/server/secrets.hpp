#pragma once
// The API key, the admin token and the values by which a device is known again: how they are made, compared and guarded against guessing.
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace bfuzed::secrets {
std::string random_hex(size_t bytes);                         // from the system's generator
std::string new_key();                                        // "sk-bf-" and 24 letters and digits: some programs take only keys that begin with sk-
std::string new_token();                                      // "K7QM-2XFD-9RTB": 12 signs that nobody mistakes for others, easily typed on a phone
bool made_here(std::string_view secret);                      // by one of these two: nobody guesses it
// A secret of the user's own. False with `err`, a sentence: too short, or with signs that a program cannot send.
bool usable(std::string_view own, std::string& err);

using Digest = std::array<uint8_t, 32>;
Digest digest(std::string_view text);                         // SHA-256
std::string to_hex(const Digest& d);
bool same(const Digest& a, const Digest& b);                  // takes the same time whatever they are
// What somebody has typed or sent, as the secret `real` is written: "k7qm 2xfd9rtb" for "K7QM-2XFD-9RTB". A secret that was not made here has to be exact.
std::string as_written(std::string_view given, std::string_view real);

// Guards against guessing: whoever has sent five different wrong ones has to wait, a minute at first, then longer. A program that sends the same wrong one again and again learns nothing by it and does not
// count: when its user corrects it, it is let in at once.
class Tries {
public:
    // `who`: an address, or a word for all who come the same way. `crowd`: a word for those who can call themselves whatever they like, as the guests of a tunnel can; empty: he is who he says. After fifty
    // wrong ones from all of a crowd together those of it wait who have not been right before. In how many seconds he may try again; 0: now.
    double wait(const std::string& who, const std::string& crowd, double now) const;
    bool wrong(const std::string& who, const std::string& crowd, const Digest& given, double now);          // true: a pause begins
    void right(const std::string& who, double now);           // his wrong ones are forgotten
    void known(const std::string& who, double now);           // he was right with something that does not make up for his wrong ones

private:
    struct One {
        std::vector<Digest> given;                            // the wrong ones since the last right one
        double until = 0.0, last = 0.0;
        int count = 0, pauses = 0;
    };
    bool count(const std::string& name, const Digest& given, double now, int free);
    mutable std::mutex mu_;
    std::map<std::string, One> all_;                          // by address, and by crowd
    std::map<std::string, double> known_;                     // who was right, and when
};

}  // namespace bfuzed::secrets
