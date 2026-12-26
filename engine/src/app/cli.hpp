#pragma once
// What the programs of both models show in the terminal: the start, a reply as it comes, its speed, a chat.
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace bfuzed::cli {
void loading(const char* model, uint32_t level);              // before anything slow happens

struct Ready {
    double seconds = 0.0;
    uint64_t card_bytes = 0, ram_bytes = 0;                   // the weights, on the card or cards and in RAM
    uint64_t card_total = 0, card_held = 0;                   // the memory of those cards, and what this process holds of it (card_held(), as the memory report says it); 0: not known
    std::string more;                                         // what else is worth knowing about them
    long long context = 0;                                    // tokens of one conversation; 0: not worth a word (one reply)
    std::string drafter;                                      // what drafts, and what else there is to say about how prompts and replies are computed; empty: no draft model, nothing else
};
void ready(const Ready& r);

// A reply as it comes: the answer on stdout, what the model thinks on stderr, so that a file gets the answer alone. Never waits for the terminal.
class ReplyView {
public:
    void thinking(const std::string& text) { show(1, text); }
    void answer(const std::string& text) { show(2, text); }
    void plain(const std::string& text);                      // the text as it is, on stdout
    void finish();                                            // everything is out, the last line is ended
private:
    void show(int kind, const std::string& text);
    void put(std::string& text, bool err);
    int kind_ = 0;                                            // what came last: 1 the thinking, 2 the answer
    std::string cut_;                                         // the first bytes of a character whose others are still to come
    bool any_ = false;
};

void speed(int prompt_tokens, int known, double prompt_tps, int reply_tokens, double reply_tps);

// A chat with the person at the terminal, until `exit` or the end of the input. `turn` answers a message, `reset` forgets the conversation.
void chat(const std::function<void()>& reset, const std::function<void(const std::string& message)>& turn);

uint64_t new_seed();                                          // for a reply that was given none
int failed(const std::string& why, int code = 1);             // says why the program ends; returns `code`
// Tells the options among `given` that this model does not use: those of `others`, which are for the model `whose`.
void not_used(const std::vector<std::string>& given, std::initializer_list<const char*> others, const char* whose);

}  // namespace bfuzed::cli
