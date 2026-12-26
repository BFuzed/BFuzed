#pragma once
// The thinking budget of a request: the room a reply keeps for its answer, the budget fields a client may send, and the arithmetic that turns them
// into one number of tokens. The guard that enforces it is in budget_guard.hpp.
#include <string>

namespace bfuzed {
struct Json;

// What the server writes into a thinking that has reached its budget: two line feeds, a sentence, then the model's close of its thinking (ChatDialect::wrap_up).
inline constexpr const char* kWrapUpSentence = "\n\nI have thought about this long enough; time to give my answer.";
inline constexpr const char* kWrapUpText = "\n\nI have thought about this long enough; time to give my answer.</think>";   // of a model that closes it with one special token

// --answer-room auto|N: how many of a reply's tokens stay free for the answer after the thinking.
struct AnswerRoom {
    bool automatic = true;   // true: sized from the cap of the reply
    int reserve = 0;         // automatic == false: this many tokens (0 reserves nothing)
};

// "auto" or a whole number of 1 to 9 digits. False with a message that names the option.
bool parse_answer_room(const std::string& text, AnswerRoom& out, std::string& err);

// The tokens of a reply capped at `max_new` that are kept for the answer (always less than max_new when a thinking is allowed to start).
int answer_reserve(const AnswerRoom& room, int max_new);

// True when the wrap-up sentence (wrap_cost tokens) still fits in front of the reserved answer and leaves at least one token to think.
bool wrap_up_fits(const AnswerRoom& room, int max_new, int wrap_cost);

// The budget a request names in its body.
struct BudgetFields {
    bool given = false;      // one of the fields was present (and not null)
    long long value = 0;     // its value (0 or less: no budget, and no answer room either)
    std::string field;       // which field it was
};

// Looks for reasoning_budget_tokens, thinking_budget_tokens, reasoning_budget, thinking.budget_tokens (the first that is present and not null wins).
// False with a message when the chosen value is not a whole number.
bool read_budget_fields(const Json& request, BudgetFields& out, std::string& err);

// The thinking budget in tokens for a reply capped at `max_new` (0: none). `server_default` is --reasoning-budget.
int thinking_budget(const BudgetFields& fields, int server_default, const AnswerRoom& room, int max_new, int wrap_cost);

}  // namespace bfuzed
