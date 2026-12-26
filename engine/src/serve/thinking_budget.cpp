#include "serve/thinking_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "chat_format.hpp"

namespace bfuzed {
bool parse_answer_room(const std::string& text, AnswerRoom& out, std::string& err) {
    if (text == "auto") {
        out.automatic = true;
        out.reserve = 0;
        return true;
    }
    bool digits = !text.empty() && text.size() <= 9;
    for (char c : text) digits = digits && c >= '0' && c <= '9';
    if (!digits) {
        err = "--answer-room expects auto or a whole number of tokens (0 reserves nothing), got '" + text + "'";
        return false;
    }
    out.automatic = false;
    out.reserve = std::atoi(text.c_str());
    return true;
}

int answer_reserve(const AnswerRoom& room, int max_new) {
    if (room.automatic) {
        if (max_new < 32) return 0;
        return std::min(std::max(512, max_new / 4), max_new / 2);
    }
    if (room.reserve <= 0) return 0;
    return std::max(0, std::min(room.reserve, max_new - 1));
}

bool wrap_up_fits(const AnswerRoom& room, int max_new, int wrap_cost) {
    return static_cast<long long>(max_new) - answer_reserve(room, max_new) - wrap_cost >= 1;
}

namespace {
// A number token as a whole number: lenient prefix parse, finite, integral; clamped to +-2e9.
bool whole_number(const Json& j, long long& out) {
    if (j.type != Json::Num) return false;
    char* end = nullptr;
    const double v = std::strtod(j.s.c_str(), &end);
    if (end == j.s.c_str() || !std::isfinite(v) || v != std::floor(v)) return false;
    out = static_cast<long long>(std::max(-2.0e9, std::min(2.0e9, v)));
    return true;
}

}  // namespace

bool read_budget_fields(const Json& request, BudgetFields& out, std::string& err) {
    out = BudgetFields();
    struct Candidate {
        const char* name;
        const Json* value;
    };
    const Json* thinking = request.get("thinking");
    const Json* nested = thinking && thinking->type == Json::Obj ? thinking->get("budget_tokens") : nullptr;
    const Candidate order[] = {
        {"reasoning_budget_tokens", request.get("reasoning_budget_tokens")},
        {"thinking_budget_tokens", request.get("thinking_budget_tokens")},
        {"reasoning_budget", request.get("reasoning_budget")},
        {"thinking.budget_tokens", nested},
    };
    for (const Candidate& c : order) {
        if (!c.value || c.value->type == Json::Null) continue;
        long long v = 0;
        if (!whole_number(*c.value, v)) {
            err = std::string(c.name) + ": expected a whole number (0 = none)";
            return false;
        }
        out.given = true;
        out.value = v;
        out.field = c.name;
        return true;
    }
    return true;
}

int thinking_budget(const BudgetFields& fields, int server_default, const AnswerRoom& room, int max_new, int wrap_cost) {
    const long long raw = fields.given ? fields.value : static_cast<long long>(server_default);
    const long long budget = raw > 0 ? raw : 0;
    const int reserve = answer_reserve(room, max_new);
    if (reserve == 0) return static_cast<int>(budget);
    if (fields.given && fields.value <= 0) return static_cast<int>(budget);   // an explicit "none" opts out of the answer room as well
    long long limit = static_cast<long long>(max_new) - reserve;
    if (wrap_up_fits(room, max_new, wrap_cost)) limit -= wrap_cost;           // the wrap-up belongs to the thinking; the answer keeps its whole reserve
    return static_cast<int>(budget == 0 || budget > limit ? limit : budget);
}

}  // namespace bfuzed
