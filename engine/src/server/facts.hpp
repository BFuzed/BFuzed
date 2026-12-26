#pragma once
// The topic "server": who and where this server is, and how it can be reached. Several parts of the server know something of it; each says its own members here.
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include "server/board.hpp"
#include "util/json_out.hpp"

namespace bfuzed {
class Facts {
public:
    explicit Facts(Board& board) : board_(board) {}
    // `part` is only a name for these members: they take the place of those that were said under it before. `for_others`: those of them that everybody may see.
    void set(const std::string& part, const JsonObject& members, const JsonObject& for_others) {
        std::string all, others;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            parts_[part] = {members, for_others};
            JsonObject a, b;
            for (const auto& [name, both] : parts_) a.members(both.first), b.members(both.second);
            all = a.str(), others = b.str();
        }
        board_.put("server", std::move(all), std::move(others));
    }
    void set(const std::string& part, const JsonObject& members) { set(part, members, members); }

private:
    Board& board_;
    std::mutex mu_;
    std::map<std::string, std::pair<JsonObject, JsonObject>> parts_;
};

}  // namespace bfuzed
