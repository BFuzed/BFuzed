#include "server/remembered.hpp"

#include <algorithm>

#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMost = 64 * 1024;
constexpr double kSaveAfter = 2.0;                            // several changes at once are written once

}  // namespace

void Remembered::start() {
    std::string note;
    Json j = read_own_json(file_, note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    j.type = Json::Obj;
    const std::string text = json_dumps(j);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        all_ = std::move(j);
    }
    board_.put("page", text);
}

std::string Remembered::text(const std::string& key) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const Json* j = all_.get(key);
    return j && j->is_str() ? j->s : std::string();
}

void Remembered::save() {
    std::string text;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (saved_) return;
        saved_ = true;
        text = json_dumps(all_);
    }
    std::string err;
    if (!write_whole(file_, text, err)) console::warn("%s\n", console::reason(err));
}

std::vector<Route> Remembered::routes() {
    return {{"POST", "/v1/page", Right::Manage, [this](Asked& a) {
        const Json* set = a.body.get("set");
        if (!set || set->type != Json::Obj) return a.refuse(400, "invalid_value", "\"set\" must be an object.", "set");
        const std::lock_guard<std::mutex> one(one_);
        std::string text;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            Json next = all_;
            for (const auto& [key, value] : set->o) {
                std::erase_if(next.o, [&](const auto& kv) { return kv.first == key; });
                if (value.type != Json::Null) next.o.emplace_back(key, value);
            }
            text = json_dumps(next);
            if (text.size() > kMost) return a.refuse(413, "too_large", "The interface can keep 64 KB.");
            all_ = std::move(next);
            saved_ = false;
        }
        board_.put("page", text);
        timers_.cancel(later_);
        later_ = timers_.after(kSaveAfter, [this] { save(); });
        a.reply("{}");
    }}};
}

}  // namespace bfuzed
