#include "server/studio_module.hpp"

#include <algorithm>

namespace bfuzed {
namespace {
constexpr size_t kLongest = size_t(1) << 20;                  // bytes of what it may say

const Json* part(const Json& j, const char* name, Json::Type type) {
    const Json* const p = j.get(name);
    return p && p->type == type ? p : nullptr;
}

// The programs that BFuzed makes room for: those that Studio has found, and those that the user has decided about, also while Studio is not there to find them. What is done with each is a setting of its own.
JsonObject programs(const Json& said, const Json& settings) {
    const Json* const found = part(said, "programs", Json::Obj);
    const Json* const decided = part(settings, "programs", Json::Obj);
    JsonObject all;
    int order = 0;
    if (found)
        for (const auto& [id, p] : found->o) {
            if (p.type != Json::Obj) continue;
            JsonObject one;
            one("order", order++);
            for (const auto& [name, v] : p.o)
                if (name != "order" && name != "do") one(name, v);
            const Json* const mine = decided ? decided->get(id) : nullptr;
            const Json* const its = p.get("do");
            all(id, one("do", mine && mine->is_str() ? mine->s : its && its->is_str() ? its->s : "nothing"));
        }
    if (decided)
        for (const auto& [id, what] : decided->o)
            if (what.is_str() && !(found && found->get(id)))
                all(id, JsonObject()("order", order++)("name", id.substr(id.find_last_of("\\/") + 1))("kind", "added")("path", id)("last", nullptr)("running", false)("vram", nullptr)("do", what.s));
    return all;
}

}  // namespace

void StudioModule::put() const {
    if (!here_ && said_.type != Json::Obj) return board_.put("studio", "null");
    Json mine;
    std::string err;
    if (!settings || !json_parse(settings(), mine, err)) mine = Json();
    JsonObject o;
    o("running", runs_);
    for (const char* name : {"version", "autostart", "shortcut"}) {
        const Json* const p = said_.get(name);
        o(name, p ? Raw{json_text(*p)} : Raw{"null"});
    }
    board_.put("studio", o("programs", programs(said_, mine)).str());
}

void StudioModule::start() {
    const std::lock_guard<std::mutex> lock(mu_);
    put();
}

void StudioModule::stop() {
    std::shared_ptr<ProcessWatch> watch;                      // goes when the lock is free again: it waits for ended() to come back
    const std::lock_guard<std::mutex> lock(mu_);
    over_ = true;
    watch = std::move(watch_);
}

void StudioModule::touched() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!over_) put();
}

void StudioModule::ended(long long pid) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_ || pid != pid_) return;
    rung_ = true;
    if (!runs_) return;
    runs_ = false;
    put();
}

void StudioModule::said(Asked& a) {
    const auto is = [&a](const char* name, Json::Type type) { const Json* const p = a.body.get(name); return !p || p->type == type || p->type == Json::Null; };
    if (a.req.body.size() > kLongest) return a.refuse(413, "too_large", "This is too much for a status.");
    if (!json_numbers_ok(a.body)) return a.refuse(400, "not_json", "Send a JSON object.");
    for (const char* name : {"autostart", "shortcut", "programs"})
        if (!is(name, Json::Obj)) return a.refuse(400, "invalid_value", std::string("\"") + name + "\" is an object.", name);
    if (!is("version", Json::Str)) return a.refuse(400, "invalid_value", "\"version\" is a text.", "version");
    const long long pid = static_cast<long long>(std::clamp(a.number("pid").value_or(0.0), 0.0, 4294967295.0));
    std::shared_ptr<ProcessWatch> before, next;               // these, too, go without the lock
    bool watched;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        said_ = a.body;
        runs_ = a.flag("running", true);
        if (pid != pid_ || rung_) before = std::move(watch_);
        pid_ = pid, rung_ = false;
        watched = over_ || watch_;
        put();
    }
    a.reply("{}");
    if (!pid || watched) return;
    next = std::make_shared<ProcessWatch>(pid, [this, pid] { ended(pid); });
    const std::lock_guard<std::mutex> lock(mu_);
    if (!over_ && pid == pid_) std::swap(watch_, next);
}

std::vector<Route> StudioModule::routes() {
    return {{"POST", "/v1/studio/status", Right::Manage, [this](Asked& a) { said(a); }}};
}

}  // namespace bfuzed
