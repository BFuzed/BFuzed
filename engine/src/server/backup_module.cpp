#include "server/backup_module.hpp"

#include "util/json_out.hpp"

namespace bfuzed {
namespace {
std::vector<std::string> names_in(const std::string& list) {  // "settings,presets"
    std::vector<std::string> all;
    for (size_t at = 0; at < list.size();) {
        const size_t end = std::min(list.find(',', at), list.size());
        if (end > at) all.push_back(list.substr(at, end - at));
        at = end + 1;
    }
    return all;
}

}  // namespace

std::vector<Route> BackupModule::routes() {
    const auto done = [](Asked& a, bool ok, const std::string& point, const std::string& err) {
        if (!ok) return a.refuse(409, "cannot_restore", err);
        a.reply(JsonObject()("point", point));
    };
    return {
        {"GET", "/v1/backup", Right::Manage, [this](Asked& a) { a.reply(to_json(backup_.offers(), backup_.points())); }},
        {"GET", "/v1/backup/file", Right::Manage, [this](Asked& a) {
            const std::string point = a.param("point"), secrets = a.param("secrets");
            const bool with = !secrets.empty() && secrets != "0" && secrets != "false";
            std::string text, err;
            if (point.empty() ? !backup_.make(names_in(a.param("parts")), with, text, err) : !backup_.read_point(point, with, text, err)) return a.refuse(point.empty() ? 400 : 404, point.empty() ? "invalid_value" : "not_found", err);
            a.send(200, "application/json", text, "Content-Disposition: attachment; filename=\"" + (point.empty() ? backup_.file_name() : point + ".json") + "\"\r\nCache-Control: no-store\r\n");
        }},
        {"POST", "/v1/backup/look", Right::Manage, [this](Asked& a) {
            const std::string point = a.text("point");
            BackupLook look;
            std::string err;
            if (point.empty() ? !backup_.look(a.text("text"), look, err) : !backup_.look_at_point(point, look, err)) return a.refuse(point.empty() ? 400 : 404, point.empty() ? "no_backup" : "not_found", err);
            a.reply(to_json(look));
        }},
        {"POST", "/v1/backup/restore", Right::Manage, [this, done](Asked& a) {
            std::string point, err;
            const bool ok = backup_.restore(a.text("text"), a.list("parts"), point, err);
            done(a, ok, point, err);
        }},
        {"POST", "/v1/backup/back", Right::Manage, [this, done](Asked& a) {
            std::string point, err;
            const bool ok = backup_.back_to(a.text("point"), a.list("parts"), point, err);
            done(a, ok, point, err);
        }},
        {"POST", "/v1/reset", Right::Manage, [this, done](Asked& a) {
            const std::vector<std::string> parts = a.list("parts");
            std::string point, err;
            const bool ok = backup_.reset(parts.empty() ? first_day_ : parts, point, err);
            done(a, ok, point, err);
        }}};
}

}  // namespace bfuzed
