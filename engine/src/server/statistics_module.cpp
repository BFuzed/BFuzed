#include "server/statistics_module.hpp"

#include "product.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
// "1,204 requests from YYYY-MM-DD to YYYY-MM-DD"
std::string in_words(const Statistics::Holds& h) {
    if (h.requests == 0) return {};
    const std::string n = console::grouped(static_cast<long long>(h.requests)) + (h.requests == 1 ? " request" : " requests");
    return h.first.empty() ? n : h.first == h.last ? n + " on " + h.first : n + " from " + h.first + " to " + h.last;
}

}  // namespace

StatisticsModule::StatisticsModule(Timers& timers, const std::string& folder) : s_(timers, {folder, rule_time(300.0), {}}) {}

void StatisticsModule::start() { s_.mark("version", kProductVersion, std::string("Updated to ") + kProductVersion); }

std::vector<Route> StatisticsModule::routes() {
    const auto question = [](Asked& a, StatisticsQuestion& q) {
        std::string err;
        if (read_question(a.req.query, q, err)) return true;
        a.refuse(400, "invalid_value", err);
        return false;
    };
    return {
        {"GET", "/v1/statistics", Right::Manage, [this, question](Asked& a) {
            if (StatisticsQuestion q; question(a, q)) a.reply(s_.json(q));
        }},
        {"GET", "/v1/statistics/export", Right::Manage, [this, question](Asked& a) {
            StatisticsQuestion q;
            if (!question(a, q)) return;
            const std::string name = product_slug() + "-statistics" + (q.from.empty() ? "" : "-" + q.from) + (q.to.empty() ? "" : "_" + q.to) + ".csv";
            a.send(200, "text/csv; charset=utf-8", s_.csv(q), "Content-Disposition: attachment; filename=\"" + name + "\"\r\n");
        }},
        {"POST", "/v1/statistics/clear", Right::Manage, [this](Asked& a) {
            uint64_t requests = 0;
            std::string err;
            if (!s_.clear(a.text("from"), a.text("to"), requests, err)) { const bool day = err.find("YYYY") != std::string::npos; return a.refuse(day ? 400 : 500, day ? "invalid_value" : "cannot_save", err); }       // a day that is none, or a drive that does not take it
            a.reply(JsonObject()("requests", requests)("can_undo", requests > 0));
        }},
        {"POST", "/v1/statistics/undo", Right::Manage, [this](Asked& a) {
            std::string err;
            if (!s_.undo_clear(err)) return a.refuse(409, "nothing_to_undo", err);
            a.reply("{}");
        }},
        {"POST", "/v1/clients/rename", Right::Manage, [this](Asked& a) {
            std::string err;
            if (!s_.rename(a.text("client"), a.text("name"), err)) return a.refuse(400, "invalid_value", err, "client");
            for (const auto& f : renamed_) f();
            a.reply("{}");
        }}};
}

BackupPart::Fit StatisticsModule::Part::fit(const Json& data, int) const {
    Fit f;
    if (data.type != Json::Null && data.type != Json::Obj) { f.err = "These are no statistics."; return f; }
    const std::string now = in_words(Statistics::holds(s_.give())), then = in_words(Statistics::holds(data));
    if (now != then) f.changes.push_back({"Statistics", now, then});
    f.text = now == then ? "Nothing changes." : now.empty() ? "They are added: " + then + "." : then.empty() ? "Those of this computer go: " + now + "." : "Those of this computer (" + now + ") are replaced by " + then + ".";
    return f;
}

bool StatisticsModule::Part::take(const Json& data, int, std::string& err) { return s_.take(data, err); }

}  // namespace bfuzed
