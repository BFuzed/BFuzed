#include "server/life.hpp"

#include <algorithm>
#include <filesystem>
#include <utility>

#include "serve/api_json.hpp"
#include "serve/shutdown_signal.hpp"
#include "server/model_names.hpp"
#include "server/server.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

constexpr double kAMoment = 600.0;                            // what lies there longer was not left for this start

}  // namespace

const char* Life::word(End what) { return what == End::Update ? "update" : what == End::Restart ? "restart" : "stop"; }

Life::Life(Board& board, Facts& facts, Keeper& keeper, std::string file) : board_(board), facts_(facts), keeper_(keeper), file_(std::move(file)) {
    read();
    board_.on_change({"engine"}, [this] { look(); });
}

void Life::read() {
    std::string text, err;
    Json j;
    const bool there = read_whole(file_, text, err) == FileRead::Yes && json_parse(text, j, err) && j.type == Json::Obj;
    std::error_code ec;
    for (const char* const ending : {"", ".old"}) {
        const std::string f = file_ + ending;
        fs::remove(fs::path(std::u8string(f.begin(), f.end())), ec);
    }
    if (!there) return;
    double at = 0.0, door = 0.0;
    if (!json_number(j.get("at"), at) || wall_now() - at > kAMoment || at > wall_now() + 1.0) return;
    if (json_number(j.get("port"), door) && door > 0.0 && door < 65536.0) before_.port = static_cast<int>(door);
    if (const Json* v = j.get("load"); v && v->is_str()) before_.load = v->s;
    json_bool(j.get("update"), before_.update);
    if (const Json* all = j.get("pauses"); all && all->type == Json::Arr)
        for (const Json& p : all->a) {
            const Json *by = p.get("by"), *name = p.get("name");
            Pause x{by && by->is_str() ? by->s : "", name && name->is_str() ? name->s : "", {}};
            if (double until = 0.0; json_number(p.get("until"), until)) x.until = until;
            if (!x.by.empty() && (!x.until || *x.until > wall_now())) before_.pauses.push_back(std::move(x));
        }
}

void Life::listens() {
    for (const Pause& p : before_.pauses) keeper_.pause(p.by, p.name, When::Now, p.until);
    if (before_.load.empty() || !before_.pauses.empty()) return;
    if (const std::string s = keeper_.status().state; s != "none" && s != "unloaded") return;                              // somebody was quicker
    if (const Keeper::Result r = keeper_.load(before_.load, When::Idle, {before_.update ? Who::Update : Who::Start, ""}); r.is == Keeper::Result::Refused) {
        const size_t cut = std::min(before_.load.find('/'), before_.load.size());
        const std::string typed = names::of_level(names::of_model(before_.load.substr(0, cut), ""), std::string_view(before_.load).substr(std::min(cut + 1, before_.load.size())));
        console::warn("%s not loaded again (%s): %s\n", console::ours(typed), console::ours(r.code), r.message.c_str());
    }
}

Keeper::Result Life::end(End what, When when) {
    const Keeper::Status s = keeper_.status();
    if (when == When::Ask && s.running) return keeper_.unload(when, {Who::Update, word(what)});                          // changes nothing, and says who runs
    {
        const std::lock_guard<std::mutex> lock(mu_);
        next_ = {};
        next_.update = what == End::Update;
        if (s.model && (s.loaded || s.state == "loading")) next_.load = s.model->id;
        Json j;
        std::string err;
        if (json_parse(s.json, j, err))
            if (const Json* holds = j.get("holds"); holds && holds->type == Json::Obj)
                for (const auto& [by, h] : holds->o) {
                    if (by == "game") continue;               // Studio knows whether it still runs
                    const Json* name = h.get("name");
                    Pause p{by, name && name->is_str() ? name->s : "", {}};
                    if (double until = 0.0; json_number(h.get("until"), until)) p.until = until;
                    next_.pauses.push_back(std::move(p));
                }
        asked_ = false;
    }
    what_ = what;
    waits_ = when != When::Now && (s.running + s.queued > 0 || (when == When::Idle && s.state == "loading"));
    Keeper::Result r;
    if (!waits_) go();
    else {
        r.is = Keeper::Result::Waits, r.running = s.running + s.queued;
        look();
    }
    return r;
}

// A model that is being loaded comes up first, and whoever waits for it gets his answer. Then it is unloaded, because that holds back whoever comes later until those that run now have finished.
void Life::look() {
    if (!waits_) return;
    const Keeper::Status s = keeper_.status();
    if (s.state == "loading") return;
    if (s.state != "ready" && s.state != "unloading") {
        if (waits_.exchange(false)) go();
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (std::exchange(asked_, true)) return;
    }
    if (keeper_.unload(When::Idle, {Who::Update, word(what_)}).is == Keeper::Result::Done && waits_.exchange(false)) go();
}

void Life::not_yet() {
    if (!waits_.exchange(false)) return;
    what_ = End::Stop;
    bool asked;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        asked = std::exchange(asked_, false);
    }
    if (asked) keeper_.cancel_change();
}

void Life::go() {
    if (what_ != End::Stop) {
        code_ = kStartAgain;
        JsonArray pauses;
        std::string load, err;
        bool update;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            load = next_.load, update = next_.update;
            for (const Pause& p : next_.pauses) pauses(JsonObject()("by", p.by)("name", p.name)("until", p.until));
        }
        const int at = port ? port() : 0;
        if (!write_whole(file_, JsonObject()("version", 1)("at", wall_now())("port", at)("load", load)("update", update)("pauses", pauses).str() + "\n", err)) console::warn("%s\n", console::reason(err));
    }
    facts_.set("ending", JsonObject()("ending", why()));
    request_shutdown();
}

std::vector<Route> Life::routes() {
    const auto route = [this](const char* path, End what) {
        return Route{"POST", path, Right::Manage, [this, what](Asked& a) {
            const std::string s = a.text("when");
            if (!s.empty() && s != "idle" && s != "now") return a.refuse(400, "invalid_value", "\"when\" is \"idle\" or \"now\".", "when");
            const When when = s == "idle" ? When::Idle : s == "now" ? When::Now : When::Ask;
            const Keeper::Status now = keeper_.status();
            if (when == When::Now || now.running + now.queued == 0) {                         // the answer first: afterwards nobody may be there to give it
                a.reply(JsonObject()("state", word(what)));
                end(what, When::Now);
                return;
            }
            const Keeper::Result r = end(what, when);
            if (r.is == Keeper::Result::Busy) return a.refuse(409, "busy", std::to_string(r.running) + (r.running == 1 ? " request is running." : " requests are running."), {}, JsonObject()("running", r.running)("clients", r.clients));
            a.reply(JsonObject()("state", "waits")("running", r.running), 202);
        }, false};
    };
    return {route("/v1/server/stop", End::Stop), route("/v1/server/restart", End::Restart)};
}

}  // namespace bfuzed
