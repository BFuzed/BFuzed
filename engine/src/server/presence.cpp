#include "server/presence.hpp"

#include <utility>

#include "serve/relay.hpp"
#include "serve/shutdown_signal.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr double kEnds = 10.0;                                // so long the server before may take to end, when this one is a new start of it
constexpr double kTakenOver = 30.0;                           // so long it waits for a new owner: Studio was started anew, or has crashed

}  // namespace

Presence::Presence(Timers& timers, std::string user_data, RunningServer me, long long owner) : timers_(timers), user_data_(std::move(user_data)), me_(std::move(me)) {
    me_.owner = static_cast<uint32_t>(owner);
    if (owner) belongs_to(owner);
}

bool Presence::take(RunningServer& other) {
    std::string err;
    OnlyServer::Result r = only_.become(user_data_, me_, 0.0, other, err);
    if (r == OnlyServer::Result::Another) {                   // one that is ending is waited for; else there is one, and that is the answer
        EngineReply said;
        const int port = other.port ? other.port : other.page_port;
        const bool there = port && engine_call(port, "", "GET", "/v1/monitor?topics=server", "", 1500, said) && said.status > 0;
        if (!there || said.body.find("\"ending\":\"") != std::string::npos) r = only_.become(user_data_, me_, kEnds, other, err);
    }
    if (r == OnlyServer::Result::CannotTell) console::detail("%s\n", console::reason(err));                          // the port alone decides then
    taken_ = r == OnlyServer::Result::Yes;
    return r != OnlyServer::Result::Another;
}

void Presence::tell(int port, const std::string& host, int page_port) {
    const std::lock_guard<std::mutex> lock(mu_);
    me_.port = port, me_.host = host, me_.page_port = page_port;
    if (taken_) only_.tell(me_);
}

void Presence::belongs_to(long long pid) {
    std::shared_ptr<ProcessWatch> before;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (over_) return;
        timers_.cancel(end_);
        before = std::move(watch_);
        me_.owner = static_cast<uint32_t>(pid);
        if (taken_) only_.tell(me_);
    }
    before.reset();                                           // (without the lock: it waits for alone() to come back)
    if (!pid) return;
    auto watch = std::make_shared<ProcessWatch>(pid, [this] { alone(); });
    const std::lock_guard<std::mutex> lock(mu_);
    if (!over_) watch_ = std::move(watch);
}

void Presence::alone() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_) return;
    console::detail("BFuzed Studio has ended. The server ends in %.0f s, unless it is started again.\n", kTakenOver);
    end_ = timers_.after(rule_time(kTakenOver), [] { request_shutdown(); });
}

void Presence::stop() {
    std::shared_ptr<ProcessWatch> watch;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        over_ = true;
        timers_.cancel(end_);
        watch = std::move(watch_);
    }
}

std::vector<Route> Presence::routes() {
    return {{"POST", "/v1/server/owner", Right::Manage, [this](Asked& a) {
        const std::optional<double> pid = a.number("pid");
        belongs_to(pid ? static_cast<long long>(*pid) : 0);
        a.reply(JsonObject()("pid", pid ? Raw{json_text(*pid, 0)} : Raw{"null"}));
    }}};
}

}  // namespace bfuzed
