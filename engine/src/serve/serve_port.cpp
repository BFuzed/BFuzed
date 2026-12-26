#include "serve/serve_port.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "serve/engine_loop.hpp"
#include "serve/http_server.hpp"
#include "serve/reporter.hpp"
#include "serve/shutdown_signal.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr size_t kFromServer = 8192;                          // connections: the server in front has the limit
}

// Addresses that every computer has: they say nothing about this one.
static bool known(const std::string& host) { return is_loopback_host(host) || host == "0.0.0.0" || host == "::" || host == "[::]"; }

bool serve_port(EnginePort& port, const BpeTokenizer& tok, const ServerOptions& opt, std::string& err, const std::function<void(JobQueue&, Metrics&)>& prepare) {
    grammar::set_tool_form(opt.dialect->tool_form());
    // Behind a server that one counts who waits, and refuses the next one: what it lets through fits in here also when all of it comes at once.
    JobQueue queue(static_cast<size_t>(opt.queue_max) + (opt.behind_server ? static_cast<size_t>(opt.slots) : 0));
    Metrics metrics;
    if (prepare) prepare(queue, metrics);
    ApiHandler api(opt, tok, queue, metrics);
    std::optional<Reporter> reporter;
    if (opt.behind_server) {
        metrics.set_port(port.info());
        metrics.set_details(port.memory(), port.health());
        reporter.emplace(api.book(), metrics, [&api] { return api.options(); });
        api.set_reporter(&*reporter);
    }
    HttpServer server(api, opt);
    if (opt.behind_server) server.most_connections = kFromServer;
    if (!server.start(err)) return false;
    if (!is_loopback_host(opt.host) && opt.api_key.empty())
        console::warn("No API key: anybody who reaches %s can use the model (--api-key)\n", known(opt.host) ? console::ours(opt.host) : opt.host.c_str());
    if (reporter) {                                           // the server in front waits for this; the clients reach that one, and it says where
        reporter->listens(server.port());
    } else {
        console::say("Listening on http://%s:%d (OpenAI-compatible, docs/api.md); up to %d request%s at once. Ctrl+C stops the server.\n", known(opt.host) ? console::ours(opt.host) : opt.host.c_str(), server.port(), port.slots(), port.slots() == 1 ? "" : "s");
    }
    EngineLoop loop(port, queue, metrics);
    // A signal (Ctrl+C, SIGTERM, the console closing), POST /v1/shutdown or the end of the server in front stops it; this thread's loop then ends and the caller winds its engine down.
    // The handlers go in only now: until the server runs, Ctrl+C keeps ending the process at once (a model load can take minutes).
    install_shutdown_handlers();
    struct Stop { std::mutex mu; std::function<void()> f; };
    const auto stop = std::make_shared<Stop>();
    stop->f = [&] {
        if (reporter) reporter->ends();
        loop.request_stop();
    };
    std::thread([stop] {                                      // it may wait for longer than this function lives: the loop also ends when the port cannot go on
        wait_for_shutdown();
        const std::lock_guard<std::mutex> lock(stop->mu);
        if (stop->f) stop->f();
    }).detach();
    loop.run();
    {
        const std::lock_guard<std::mutex> lock(stop->mu);
        stop->f = nullptr;
    }
    server.stop();   // no new connections; the requests that ran were ended with an error by the loop
    api.set_reporter(nullptr);
    err = port.lost();
    return err.empty();
}

}  // namespace bfuzed
