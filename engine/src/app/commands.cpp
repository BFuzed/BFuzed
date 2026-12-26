#include "app/commands.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <thread>

#include "platform/browser.hpp"
#include "platform/port.hpp"
#include "product.hpp"
#include "serve/api_json.hpp"
#include "serve/relay.hpp"
#include "server/model_names.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"

namespace bfuzed::commands {
const char* const kHelp =
    "\n"
    "Commands for the running server:\n"
    "  bfuzed status [--json]          model, requests, downloads, address\n"
    "  bfuzed load [model]             load a model; without a name the last one\n"
    "  bfuzed unload                   free VRAM and RAM; the next request loads it again\n"
    "  bfuzed pause [time]             unload and refuse requests: 30m, 1h, or until resume\n"
    "  bfuzed resume                   take requests again\n"
    "  bfuzed download <model>         download a model\n"
    "  bfuzed stop                     end the server\n"
    "      --now                       cancel running requests instead of letting them finish\n"
    "\n"
    "Reports:\n"
    "  bfuzed report [number]          show an error as it would be sent, ask, and send it\n"
    "  bfuzed --reports <mode>         off, faults (errors) or all (errors and performance), from now on\n";

namespace {
constexpr int kOneLoad = 1800 * 1000;                         // ms

struct Said {
    int status = 0;                                           // 0: no answer
    Json body;
    std::string text(const char* key) const {
        const Json* x = body.get(key);
        return x && x->is_str() ? x->s : "";
    }
    std::string error() const {
        const Json* e = body.get("error");
        const Json* m = e ? e->get("message") : nullptr;
        return m && m->is_str() ? m->s : status ? "the server answered with an error (" + std::to_string(status) + ")" : "the server does not answer";
    }
};

struct Server {
    int port = 0;
    Said ask(const std::string& method, const std::string& path, const std::string& body = {}, int timeout_ms = 10000) const {
        EngineReply r;
        Said s;
        std::string err;
        if (!engine_call(port, "", method, path, body, timeout_ms, r)) return s;
        s.status = r.status;
        json_parse(r.body, s.body, err);
        return s;
    }
    Json topic(const char* name) const {
        const Said s = ask("GET", std::string("/v1/monitor?topics=") + name);
        const Json* topics = s.body.get("topics");
        const Json* t = topics ? topics->get(name) : nullptr;
        return t ? *t : Json();
    }
};

std::string text_of(const Json& j, const char* key) {
    const Json* x = j.get(key);
    return x && x->is_str() ? x->s : "";
}
double number_of(const Json& j, const char* key) {
    double v = 0.0;
    json_number(j.get(key), v);
    return v;
}
std::string model_of(const Json& engine) {
    const Json* m = engine.get("model");
    if (!m || m->type != Json::Obj) return "";
    const std::string api = text_of(*m, "api");               // as it is typed: qwen4-35b:6.59
    return api.empty() ? names::of_level(names::of_model(text_of(*m, "family"), ""), text_of(*m, "level")) : api;
}

int failed(const std::string& why, int code = 1) {
    console::problem("%s\n", console::reason(why));
    return code;
}

std::optional<double> seconds_of(const std::string& s) {      // "30m", "1h", "90s", "45": minutes
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    const std::string unit = end;
    if (end == s.c_str() || v <= 0.0) return {};
    if (unit == "s") return v;
    if (unit.empty() || unit == "m" || unit == "min") return 60.0 * v;
    if (unit == "h") return 3600.0 * v;
    return {};
}

std::string how_far(const Json& download) {                   // "1.9 of 17.8 GB, 121 MB/s, 2 min left"
    const double bytes = number_of(download, "bytes"), done = number_of(download, "done"), speed = number_of(download, "speed"), left = number_of(download, "left");
    std::string line = json_text(done / 1e9, 1) + " of " + json_text(bytes / 1e9, 1) + " GB";
    if (speed > 0) line += ", " + json_text(speed / 1e6, 0) + " MB/s";
    if (left > 0) line += ", " + (left < 90 ? json_text(left, 0) + " s" : json_text(left / 60.0, 0) + " min") + " left";
    return line;
}

int status(const Server& server, bool as_json) {
    const Json engine = server.topic("engine"), facts = server.topic("server");
    if (engine.type != Json::Obj) return failed("the server does not answer");
    if (as_json) return std::printf("%s\n", JsonObject()("engine", engine)("server", facts).str().c_str()), 0;
    const std::string state = text_of(engine, "state"), model = model_of(engine);
    const int running = static_cast<int>(number_of(engine, "running"));
    std::string first = state == "ready" ? (running ? "working: " : "ready: ") + model : state == "loading" ? "loading " + model : state == "unloading" ? "unloading " + model : state == "paused" ? "paused" : state == "failed" ? "failed: " + model : state == "none" ? "no model installed" : "no model loaded";
    if (state == "loading")
        if (const Json* l = engine.get("loading"); l && number_of(*l, "percent") > 0) first += ", " + json_text(number_of(*l, "percent"), 0) + " %";
    if (running) first += running == 1 ? ", 1 request" : ", " + std::to_string(running) + " requests";
    std::printf("%s\n", first.c_str());
    const std::string why = text_of(engine, "why"), then = text_of(engine, "then");
    if (!why.empty() || !then.empty()) std::printf("%s%s%s\n", why.c_str(), why.empty() || then.empty() ? "" : " ", then.c_str());
    const Json downloads = server.topic("downloads");
    if (const Json* items = downloads.get("items"))
        for (const auto& [id, d] : items->o) {
            const std::string how = text_of(d, "state");
            if (how == "done") continue;
            std::string line = how == "running" ? "downloading " : "download of ";
            line += (text_of(d, "title").empty() ? id : text_of(d, "title")) + ": " + how_far(d);
            if (how != "running" && !text_of(d, "text").empty()) line += ". " + text_of(d, "text");
            bool load = false;
            if (json_bool(d.get("load_after"), load); load) line += ", loaded when it is finished";
            std::printf("%s\n", line.c_str());
        }
    std::printf("%s\n", text_of(facts, "address").c_str());
    if (const std::string how = way_in(server.port); !how.empty()) std::printf("from another computer: %s\n", how.c_str());
    return 0;
}

// A call that running requests stand in the way of: who sits at the terminal is asked, a script lets them finish.
Said ask_when(const Server& server, const std::string& path, JsonObject body, bool now, int timeout_ms, bool& given_up) {
    const auto with = [&](const char* when) {
        JsonObject b = body;
        if (when) b("when", when);
        return server.ask("POST", path, b.str(), timeout_ms);
    };
    given_up = false;
    if (now) return with("now");
    const Said s = with(nullptr);
    const Json* e = s.body.get("error");
    if (s.status != 409 || !e || text_of(*e, "code") != "busy") return s;
    if (!console::interactive()) return with("idle");
    console::say("%s [W]ait, stop it [n]ow, or [c]ancel? ", s.error().c_str());
    std::string line;
    if (!console::read_line(line) || line == "c" || line == "C" || line == "x") return given_up = true, s;
    return with(line == "n" || line == "N" ? "now" : "idle");
}

int download(const Server& server, const std::string& name) {
    if (name.empty()) return failed("which model?\ntry: bfuzed download qwen4-35b:6.59", 2);
    const Said s = server.ask("POST", "/v1/downloads/add", JsonObject()("model", name).str(), 60000);
    if (s.status == 0 || s.status >= 300) return failed(s.error());
    std::string id = s.text("id");
    if (id.empty()) return std::printf("%s is already on this computer\n", name.c_str()), 0;
    for (std::string last;; std::this_thread::sleep_for(std::chrono::seconds(1))) {                          // (somebody waits in front of it)
        const Json all = server.topic("downloads");
        const Json* items = all.get("items");
        const Json* d = items ? items->get(id) : nullptr;
        const std::string state = d ? text_of(*d, "state") : "done";
        if (state == "done") return console::say("\r%-78s\n", ("downloaded " + name).c_str()), 0;
        if (state == "failed" || state == "paused") return failed("\n" + (text_of(*d, "text").empty() ? "the download has stopped" : text_of(*d, "text")));
        std::string line = how_far(*d);
        if (state != "running") line += ". " + text_of(*d, "text");
        if (line != last) console::say("\r%-78s", line.c_str());
        last = line;
    }
}

}  // namespace

bool is_one(const std::vector<std::string>& words) {
    static const std::vector<std::string> all = {"status", "load", "unload", "pause", "resume", "stop", "download"};
    return !words.empty() && std::find(all.begin(), all.end(), words[0]) != all.end();
}

int run(const std::vector<std::string>& given, const std::string& user_data) {
    std::vector<std::string> words;
    bool now = false, as_json = false;
    for (size_t i = 1; i < given.size(); ++i) {
        if (given[i] == "--now") now = true;
        else if (given[i] == "--json" && given[0] == "status") as_json = true;
        else if (given[i] == "--home" && i + 1 < given.size()) ++i;                                         // (looked at before)
        else if (given[i].compare(0, 2, "--") == 0) return failed("unknown option " + given[i] + " for bfuzed " + given[0] + "\ntry: bfuzed --help all", 2);
        else words.push_back(given[i]);
    }
    const std::string what = given[0], name = words.empty() ? "" : words[0];
    if (words.size() > (what == "load" || what == "pause" || what == "download" ? 1u : 0u)) return failed("unknown word '" + words.back() + "' for bfuzed " + what + "; a name with blanks needs quotation marks", 2);
    const std::optional<RunningServer> there = running_server(user_data);
    if (!there || (!there->port && !there->page_port)) return failed("no server is running; start it with: bfuzed serve");
    const Server server{there->port ? there->port : there->page_port};
    if (what == "status") return status(server, as_json);
    if (what == "download") return download(server, name);

    JsonObject body;
    std::string path = "/v1/" + what;
    if (what == "load" && !name.empty()) body("model", name);
    if (what == "pause" && !name.empty()) {
        const std::optional<double> seconds = seconds_of(name);
        if (!seconds) return failed("pause expects a time such as 30m or 1h, got '" + name + "'", 2);
        body("for", *seconds);
    }
    if (what == "stop") path = "/v1/server/stop";
    bool given_up = false;
    const Said s = ask_when(server, path, body, now, kOneLoad, given_up);
    if (given_up) return 1;
    if (s.status == 0 || s.status >= 300) return failed(s.error());
    if (what == "stop") {                                     // whoever stops it wants to do something with its folder next
        if (s.text("state") == "waits") std::printf("stopping when the running requests have finished\n"), std::fflush(stdout);
        for (const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(s.text("state") == "waits" ? 3600 : 60); std::chrono::steady_clock::now() < until; std::this_thread::sleep_for(std::chrono::milliseconds(50)))
            if (const std::optional<RunningServer> still = running_server(user_data); !still || still->pid != there->pid) return std::printf("stopped\n"), 0;
        return failed("the server has not stopped yet");
    }
    Json engine = server.topic("engine");                     // (it is on its way: whoever typed this waits in front of it)
    for (int i = 0; i < 18000 && (text_of(engine, "state") == "unloading" || text_of(engine, "state") == "loading"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100)), engine = server.topic("engine");
    if (text_of(engine, "state") == "ready") std::printf("ready: %s\n", model_of(engine).c_str());
    const std::string why = text_of(engine, "why"), then = text_of(engine, "then");
    std::printf("%s%s%s\n", why.c_str(), why.empty() || then.empty() ? "" : " ", then.c_str());
    return 0;
}

}  // namespace bfuzed::commands
