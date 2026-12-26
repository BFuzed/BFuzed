#include "server/streams.hpp"

#include <algorithm>
#include <cstdlib>

namespace bfuzed {
namespace {
constexpr double kSign = 25.0;                                // a sign of life for other devices: networks forget a connection that is silent. This computer needs none
constexpr double kFresh = 1.5;                                // so long a script waits for topics that are made only when somebody wants them

std::vector<std::string> parts_of(const std::string& s, char between) {
    std::vector<std::string> v;
    for (size_t at = 0; at < s.size();) {
        const size_t end = std::min(s.find(between, at), s.size());
        if (end > at) v.push_back(s.substr(at, end - at));
        at = end + 1;
    }
    return v;
}

}  // namespace

std::vector<Route> Streams::routes() {
    return {{"GET", "/v1/events", Right::See, [this](Asked& a) { stream(a); }}, {"GET", "/v1/monitor", Right::See, [this](Asked& a) { once(a); }}};
}

Board::Reading Streams::reading(const Asked& a, std::vector<std::string>& refused) const {
    Board::Reading r;
    r.manages = a.who.manages;
    r.door = a.req.door;
    r.local = a.who.local;
    const std::string asked = a.param("topics");
    for (const std::string& name : parts_of(asked.empty() ? "server,engine,work,memory" : asked, ',')) {
        const TopicKind* kind = Board::kind(name);
        if (!kind || (kind->manage && !a.who.manages)) refused.push_back(name);
        else if (std::find(r.topics.begin(), r.topics.end(), name) == r.topics.end()) r.topics.push_back(name);
    }
    if (a.param("run") == board_.run())
        for (const std::string& one : parts_of(a.param("have"), ','))
            if (const size_t cut = one.rfind(':'); cut != std::string::npos) r.have[one.substr(0, cut)] = std::strtoull(one.c_str() + cut + 1, nullptr, 10);
    r.own["server"] = own_(a);
    return r;
}

void Streams::stream(Asked& a) {
    a.answered = true;
    std::vector<std::string> refused;
    Board::Reader reader(board_, reading(a, refused));
    a.conn.on_gone([&reader] { reader.leave(); });
    const JsonObject hello = JsonObject()("run", board_.run())("files", text_or_null(files_))("now", wall_now())("may", a.who.manages ? "manage" : "use")("refused", refused);
    std::string out = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\n" + a.cors + "Connection: close\r\n\r\nevent: hello\ndata: " + hello.str() + "\n\n";
    out += reader.news();
    for (const std::string& name : reader.topics())           // what nobody makes is said to be so, or the reader would wait for it
        if (!board_.made(name)) out += "event: " + name + "\ndata: {\"n\":0,\"all\":null}\n\n";
    while (a.conn.send(out)) {
        const Board::Woken why = reader.wait(a.who.local ? 0.0 : kSign);
        if (why == Board::Woken::Over) {
            if (const std::optional<Board::Farewell> bye = reader.farewell()) {
                // the same address with another port: whatever name this reader knows the computer by
                std::string host = a.req.header("host");
                if (const size_t colon = host.rfind(':'); colon != std::string::npos && host.find(']', colon) == std::string::npos) host.erase(colon);
                a.conn.send("event: bye\ndata: " + JsonObject()("why", bye->why)("to", text_or_null(bye->port && !host.empty() ? "http://" + host + ":" + std::to_string(bye->port) : "")).str() + "\n\n");
            }
            break;
        }
        out = why == Board::Woken::Time ? ":\n\n" : reader.news();
    }
    a.conn.on_gone({});                                       // before the reader goes
}

void Streams::once(Asked& a) {
    std::vector<std::string> refused;
    Board::Reader reader(board_, reading(a, refused));
    for (const double until = rule_now() + kFresh; !reader.complete() && rule_now() < until;) {
        reader.news();                                        // these have come: wait for the others
        if (!reader.complete() && reader.wait(std::max(0.01, until - rule_now())) == Board::Woken::Over) break;
    }
    JsonObject topics;
    const std::string own = own_(a);
    for (const std::string& name : reader.topics()) {
        const std::string json = reader.whole(name);
        if (json.empty()) continue;
        topics(name, Raw{name == "server" && json.size() > 2 ? "{" + own + "," + json.substr(1) : json});
    }
    a.reply(JsonObject()("run", board_.run())("now", wall_now())("refused", refused)("topics", topics));
}

}  // namespace bfuzed
