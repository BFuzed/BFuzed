#include "server/doors.hpp"

#include <cstdlib>
#include <utility>

#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr double kMoving = 30.0;                              // so long the old door stays open for those who have not gone on to the new one

bool only_here(const std::string& host) { return host == "localhost" || host == "::1" || host.compare(0, 4, "127.") == 0; }

std::optional<int> port_in(const Json& data) {
    double port = 0.0;
    return json_number(data.get("port"), port) && port >= 1.0 && port <= 65535.0 && port == static_cast<int>(port) ? std::optional(static_cast<int>(port)) : std::nullopt;
}

}  // namespace

Doors::Doors(HttpServer& http, Board& board, Facts& facts, Notes& notes, Options opt) : http_(http), board_(board), facts_(facts), notes_(notes), opt_(std::move(opt)) {
    if (!opt_.file.empty()) {
        std::string note;
        kept_ = port_in(read_own_json(opt_.file, note)).value_or(kDefaultPort);
        if (!note.empty()) console::warn("%s\n", console::reason(note));
    }
    if (!opt_.port) opt_.port = kept_;
}

int Doors::port() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return port_;
}

std::string Doors::host() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return opt_.host;
}

std::string Doors::address() const {
    const std::lock_guard<std::mutex> lock(mu_);
    const std::string host = only_here(opt_.host) || opt_.host == "0.0.0.0" || opt_.host == "::" ? "127.0.0.1" : opt_.host;
    return "http://" + host + ":" + std::to_string(port_ ? port_ : own_port_);
}

std::optional<int> Doors::next_free(int wanted) const { return next_free_port(wanted > 0 && wanted < 65535 ? wanted : kDefaultPort, host()); }

void Doors::tell() {
    JsonObject o, others;                                     // which program has the port is nobody else's business
    o("address", address()), others("address", address());
    {
        const std::lock_guard<std::mutex> lock(mu_);
        o("port", port_ ? Raw{std::to_string(port_)} : Raw{"null"}), others("port", port_ ? Raw{std::to_string(port_)} : Raw{"null"})("port_problem", nullptr);
        if (trouble_) {
            o("port_problem", JsonObject()("port", trouble_->port)("state", word(trouble_->state))("text", trouble_->text)("by", text_or_null(trouble_->holder ? trouble_->holder->program : ""))
                                          ("using", port_ ? Raw{std::to_string(port_)} : Raw{"null"}));
        } else {
            o("port_problem", nullptr);
        }
    }
    o("port_given", opt_.given ? Raw{JsonObject()("by", opt_.given->by_file ? "file" : "command_line")("port", opt_.given->port)("as", opt_.given->as.empty() ? std::to_string(opt_.given->port) : opt_.given->as).str()} : Raw{"null"});
    facts_.set("port", o, others);
}

void Doors::elsewhere() {
    Note n;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (wanted_ && port_ == wanted_->port) wanted_.reset();
        if (wanted_ && port_) {
            std::string taken = wanted_->text;                // "Port 8816 is used by node.exe."
            if (taken.compare(0, 5, "Port ") == 0) taken.erase(0, 5);
            n.text = "BFuzed uses port " + std::to_string(port_) + ": " + taken + " Clients need the new address.";
        }
    }
    if (n.text.empty()) return notes_.take("port");
    n.rank = Note::Rank::Broken, n.kind = "port_taken", n.can_hide = true;
    n.keys = {{Note::Key::Copy, "Copy base URL", address() + "/v1", ""}, {Note::Key::Go, "Change port", "#api/port", ""}};
    notes_.put("port", n);
}

bool Doors::open(PortLook& why) {
    Listening fresh, own;
    const bool ok = listen_on(*opt_.port, opt_.host, 0.0, fresh, why, opt_.user_data);
    PortLook ignored;
    const bool aside = opt_.own_door && listen_on(0, "127.0.0.1", 0.0, own, ignored);
    if ((ok || aside) && known) known(ok ? fresh.port() : 0, opt_.host, aside ? own.port() : 0);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (ok) port_ = fresh.port(), door_ = http_.open(fresh.release()), trouble_.reset(), wanted_.reset();
        else trouble_ = wanted_ = why;
        if (aside) own_port_ = own.port(), own_door_ = http_.open(own.release());
    }
    tell();
    return ok;
}

bool Doors::open_own() {
    const std::lock_guard<std::mutex> one(moving_);
    int port = 0;
    std::string host;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (own_port_) return true;
        port = port_, host = opt_.host;
    }
    Listening own;
    PortLook ignored;
    if (!listen_on(0, "127.0.0.1", 0.0, own, ignored)) return false;
    if (known) known(port, host, own.port());
    {
        const std::lock_guard<std::mutex> lock(mu_);
        own_port_ = own.port(), own_door_ = http_.open(own.release());
    }
    tell();
    return true;
}

bool Doors::move(int port, const std::string& host, PortLook& why) {
    const std::lock_guard<std::mutex> one(moving_);
    int before = 0, left = 0;
    std::string was;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        before = port_, was = opt_.host, left = door_;
    }
    if (left && port == before && host == was) return true;
    if (old_.joinable()) old_.join();
    Listening fresh;
    if (left && port == before) {                             // the same number for other networks: the system gives it out only once
        http_.shut(left);
        const bool ok = listen_on(port, host, 2.0, fresh, why, opt_.user_data);
        PortLook back;
        if (!ok && !listen_on(before, was, 5.0, fresh, back, opt_.user_data)) console::problem("Port %d cannot be opened again (%s): %s\n", before, word(back.state), back.text.c_str());
        if (fresh.port() && known) known(fresh.port(), ok ? host : was, own_port_);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            port_ = fresh.port(), door_ = port_ ? http_.open(fresh.release()) : 0;
            if (ok) opt_.host = host;
        }
        tell();
        if (!ok) return false;
    } else {
        if (!listen_on(port, host, 0.0, fresh, why, opt_.user_data)) return false;
        if (known) known(fresh.port(), host, own_port_);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            port_ = fresh.port(), door_ = http_.open(fresh.release());
            opt_.host = host, opt_.port = port_;
            trouble_.reset();
        }
        tell();
        if (left) old_ = std::thread([this, left, now = this->port()] {
            board_.let_go([left](const Board::Reading& r) { return r.door == left; }, {"port", now}, kMoving);
            http_.shut(left);
        });
    }
    elsewhere();
    if (left) console::say("listening on port %d%s now\n", this->port(), only_here(host) ? "" : " for this network");                            // (at the start the first line says it)
    if (moved) moved();
    return true;
}

void Doors::stop() {
    if (old_.joinable()) old_.join();
}

// ---------------------------------------------------------------------------------------------------------------------
// The port of the next starts
// ---------------------------------------------------------------------------------------------------------------------

bool Doors::keep(int port, std::string& err) {
    const std::lock_guard<std::mutex> one(keeping_);
    if (opt_.file.empty() || port == kept_) return true;
    if (!write_whole(opt_.file, JsonObject()("version", 1)("port", port).str() + "\n", err)) return false;
    kept_ = port;
    return true;
}

bool Doors::keep_chosen(int port) {
    if (!port || port != this->port()) return false;
    const int before = kept_;
    std::string err;
    if (!keep(port, err)) console::warn("The next start is on port %d again: %s\n", before, console::reason(err));
    return kept_ != before;
}

Json Doors::Part::give() const {
    Json j, port;
    port.type = Json::Num, port.s = std::to_string(d_.kept_);
    j.type = Json::Obj, j.o.emplace_back("port", port);
    return j;
}

BackupPart::Fit Doors::Part::fit(const Json& data, int) const {
    Fit f;
    const std::optional<int> then = data.type == Json::Null ? kDefaultPort : port_in(data);
    if (!then) f.err = "The part \"Port\" cannot be read.";
    else if (*then != d_.kept_) {
        const auto said = [](int port) { return std::to_string(port) + (port == kDefaultPort ? ", the usual one" : ""); };
        f.changes.push_back({"Port", said(d_.kept_), said(*then)});
        f.notes.push_back("The server listens on port " + std::to_string(*then) + " from its next start on.");
    }
    return f;
}

bool Doors::Part::take(const Json& data, int, std::string& err) {
    const std::optional<int> then = data.type == Json::Null ? kDefaultPort : port_in(data);
    if (!then) return err = "The part \"Port\" cannot be read.", false;
    return d_.keep(*then, err);
}

std::vector<Route> Doors::routes() {
    return {
        {"GET", "/v1/port", Right::Manage, [this](Asked& a) {
            const std::string given = a.param("port");
            const int port = given.empty() ? this->port() : std::atoi(given.c_str());
            a.reply(port_json(look_at_port(port, host(), opt_.user_data), next_free(port)));
        }},
        {"POST", "/v1/server/port", Right::Manage, [this](Asked& a) {
            const std::optional<double> port = a.number("port");
            if (!port) return a.refuse(400, "invalid_value", "\"port\" must be a number from 1 to 65535.", "port");
            PortLook why = look_at_port(static_cast<int>(*port), host(), opt_.user_data);
            if (why.state == PortState::Unsafe || !move(static_cast<int>(*port), host(), why)) {             // (one that browsers do not open would take the page away from whoever asks here)
                JsonObject more;
                more("port", Raw{port_json(why, next_free(why.port))});
                return a.refuse(why.state == PortState::Impossible || why.state == PortState::Unsafe || why.state == PortState::NoRight ? 400 : 409, "port_taken", why.text, "port", more);
            }
            std::string err;
            const bool wished = a.flag("keep", false), kept = wished && keep(this->port(), err);
            if (wished && !kept) console::warn("The next start is on port %d again: %s\n", kept_.load(), console::reason(err));
            a.reply(JsonObject()("port", this->port())("address", address())("kept", kept));
        }},
    };
}

}  // namespace bfuzed
