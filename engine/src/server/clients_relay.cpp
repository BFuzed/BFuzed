#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/net.hpp"

#include "server/clients_relay.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <memory>

#include "serve/relay.hpp"
#include "serve/request_handler.hpp"

namespace bfuzed {
namespace {
constexpr size_t kTogether = 32 * 1024;                       // a request up to this size goes out in one piece
constexpr size_t kPiece = 64 * 1024;
constexpr size_t kLongestHead = 64 * 1024;

SOCKET socket_of(uintptr_t s) { return static_cast<SOCKET>(s); }

// Header lines that are for this server and not for its engine, or that are said anew.
bool stays_here(const std::string& name) {
    for (const char* const own : {"host", "connection", "content-length", "transfer-encoding", "expect", "keep-alive", "upgrade", "te", "trailer", "proxy-connection", "authorization", "x-api-key", "api-key", "cookie"})
        if (name == own) return true;
    return name.compare(0, 9, "x-bfuzed-") == 0;
}

// The value of a header line of the engine's answer, in lower case; empty: there is none.
std::string header_of(std::string_view head, std::string_view name) {
    for (size_t at = head.find("\r\n"); at != std::string_view::npos; at = head.find("\r\n", at + 2)) {
        const std::string_view line = head.substr(at + 2, head.find("\r\n", at + 2) - at - 2);
        if (line.size() <= name.size() || line[name.size()] != ':') continue;
        if (!std::equal(name.begin(), name.end(), line.begin(), [](char a, char b) { return a == static_cast<char>(std::tolower(static_cast<unsigned char>(b))); })) continue;
        std::string v(line.substr(name.size() + 1));
        v.erase(0, std::min(v.find_first_not_of(' '), v.size()));
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return v;
    }
    return {};
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The connections
// ---------------------------------------------------------------------------------------------------------------------

uintptr_t EngineLink::take() {
    for (;;) {
        uintptr_t s = kNone;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (ready_.empty()) break;
            s = ready_.back();
            ready_.pop_back();
        }
        WSAPOLLFD p{};
        p.fd = socket_of(s), p.events = POLLRDNORM;
        if (WSAPoll(&p, 1, 0) == 0) return s;                 // silent, as it should be; else the engine has closed it
        closesocket(socket_of(s));
    }
    return connect_to_engine(port_);
}

void EngineLink::prepare() {
    for (;;) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (closed_ || ready_.size() + coming_ >= kReady) return;
            ++coming_;
        }
        const uintptr_t s = connect_to_engine(port_);
        const std::lock_guard<std::mutex> lock(mu_);
        --coming_;
        if (s == kNone) return;
        if (closed_) return void(closesocket(socket_of(s)));
        ready_.push_back(s);
    }
}

void EngineLink::close() {
    const std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    for (const uintptr_t s : ready_) closesocket(socket_of(s));
    ready_.clear();
}

// ---------------------------------------------------------------------------------------------------------------------
// The end of a stream
// ---------------------------------------------------------------------------------------------------------------------

void StreamEnd::pass(std::string_view piece) {
    static constexpr std::string_view kLast[] = {"data: [DONE]", "event: message_stop", "event: response.completed", "event: response.incomplete", "event: response.failed", "event: error", "data: {\"error\":"};
    static constexpr size_t kLongest = 32;                    // no beginning above is longer
    while (!over_) {
        const size_t end = piece.find('\n');
        if (line_.size() < kLongest) line_.append(piece.substr(0, std::min(end, kLongest - line_.size())));
        if (end == std::string_view::npos) return;
        for (const std::string_view last : kLast) over_ = over_ || line_.compare(0, last.size(), last) == 0;
        line_.clear();
        piece.remove_prefix(end + 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// One request
// ---------------------------------------------------------------------------------------------------------------------

void Relay::hold(uintptr_t s) {
    const std::lock_guard<std::mutex> lock(mu_);
    engine_ = s;
}

void Relay::left() {
    const std::lock_guard<std::mutex> lock(mu_);
    left_ = true;
    if (engine_ != EngineLink::kNone) end_connection(socket_of(engine_));
}

void Relay::cut() {
    const std::lock_guard<std::mutex> lock(mu_);
    cut_ = true;
    if (engine_ != EngineLink::kNone) end_connection(socket_of(engine_));
    if (const intptr_t s = client_.socket(); sends_ && s != -1) end_connection(static_cast<SOCKET>(s));
}

bool Relay::was_cut() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return cut_;
}

bool Relay::to_client(std::string_view piece) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (cut_) return true;                                // the engine's side ends in a moment, and then the client is told
        sends_ = true;
    }
    const bool there = client_.send(piece.data(), piece.size());
    const std::lock_guard<std::mutex> lock(mu_);
    sends_ = false;
    return there;
}

bool Relay::ask(EngineLink& link, const Way& way, uintptr_t& s) {
    std::string head = req_.method + " " + way.target + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(link.port()) + "\r\nConnection: close\r\nAuthorization: Bearer " + link.key() + "\r\n";
    head += std::string(kPeerHeader) + ": " + (way.local ? req_.peer : "elsewhere") + "\r\n" + kHostHeader + ": " + req_.header("host") + "\r\n";
    if (way.number) head += std::string(kNumberHeader) + ": " + std::to_string(way.number) + "\r\n";
    head += way.to_engine;
    for (const auto& [name, value] : req_.headers)
        if (!stays_here(name)) head += name + ": " + value + "\r\n";
    head += "Content-Length: " + std::to_string(req_.body.size()) + "\r\n\r\n";
    const bool together = head.size() + req_.body.size() <= kTogether;
    if (together) head += req_.body;
    s = link.take();
    if (s == EngineLink::kNone) return false;
    hold(s);
    return send_all_to_engine(s, head.data(), head.size()) && (together || send_all_to_engine(s, req_.body.data(), req_.body.size()));
}

Relay::End Relay::run(EngineLink& link, const Way& way) {
    struct Connection {
        Relay& relay;
        uintptr_t s = EngineLink::kNone;
        ~Connection() {
            relay.hold(EngineLink::kNone);
            if (s != EngineLink::kNone) closesocket(socket_of(s));
        }
    } to{*this};
    status_ = 0, stream_ = false, id_.clear(), error_.clear();
    const bool asked = ask(link, way, to.s);
    if (asked && on_its_way) on_its_way();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (left_) return End::Gone;
        if (cut_) return End::Nothing;                        // while the engine was being asked: there was no connection yet that could have been ended
    }
    if (!asked) return End::Nothing;

    const std::unique_ptr<char[]> piece(new char[kPiece]);
    std::string head;                                         // the answer's, until it is whole
    StreamEnd end;
    bool whole_head = false;
    unsigned long long length = 0, got = 0;                   // of the body, when the engine has said how long it is
    bool has_length = false;
    const auto body = [&](const char* p, size_t n) {          // false: the client has gone
        got += n;
        if (way.begun && !stream_) return error_.append(p, n), true;
        if (stream_) end.pass({p, n});
        return n == 0 || to_client({p, n});
    };
    for (;;) {
        const int n = recv(socket_of(to.s), piece.get(), static_cast<int>(kPiece), 0);
        if (n <= 0) break;
        if (whole_head) {
            if (!body(piece.get(), static_cast<size_t>(n))) return End::Gone;
            continue;
        }
        head.append(piece.get(), static_cast<size_t>(n));
        const size_t blank = head.find("\r\n\r\n");
        if (blank == std::string::npos) {
            if (head.size() > kLongestHead) break;
            continue;
        }
        whole_head = true;
        if (begins) begins();
        status_ = head.size() > 12 ? std::atoi(head.c_str() + 9) : 0;
        stream_ = status_ == 200 && header_of(std::string_view(head).substr(0, blank), "content-type").find("text/event-stream") != std::string::npos;
        const std::string said = header_of(std::string_view(head).substr(0, blank), "content-length");
        has_length = !said.empty(), length = std::strtoull(said.c_str(), nullptr, 10);
        id_ = header_of(std::string_view(head).substr(0, blank), "x-request-id");
        const std::string rest = head.substr(blank + 4);
        if (way.begun) {
            if (!body(rest.data(), rest.size())) return End::Gone;
            continue;
        }
        got += rest.size();
        if (stream_) end.pass(rest);
        if (!to_client(head.substr(0, blank + 2) + way.to_client + "\r\n" + rest)) return End::Gone;
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (left_) return End::Gone;
    }
    if (!whole_head) return End::Nothing;
    if (stream_) return end.over() ? End::Whole : End::CutOff;
    if (has_length && got < length) return way.begun ? End::Nothing : End::CutOff;
    return way.begun ? End::Refused : End::Whole;
}

}  // namespace bfuzed
