#include "link.hpp"

#include <ws2tcpip.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <utility>

namespace bfuzed::studio {
namespace {
constexpr ULONGLONG kLongest_ms = 30000;                      // a call; a stream may be silent for ever

void start_sockets() {
    static const bool once = [] { WSADATA w; return WSAStartup(MAKEWORD(2, 2), &w) == 0; }();
    (void)once;
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// The value of a line in the head of an answer, in lower case; "" when it is not there.
std::string head_line(const std::string& head, const std::string& name) {
    const std::string all = lower(head);
    const size_t at = all.find("\r\n" + name + ":");
    if (at == std::string::npos) return "";
    const size_t from = all.find_first_not_of(" \t", at + name.size() + 3);
    return from == std::string::npos ? "" : all.substr(from, all.find("\r\n", from) - from);
}

}  // namespace

struct Link::Conn {
    SOCKET s = INVALID_SOCKET;
    bool there = false;                                       // it is connected
    std::string out, in, body;
    bool head = false, chunked = false, stream = false, spoken = false;
    int status = 0;
    long long length = -1;                                    // of the body; -1: it goes on until the connection ends
    ULONGLONG since = GetTickCount64();
    Done done;
    Event each;
    std::function<void()> lost;
};

Link::Link(HWND window) : window_(window) {}
Link::~Link() { close_all(); }

void Link::to(int port, std::string cookie) {
    close_all();
    port_ = port;
    cookie_ = std::move(cookie);
}

void Link::close_all() {
    stream_ = stream_before_ = INVALID_SOCKET;
    for (auto& [s, c] : open_) WSAAsyncSelect(s, window_, 0, 0), closesocket(s);
    open_.clear();
}

Link::Conn* Link::open(std::string request) {
    start_sockets();
    const SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return nullptr;
    BOOL yes = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof(yes));
    SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<u_short>(port_));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (WSAAsyncSelect(s, window_, kSocket, FD_CONNECT | FD_READ | FD_WRITE | FD_CLOSE) != 0 || (connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) != 0 && WSAGetLastError() != WSAEWOULDBLOCK)) {
        closesocket(s);
        return nullptr;
    }
    auto c = std::make_unique<Conn>();
    c->s = s;
    c->out = std::move(request);
    return (open_[s] = std::move(c)).get();
}

void Link::ask(const char* method, const std::string& path, const std::string& json, Done done) {
    const bool post = *method == 'P';
    std::string r = std::string(method) + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port_) + "\r\nUser-Agent: BFuzed Studio\r\nConnection: close\r\n";
    if (!cookie_.empty()) r += "Cookie: " + cookie_ + "\r\n";
    if (post) r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(json.size()) + "\r\n";
    Conn* const c = port_ ? open(r + "\r\n" + json) : nullptr;
    if (!c) {
        if (done) done({});
        return;
    }
    c->done = std::move(done);
    SetTimer(window_, kCallTooLong, static_cast<UINT>(kLongest_ms), nullptr);
}

void Link::listen(const std::string& path, Event each, std::function<void()> lost) {
    std::string r = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port_) + "\r\nUser-Agent: BFuzed Studio\r\nAccept: text/event-stream\r\n";
    if (!cookie_.empty()) r += "Cookie: " + cookie_ + "\r\n";
    Conn* const c = port_ ? open(r + "\r\n") : nullptr;
    if (!c) {
        lost();
        return;
    }
    c->stream = true;
    c->each = std::move(each);
    c->lost = std::move(lost);
    if (stream_before_ != INVALID_SOCKET) end(stream_, true);                                         // changed again before the last change was through
    else stream_before_ = stream_;
    stream_ = c->s;
}

void Link::stop_listening() {
    end(std::exchange(stream_before_, INVALID_SOCKET), true);
    end(std::exchange(stream_, INVALID_SOCKET), true);
}

void Link::on_socket(SOCKET s, LPARAM what) {
    const auto it = open_.find(s);
    if (it == open_.end()) return;
    Conn& c = *it->second;
    // The system gives the number of a closed socket to the next one, and words about the one before may still be on their way: until this one is connected nothing else can be about it.
    if (WSAGETSELECTEVENT(what) == FD_CONNECT) c.there = true;
    else if (!c.there) return;
    if (WSAGETSELECTERROR(what) && WSAGETSELECTEVENT(what) != FD_CLOSE) return end(s, false);
    switch (WSAGETSELECTEVENT(what)) {
        case FD_CONNECT:
        case FD_WRITE:
            while (!c.out.empty()) {
                const int n = send(s, c.out.data(), static_cast<int>(std::min<size_t>(c.out.size(), 1 << 16)), 0);
                if (n <= 0) return WSAGetLastError() == WSAEWOULDBLOCK || WSAGetLastError() == WSAENOTCONN ? void() : end(s, false);
                c.out.erase(0, static_cast<size_t>(n));
            }
            return;
        case FD_READ:
        case FD_CLOSE: {
            char piece[16384];
            int n = 0;
            const bool over = WSAGETSELECTEVENT(what) == FD_CLOSE;
            while ((n = recv(s, piece, sizeof(piece), 0)) > 0) {
                c.in.append(piece, static_cast<size_t>(n));
                if (!over) break;                             // the system tells of the rest by itself
            }
            return take(c, over);
        }
        default: return;
    }
}

void Link::take(Conn& c, bool over) {
    const SOCKET s = c.s;
    if (!c.head) {
        const size_t end_of_head = c.in.find("\r\n\r\n");
        if (end_of_head == std::string::npos) return over ? end(s, false) : void();
        const std::string head = c.in.substr(0, end_of_head + 2);
        c.in.erase(0, end_of_head + 4);
        c.head = true;
        c.status = head.size() > 12 ? std::atoi(head.c_str() + 9) : 0;
        c.chunked = head_line(head, "transfer-encoding").find("chunked") != std::string::npos;
        if (const std::string n = head_line(head, "content-length"); !n.empty()) c.length = std::atoll(n.c_str());
        if (c.stream && c.status != 200) c.stream = false;    // it is no stream: the words of the refusal come, then the end
    }
    if (c.chunked) {
        for (size_t eol; (eol = c.in.find("\r\n")) != std::string::npos;) {
            const size_t size = std::strtoull(c.in.c_str(), nullptr, 16);
            if (c.in.size() < eol + 4 + size) break;
            c.body.append(c.in, eol + 2, size);
            c.in.erase(0, eol + 4 + size);
            if (size == 0) over = true;
        }
    } else {
        c.body += std::exchange(c.in, {});
    }
    if (c.stream) {
        words(c);                                             // whoever hears it may open another stream, or end this one
        if (over && open_.contains(s)) end(s, true);
        return;
    }
    if (over || (c.length >= 0 && c.body.size() >= static_cast<size_t>(c.length))) end(s, true);
}

void Link::words(Conn& c) {
    const SOCKET s = c.s;
    for (size_t stop; open_.contains(s) && (stop = c.body.find("\n\n")) != std::string::npos;) {
        const std::string block = c.body.substr(0, stop);
        c.body.erase(0, stop + 2);
        std::string name = "message", data;
        for (size_t from = 0; from < block.size();) {
            const size_t eol = std::min(block.find('\n', from), block.size());
            std::string line = block.substr(from, eol - from);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("event:", 0) == 0) name = line.substr(line.find_first_not_of(' ', 6) == std::string::npos ? 6 : line.find_first_not_of(' ', 6));
            if (line.rfind("data:", 0) == 0) data += (data.empty() ? "" : "\n") + line.substr(line.size() > 5 && line[5] == ' ' ? 6 : 5);
            from = eol + 1;
        }
        if (!c.spoken) {
            c.spoken = true;
            if (s == stream_) end(std::exchange(stream_before_, INVALID_SOCKET), true);
        }
        if (!data.empty() && s == stream_) {
            const Event each = c.each;                        // `c` may be gone when it comes back
            each(name, data);
        }
    }
}

void Link::end(SOCKET s, bool answered) {
    const auto it = open_.find(s);
    if (it == open_.end()) return;
    const std::unique_ptr<Conn> c = std::move(it->second);
    open_.erase(it);
    WSAAsyncSelect(s, window_, 0, 0);
    closesocket(s);
    const bool was_stream = s == stream_;
    if (was_stream) stream_ = INVALID_SOCKET;
    if (s == stream_before_) stream_before_ = INVALID_SOCKET;
    if (std::none_of(open_.begin(), open_.end(), [](const auto& o) { return bool(o.second->done); })) KillTimer(window_, kCallTooLong);
    if (c->done) c->done(answered && c->status ? Answer{c->status, std::move(c->body)} : Answer{});
    if (c->lost && was_stream) c->lost();
}

void Link::on_too_long() {
    const ULONGLONG now = GetTickCount64();
    std::vector<SOCKET> late;
    for (const auto& [s, c] : open_)
        if (c->done && now - c->since >= kLongest_ms - 100) late.push_back(s);
    KillTimer(window_, kCallTooLong);
    for (const SOCKET s : late) end(s, false);
    if (std::any_of(open_.begin(), open_.end(), [](const auto& o) { return bool(o.second->done); })) SetTimer(window_, kCallTooLong, static_cast<UINT>(kLongest_ms), nullptr);
}

}  // namespace bfuzed::studio
