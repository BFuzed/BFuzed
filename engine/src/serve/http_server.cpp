#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/net.hpp"

#include "serve/http_server.hpp"
#include "serve/http_headers.hpp"
#include "serve/peer_watch.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

namespace bfuzed {
namespace {
using Clock = std::chrono::steady_clock;

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kShortBody = 64 * 1024;                      // so much is read of anybody
constexpr int kReadTimeoutMs = 30000;
constexpr std::chrono::seconds kHeadersIn(30);                // from the first byte to the last header
constexpr std::chrono::seconds kLetsFinish(10);
constexpr char kTls = 0x16;                                   // the first byte of whoever speaks https
constexpr int kSendTimeoutMs = 30000;                         // a client that takes not even one piece of its answer in this time is gone
constexpr size_t kPiece = 64 * 1024;
constexpr size_t kMaxChunkLine = 4096;                        // the size of a chunk and what may stand behind it

class SocketConn : public Conn {
public:
    explicit SocketConn(SOCKET s) : s_(s) {}
    ~SocketConn() override { if (watched_) peer_watch::remove(static_cast<uintptr_t>(s_)); }
    using Conn::send;
    bool send(const char* data, size_t n) override {
        size_t sent = 0;
        while (sent < n) {
            const int k = ::send(s_, data + sent, static_cast<int>(std::min(n - sent, kPiece)), 0);
            if (k <= 0) { closed_ = true; return false; }
            sent += static_cast<size_t>(k);
        }
        return true;
    }
    bool peer_closed() override {
        if (closed_) return true;
        WSAPOLLFD fd{};
        fd.fd = s_;
        fd.events = POLLRDNORM;
        if (WSAPoll(&fd, 1, 0) <= 0) return false;
        if (fd.revents & (POLLHUP | POLLERR)) { closed_ = true; return true; }
        char b;
        const int k = recv(s_, &b, 1, MSG_PEEK);
        if (k == 0 || (k < 0 && WSAGetLastError() != WSAEWOULDBLOCK)) closed_ = true;
        return closed_;
    }
    intptr_t socket() const override { return static_cast<intptr_t>(s_); }
    void on_gone(std::function<void()> gone) override {
        if (watched_) peer_watch::remove(static_cast<uintptr_t>(s_));
        watched_ = static_cast<bool>(gone);
        if (watched_) peer_watch::add(static_cast<uintptr_t>(s_), std::move(gone));
    }
private:
    SOCKET s_;
    bool closed_ = false, watched_ = false;
};

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

void send_simple(SOCKET s, int code, const char* text, const std::string& msg) {
    const std::string body = "{\"error\":{\"message\":\"" + msg + "\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}";
    const std::string r = "HTTP/1.1 " + std::to_string(code) + " " + text + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                          "\r\nConnection: close\r\n\r\n" + body;
    SocketConn c(s);
    c.send(r);
}

// The connection's peer address as text (IPv4 or IPv6) and its port; "" when it cannot be read. An IPv4 address that came in by an IPv6 socket is one all the same.
std::string peer_text(SOCKET s, int& port) {
    sockaddr_storage ss{};
    socklen_t len = static_cast<socklen_t>(sizeof(ss));
    if (getpeername(s, reinterpret_cast<sockaddr*>(&ss), &len) != 0) return std::string();
    char buf[INET6_ADDRSTRLEN] = {};
    if (ss.ss_family == AF_INET) {
        const auto* a = reinterpret_cast<const sockaddr_in*>(&ss);
        port = ntohs(a->sin_port);
        if (!inet_ntop(AF_INET, &a->sin_addr, buf, sizeof(buf))) return std::string();
    } else if (ss.ss_family == AF_INET6) {
        const auto* a = reinterpret_cast<const sockaddr_in6*>(&ss);
        port = ntohs(a->sin6_port);
        if (!inet_ntop(AF_INET6, &a->sin6_addr, buf, sizeof(buf))) return std::string();
        if (std::strncmp(buf, "::ffff:", 7) == 0 && std::strchr(buf, '.')) return buf + 7;
    } else {
        return std::string();
    }
    return buf;
}

bool from_here(const sockaddr_storage& a) {
    if (a.ss_family == AF_INET) return (ntohl(reinterpret_cast<const sockaddr_in*>(&a)->sin_addr.s_addr) >> 24) == 127;
    if (a.ss_family != AF_INET6) return false;
    const auto* const b = reinterpret_cast<const uint8_t*>(&reinterpret_cast<const sockaddr_in6*>(&a)->sin6_addr);
    static constexpr uint8_t kV4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    return IN6_IS_ADDR_LOOPBACK(&reinterpret_cast<const sockaddr_in6*>(&a)->sin6_addr) || (std::memcmp(b, kV4, sizeof(kV4)) == 0 && b[12] == 127);
}

// The answer was given before everything had been read. If the connection were closed now it would break under a client that is still sending, and it would never read the answer: the rest is taken and forgotten.
void let_finish(SOCKET s) {
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
    set_recv_timeout_ms(s, 2000);
    char tmp[16384];
    for (const auto until = Clock::now() + kLetsFinish; Clock::now() < until && recv(s, tmp, sizeof(tmp), 0) > 0;) {}
}

// Reads exactly what the request needs. 0 = ok, otherwise an HTTP status to answer (or -1: just close). `left`: not everything that is sent was read.
int read_request(SOCKET s, size_t max_body, const std::function<size_t(const HttpRequest&)>& most_body, HttpRequest& req, bool& left) {
    std::string buf;
    char tmp[16384];
    size_t header_end = std::string::npos;
    const auto until = Clock::now() + kHeadersIn;
    while (header_end == std::string::npos) {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0 || Clock::now() > until) return -1;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (header_end == std::string::npos && buf.size() > kMaxHeaderBytes) return 431;
    }
    if (header_end > kMaxHeaderBytes) return 431;
    const std::string head = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);
    size_t line_end = head.find("\r\n");
    const std::string first = head.substr(0, line_end);
    const size_t sp1 = first.find(' '), sp2 = first.rfind(' ');
    if (sp1 == std::string::npos || sp2 == sp1) return 400;
    req.method = first.substr(0, sp1);
    for (char& c : req.method) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    req.target = first.substr(sp1 + 1, sp2 - sp1 - 1);
    if (std::any_of(req.target.begin(), req.target.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7f; })) return 400;
    const size_t q = req.target.find('?');
    req.path = req.target.substr(0, q);
    if (q != std::string::npos) req.query = req.target.substr(q + 1);
    if (line_end != std::string::npos) {
        std::string why;
        const int hc = parse_header_block(head.substr(line_end + 2), req.headers, why);
        if (hc != 0) return hc;
    }
    // What a long body may be depends on who sends it.
    bool asked = false;
    size_t most = std::min(max_body, kShortBody);
    const auto too_long = [&](size_t size) {
        if (size > most && !asked) asked = true, most = most_body ? std::min(max_body, most_body(req)) : max_body;
        return size > most;
    };
    const auto leave = [&](uint64_t size) {                   // the handler tells him, in the form of the API that he speaks
        left = true, req.unread = most == 0;
        if (most) req.too_long = size, req.most = most;
        std::string().swap(req.body);
        return 0;
    };
    const std::string te = lower(req.header("transfer-encoding"));
    size_t content_len = 0;
    const bool chunked = te.find("chunked") != std::string::npos;
    if (!chunked && !req.header("content-length").empty()) {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(req.header("content-length").c_str(), &end, 10);
        if (end == req.header("content-length").c_str()) return 400;
        content_len = static_cast<size_t>(v);
        if (too_long(content_len)) return leave(v);
    }
    if (lower(req.header("expect")) == "100-continue" && (chunked || content_len > rest.size())) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        send(s, cont, static_cast<int>(std::strlen(cont)), 0);
    }
    auto more = [&]() -> bool {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        rest.append(tmp, static_cast<size_t>(n));
        return true;
    };
    if (!chunked) {                                           // straight into its place, which grows as the body comes: the length is only what somebody says
        rest.resize(std::min(rest.size(), content_len));
        req.body = std::move(rest);
        for (size_t have = req.body.size(); have < content_len;) {
            if (have == req.body.size()) req.body.resize(std::min(content_len, std::max(2 * have, kPiece)));
            const int n = recv(s, req.body.data() + have, static_cast<int>(std::min<size_t>(req.body.size() - have, 1u << 30)), 0);
            if (n <= 0) return -1;
            have += static_cast<size_t>(n);
        }
        return 0;
    }
    // chunked request body
    for (size_t pos = 0;;) {
        if (pos > kPiece) rest.erase(0, pos), pos = 0;
        size_t eol;
        while ((eol = rest.find("\r\n", pos)) == std::string::npos) {
            if (rest.size() - pos > kMaxChunkLine) return 400;
            if (!more()) return -1;
        }
        const size_t digits = std::min(rest.find_first_not_of("0123456789abcdefABCDEF", pos), eol) - pos;
        if (digits == 0) return 400;
        if (digits > 15) return left = true, 413;             // more than any number can say
        const size_t size = static_cast<size_t>(std::strtoull(rest.substr(pos, digits).c_str(), nullptr, 16));
        if (size == 0) return 0;
        if (too_long(req.body.size() + size)) return leave(req.body.size() + size);
        pos = eol + 2;
        while (rest.size() < pos + size + 2)
            if (!more()) return -1;
        req.body.append(rest, pos, size);
        pos += size + 2;
    }
}

}  // namespace

bool HttpServer::start(std::string& err) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { err = "Windows does not start its network functions"; return false; }
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) { err = "the system gives no socket"; return false; }
    // One server a port. On Windows SO_REUSEADDR lets a second program listen on the same port, and the clients reach either of them; elsewhere it only means that a port whose old connections have not timed out yet can be taken.
#ifdef _WIN32
    constexpr int kOwn = SO_EXCLUSIVEADDRUSE;
#else
    constexpr int kOwn = SO_REUSEADDR;
#endif
    BOOL one = TRUE;
    setsockopt(ls, SOL_SOCKET, kOwn, reinterpret_cast<const char*>(&one), sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(opt_.port));
    const std::string host = opt_.host == "localhost" ? "127.0.0.1" : opt_.host;
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) { closesocket(ls); err = "--host: '" + opt_.host + "' is not an address of this computer (127.0.0.1 or 0.0.0.0, for example)"; return false; }
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        closesocket(ls);
        err = "port " + std::to_string(opt_.port) + " on " + opt_.host + " is taken, probably by another program. Choose another one with --port.";
        return false;
    }
    if (listen(ls, SOMAXCONN) == SOCKET_ERROR) { closesocket(ls); err = "the system does not let this program listen on the port"; return false; }
    socklen_t len = sizeof(addr);
    getsockname(ls, reinterpret_cast<sockaddr*>(&addr), &len);
    port_ = ntohs(addr.sin_port);
    open({static_cast<uintptr_t>(ls)});
    return true;
}

int HttpServer::open(const std::vector<uintptr_t>& sockets) {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    const std::lock_guard<std::mutex> lock(doors_m_);
    const int number = ++last_door_;
    Door& door = *(doors_[number] = std::make_unique<Door>());
    door.sockets = sockets;
    for (const uintptr_t s : sockets) door.acceptors.emplace_back([this, &door, number, s] { accept_loop(door, number, s); });
    return number;
}

void HttpServer::close(Door& door) {
    door.shut = true;
    for (const uintptr_t s : door.sockets) closesocket(static_cast<SOCKET>(s));
    for (std::thread& t : door.acceptors) t.join();
}

void HttpServer::shut(int number) {
    std::unique_ptr<Door> door;
    {
        const std::lock_guard<std::mutex> lock(doors_m_);
        const auto at = doors_.find(number);
        if (at == doors_.end()) return;
        door = std::move(at->second);
        doors_.erase(at);
    }
    close(*door);
}

size_t HttpServer::connections() const {
    const std::lock_guard<std::mutex> lock(open_m_);
    return open_.size();
}

void HttpServer::stop() {
    if (stop_.exchange(true)) return;
    {
        const std::lock_guard<std::mutex> lock(doors_m_);
        for (auto& [number, door] : doors_) close(*door);
        doors_.clear();
    }
    // The caller has ended the requests that ran: their threads write the last event and go. A connection that has not asked for anything yet is closed under its thread at once (browsers open some in advance), one
    // whose client reads nothing after a while.
    std::unique_lock<std::mutex> lock(open_m_);
    const auto none = [this] { return open_.empty(); };
    for (const unsigned long long s : silent_) end_connection(static_cast<SOCKET>(s));
    if (none_open_.wait_for(lock, std::chrono::seconds(2), none)) return;
    for (const unsigned long long s : open_) end_connection(static_cast<SOCKET>(s));
    none_open_.wait(lock, none);
}

void HttpServer::accept_loop(Door& door, int number, uintptr_t socket) {
    for (;;) {
        sockaddr_storage from{};
        socklen_t length = static_cast<socklen_t>(sizeof(from));
        const SOCKET c = accept(static_cast<SOCKET>(socket), reinterpret_cast<sockaddr*>(&from), &length);
        if (door.shut.load()) {
            if (c != INVALID_SOCKET) closesocket(c);
            return;
        }
        if (c == INVALID_SOCKET) {                            // gone again before it was let in, or the system has no room for one more at this moment
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        bool room = false;
        {
            const std::lock_guard<std::mutex> lock(open_m_);
            room = open_.size() < (from_here(from) ? most_connections : most_connections - most_connections / 4);       // whoever sits here gets in, however many others hold on to theirs
            if (room) open_.insert(static_cast<unsigned long long>(c)), silent_.insert(static_cast<unsigned long long>(c));
        }
        if (!room) {
            send_simple(c, 503, "Service Unavailable", "too many connections");
            closesocket(c);
            continue;
        }
        std::thread([this, c, number] { serve(static_cast<unsigned long long>(c), number); }).detach();
    }
}

void HttpServer::serve(unsigned long long sock, int door) {
    fault::guard_thread();                                    // it reads what others send, nested as deep as they like
    SOCKET s = static_cast<SOCKET>(sock);
    set_recv_timeout_ms(s, kReadTimeoutMs);
    set_send_timeout_ms(s, kSendTimeoutMs);
    BOOL nodelay = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    try {
        HttpRequest req;
        bool left = false;
        req.peer = peer_text(s, req.peer_port);
        req.door = door;
        if (opt_.behind_server) set_recv_timeout_ms(s, 0);        // the server in front keeps some connections ready for the requests to come
        char first = 0;
        const bool speaks = recv(s, &first, 1, MSG_PEEK) > 0;
        {
            const std::lock_guard<std::mutex> lock(open_m_);
            silent_.erase(sock);
        }
        const int rc = !speaks ? -1 : first == kTls ? 400 : read_request(s, opt_.max_body, most_body, req, left);
        if (opt_.behind_server && !req.header(kPeerHeader).empty()) {   // the server has seen the real client
            req.peer = req.header(kPeerHeader);
            if (const auto name = req.headers.find(kHostHeader); name != req.headers.end()) req.headers["host"] = name->second;
        }
        if (rc > 0) {
            const char* text = rc == 413 ? "Payload Too Large" : rc == 431 ? "Request Header Fields Too Large" : "Bad Request";
            send_simple(s, rc, text, rc == 413 ? "request body too large" : first == kTls ? "This server speaks http, not https: its address begins with http://" : "malformed request");
            if (first == kTls && speaks_https) speaks_https(req);
        } else if (rc == 0) {
            set_recv_timeout_ms(s, 0);   // a generation may take long: no read timeout while it runs
            SocketConn conn(s);
            api_.handle(req, conn);
        }
        if (left) let_finish(s);
    } catch (const std::exception& e) {
        const char* const kind = dynamic_cast<const std::bad_alloc*>(&e) ? "no memory" : dynamic_cast<const std::logic_error*>(&e) ? "a fault of the program" : "an error while it ran";
        console::problem("A request failed (%s): %s\n", console::ours(kind), e.what());
        send_simple(s, 500, "Internal Server Error", "internal error");
    }
    shutdown(s, SD_BOTH);
    const std::lock_guard<std::mutex> lock(open_m_);              // stop() returns only when it is free again, and nothing of this object is used after that
    closesocket(s);
    open_.erase(sock);
    silent_.erase(sock);
    if (open_.empty()) none_open_.notify_all();
}

}  // namespace bfuzed
