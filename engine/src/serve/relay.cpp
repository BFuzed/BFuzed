#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/net.hpp"
#ifdef _WIN32
#include <mstcpip.h>
#endif

#include "serve/relay.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "serve/request_handler.hpp"

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

namespace bfuzed {
uintptr_t connect_to_engine(int port) {
    static const bool started = [] {
        WSADATA d;
        return WSAStartup(MAKEWORD(2, 2), &d) == 0;
    }();
    (void)started;
    const SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return kNoConnection;
    const BOOL one = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef _WIN32
    // Where nobody listens Windows asks three times, for two seconds: once is enough within this computer.
    TCP_INITIAL_RTO_PARAMETERS once{};
    once.Rtt = TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS;
    once.MaxSynRetransmissions = TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS;
    DWORD none = 0;
    WSAIoctl(s, SIO_TCP_INITIAL_RTO, &once, sizeof(once), nullptr, 0, &none, nullptr, nullptr);
#endif
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != SOCKET_ERROR) return static_cast<uintptr_t>(s);
    closesocket(s);
    return kNoConnection;
}

bool send_all_to_engine(uintptr_t socket, const char* data, size_t n) {
    while (n > 0) {
        const int sent = send(static_cast<SOCKET>(socket), data, static_cast<int>(std::min<size_t>(n, 1u << 20)), 0);
        if (sent <= 0) return false;
        data += sent;
        n -= static_cast<size_t>(sent);
    }
    return true;
}

bool engine_call(int port, const std::string& key, const std::string& method, const std::string& path, const std::string& body, int timeout_ms, EngineReply& out) {
    using Clock = std::chrono::steady_clock;
    out = EngineReply();
    const uintptr_t to = connect_to_engine(port);
    if (to == kNoConnection) return false;
    const SOCKET s = static_cast<SOCKET>(to);
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n";
    if (!key.empty()) request += "Authorization: Bearer " + key + "\r\n";
    request += std::string(kPeerHeader) + ": 127.0.0.1\r\n";
    if (!body.empty()) request += "Content-Type: application/json\r\n";
    request += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string answer;
    bool whole = false;
    if (send_all_to_engine(to, request.data(), request.size())) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        char piece[16384];
        while (!whole) {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
            WSAPOLLFD p = {};
            p.fd = s;
            p.events = POLLRDNORM;
            if (left <= 0 || WSAPoll(&p, 1, static_cast<int>(left)) <= 0) break;
            const int n = recv(s, piece, sizeof(piece), 0);
            if (n > 0) answer.append(piece, static_cast<size_t>(n));
            else whole = true;                                // it closes the connection behind its answer
        }
    }
    closesocket(s);
    const size_t blank = answer.find("\r\n\r\n");
    if (!whole || blank == std::string::npos || answer.size() < 12) return false;
    out.status = std::atoi(answer.c_str() + 9);
    out.body = answer.substr(blank + 4);
    return out.status > 0;
}

}  // namespace bfuzed
