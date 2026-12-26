#pragma once
// Windows sockets (winsock2) or their POSIX counterparts, under the names the host code uses.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include "platform/win32_shim.hpp"   // BOOL, DWORD

using SOCKET = int;
using u_short = unsigned short;
using WSAPOLLFD = pollfd;
constexpr SOCKET INVALID_SOCKET = -1;
constexpr int SOCKET_ERROR = -1;
constexpr int SD_BOTH = SHUT_RDWR;
constexpr int WSAEWOULDBLOCK = EWOULDBLOCK;
struct WSADATA { int unused = 0; };
constexpr unsigned short MAKEWORD(unsigned a, unsigned b) { return static_cast<unsigned short>(a | (b << 8)); }
// There is no start-up call on POSIX; the one thing a socket user needs once is that a write to a closed peer returns an error instead of killing the process.
inline int WSAStartup(unsigned short, WSADATA*) { std::signal(SIGPIPE, SIG_IGN); return 0; }
inline int WSAPoll(WSAPOLLFD* fds, unsigned long n, int ms) { return ::poll(fds, static_cast<nfds_t>(n), ms); }
inline int WSAGetLastError() { return errno; }
// shutdown first: a thread blocked in accept() / recv() on this socket wakes up (close alone does not wake it on Linux)
inline int closesocket(SOCKET s) { ::shutdown(s, SHUT_RDWR); return ::close(s); }
#endif

namespace bfuzed {
// How long a read, or a write, of a socket may wait, in milliseconds (0: for ever).
inline void set_timeout_ms(SOCKET s, int which, int ms) {
#ifdef _WIN32
    DWORD to = static_cast<DWORD>(ms);
    setsockopt(s, SOL_SOCKET, which, reinterpret_cast<const char*>(&to), sizeof(to));
#else
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    setsockopt(s, SOL_SOCKET, which, &tv, sizeof(tv));
#endif
}
inline void set_recv_timeout_ms(SOCKET s, int ms) { set_timeout_ms(s, SO_RCVTIMEO, ms); }
inline void set_send_timeout_ms(SOCKET s, int ms) { set_timeout_ms(s, SO_SNDTIMEO, ms); }
// Ends a connection from another thread: whoever waits in recv() or send() for it returns at once. The socket itself stays with its owner, who closes it.
inline void end_connection(SOCKET s) {
    ::shutdown(s, SD_BOTH);
#ifdef _WIN32
    ::CancelIoEx(reinterpret_cast<HANDLE>(s), nullptr);       // (here shutdown() wakes nobody)
#endif
}
}  // namespace bfuzed
