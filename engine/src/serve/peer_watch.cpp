#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/net.hpp"

#include "serve/peer_watch.hpp"

#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace bfuzed::peer_watch {
namespace {
struct Watched {
    std::function<void()> gone;
    uint64_t number = 0;                                      // the system gives a closed socket's number to the next one
    bool talks = false;                                       // it has sent more than its request, which nobody reads: from then on only its end counts
};

struct Watch {
    std::mutex mu;
    std::condition_variable through;
    std::map<uintptr_t, Watched> list;
    uint64_t last = 0, telling = 0;
    std::thread::id teller;
    SOCKET bell = INVALID_SOCKET;                             // a datagram to itself ends the wait
    bool runs = false;

    void ring() const { ::send(bell, "", 1, 0); }

    bool begin() {                                            // under the lock
        if (runs) return true;
        WSADATA wsa{};
        WSAStartup(MAKEWORD(2, 2), &wsa);
        bell = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t n = sizeof(a);
        if (bell == INVALID_SOCKET || ::bind(bell, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::getsockname(bell, reinterpret_cast<sockaddr*>(&a), &n) != 0 ||
            ::connect(bell, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0)
            return false;
        runs = true;
        teller = std::thread::id();
        std::thread t([this] { run(); });
        teller = t.get_id();
        t.detach();
        return true;
    }

    void run() {
        std::vector<WSAPOLLFD> fds;
        std::vector<std::pair<uintptr_t, uint64_t>> who;
        for (;;) {
            fds.assign(1, {bell, POLLRDNORM, 0});
            who.assign(1, {0, 0});
            {
                const std::lock_guard<std::mutex> lock(mu);
                for (const auto& [s, w] : list) {
                    fds.push_back({static_cast<SOCKET>(s), static_cast<short>(w.talks ? 0 : POLLRDNORM), 0});
                    who.emplace_back(s, w.number);
                }
            }
            if (WSAPoll(fds.data(), static_cast<unsigned long>(fds.size()), -1) <= 0) continue;
            if (fds[0].revents) {
                char b[64];
                ::recv(bell, b, sizeof(b), 0);
            }
            for (size_t i = 1; i < fds.size(); ++i) {
                if (!fds[i].revents) continue;
                std::unique_lock<std::mutex> lock(mu);
                const auto at = list.find(who[i].first);
                if (at == list.end() || at->second.number != who[i].second) continue;
                bool over = (fds[i].revents & (POLLHUP | POLLERR | POLLNVAL)) != 0;
                if (!over) {
                    char b;
                    const int k = ::recv(fds[i].fd, &b, 1, MSG_PEEK);
                    over = k == 0 || (k < 0 && WSAGetLastError() != WSAEWOULDBLOCK);
                    at->second.talks = k > 0;
                }
                if (!over) continue;
                const std::function<void()> gone = std::move(at->second.gone);
                telling = at->second.number;
                list.erase(at);
                lock.unlock();
                gone();
                lock.lock();
                telling = 0;
                through.notify_all();
            }
        }
    }
};

Watch& the() {
    static Watch* const w = new Watch;                        // its thread lives as long as the process
    return *w;
}

}  // namespace

void add(uintptr_t socket, std::function<void()> gone) {
    Watch& w = the();
    const std::lock_guard<std::mutex> lock(w.mu);
    if (!w.begin()) return;                                   // no datagrams on this computer: the end is noticed at the next word to it
    w.list[socket] = {std::move(gone), ++w.last, false};
    w.ring();
}

void remove(uintptr_t socket) {
    Watch& w = the();
    std::unique_lock<std::mutex> lock(w.mu);
    if (!w.runs) return;
    if (const auto at = w.list.find(socket); at != w.list.end()) {
        w.list.erase(at);
        w.ring();                                             // before the socket is closed under the wait
        return;
    }
    if (std::this_thread::get_id() != w.teller) w.through.wait(lock, [&] { return w.telling == 0; });
}

}  // namespace bfuzed::peer_watch
