#pragma once
// The HTTP/1.1 front: it listens at one door or several, reads the requests, a thread for each connection, and hands them to the handler. Doors can be opened and shut while requests run.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "serve/api.hpp"
#include "serve/request_handler.hpp"

namespace bfuzed {
class HttpServer {
public:
    HttpServer(RequestHandler& api, const ServerOptions& opt) : api_(api), opt_(opt) {}
    ~HttpServer() { stop(); }
    // Listens where the options say. False with `err` when the address cannot be had.
    bool start(std::string& err);
    // Listens on these sockets, which belong to it from now on. The number of this door: requests carry it (HttpRequest::door).
    int open(const std::vector<uintptr_t>& sockets);
    // Nobody comes in by this door any more when it returns; whoever is in stays.
    void shut(int door);
    size_t connections() const;
    size_t most_connections = 128;                   // what comes beyond them gets a 503; a quarter of them is for this computer alone. These three are set before the first door opens
    // How long a body may be that this one sends, asked when his headers are there and it is not a short one. 0: he will be refused anyway; what he sends is not kept, and the handler gets the request without it
    // (HttpRequest::unread).
    std::function<size_t(const HttpRequest& head)> most_body;
    std::function<void(const HttpRequest& req)> speaks_https;       // told of somebody who does, to a server that speaks http. Nothing but his address is known
    // No new connections, and nobody serves an old one any more when it returns: the threads of the connections use the handler and what it refers to.
    void stop();
    int port() const { return port_; }               // of start()

private:
    struct Door {
        std::atomic<bool> shut{false};
        std::vector<uintptr_t> sockets;
        std::vector<std::thread> acceptors;          // one for each socket
    };
    void accept_loop(Door& door, int number, uintptr_t socket);
    void serve(unsigned long long sock, int door);
    static void close(Door& door);

    RequestHandler& api_;
    ServerOptions opt_;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::mutex doors_m_;
    std::map<int, std::unique_ptr<Door>> doors_;
    int last_door_ = 0;
    mutable std::mutex open_m_;
    std::condition_variable none_open_;
    std::set<unsigned long long> open_;              // the connections that are being served
    std::set<unsigned long long> silent_;            // those of them that have not asked for anything yet
};

}  // namespace bfuzed
