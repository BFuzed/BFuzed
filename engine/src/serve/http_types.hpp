#pragma once
// HTTP request and connection abstractions: the API layer never sees a socket.
#include <cstdint>
#include <functional>
#include <map>
#include <string>

namespace bfuzed {
struct HttpRequest {
    std::string method;                              // upper case
    std::string target;                              // as received
    std::string path;                                // target without the query
    std::string query;
    std::map<std::string, std::string> headers;      // lower-case names
    std::string body;
    bool unread = false;                             // there was a body, and it was not read, because whoever sends it is not let in,
    uint64_t too_long = 0, most = 0;                 // or because it has so many bytes and no more than `most` are taken here
    std::string peer;                                // socket peer address of the connection ("" = unknown)
    int peer_port = 0;
    int door = 0;                                    // which of the server's doors it came in by (HttpServer::open)
    std::string header(const std::string& name) const {
        auto it = headers.find(name);
        return it == headers.end() ? std::string() : it->second;
    }
};

class Conn {
public:
    virtual ~Conn() = default;
    virtual bool send(const char* data, size_t n) = 0;
    bool send(const std::string& s) { return send(s.data(), s.size()); }
    // True when the peer has closed its side (polled while a request waits for the engine).
    virtual bool peer_closed() = 0;
    // `gone` is called, once and on another thread, as soon as the peer has closed its side: it has to be quick. Empty: not any more, and it is not running when this returns.
    virtual void on_gone(std::function<void()> gone) { (void)gone; }
    virtual intptr_t socket() const { return -1; }  // of the system, for whoever waits for several at once; -1: there is none
};

}  // namespace bfuzed
