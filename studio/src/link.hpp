#pragma once
// The connection to the server on this computer: one stream that may stand open for days, and short calls.
//
// Plain sockets whose events the system sends to the window (WSAAsyncSelect): no thread waits, nothing is asked by the clock, and while the server says nothing this costs nothing at all.
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "win.hpp"

namespace bfuzed::studio {
class Link {
public:
    struct Answer {
        int status = 0;                                       // of HTTP; 0: nobody has answered
        std::string body;
        bool good() const { return status >= 200 && status < 300; }
    };
    using Done = std::function<void(const Answer&)>;
    using Event = std::function<void(const std::string& name, const std::string& data)>;

    explicit Link(HWND window);
    ~Link();
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;

    // Where the server is; `cookie` goes with every request. What is still open ends without a word.
    void to(int port, std::string cookie);
    int port() const { return port_; }

    // Opens a stream of events in place of the one there is. The old one is let go when the new one has said its first word, so nothing is missed. `lost`: the stream has ended.
    void listen(const std::string& path, Event each, std::function<void()> lost);
    void stop_listening();

    void get(const std::string& path, Done done) { ask("GET", path, {}, std::move(done)); }
    void post(const std::string& path, const std::string& json, Done done = {}) { ask("POST", path, json, std::move(done)); }

    // From the window.
    void on_socket(SOCKET s, LPARAM what);
    void on_too_long();                                       // the timer kCallTooLong

private:
    struct Conn;
    void ask(const char* method, const std::string& path, const std::string& json, Done done);
    Conn* open(std::string request);
    void take(Conn& c, bool over);
    void words(Conn& c);                                      // of the stream
    void end(SOCKET s, bool answered);
    void close_all();

    HWND window_;
    int port_ = 0;
    std::string cookie_;
    std::map<SOCKET, std::unique_ptr<Conn>> open_;
    SOCKET stream_ = INVALID_SOCKET, stream_before_ = INVALID_SOCKET;
};

}  // namespace bfuzed::studio
