#pragma once
// What each system does in its own way for platform/https.hpp: https_win.cpp and https_linux.cpp. Everything about addresses, redirects and heads is in https.cpp.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "platform/https.hpp"

namespace bfuzed::https {
struct System;                                                // of a session

struct Session::Impl {
    std::string agent;
    std::vector<Host> hosts;
    Limits limits;
    std::shared_ptr<System> system;                           // empty: there is no library, and `why` says so
    Answer why;
    const Host* first(const std::string& host) const;         // the entry of a host that may be asked
};

// What is sent with a request. The system may read it until it has let go of the request, however whoever asked has left it.
struct Load {
    std::vector<std::string> lines;                           // of the head: "Content-Type: text/plain"
    std::string body;
};

// One request, and what comes back.
struct Exchange {
    const Url& url;
    std::string address;                                      // the same as text
    uint64_t from = 0, to = 0;                                // as in Request
    // The status and the lines of the head ("Name: value"), once; false: the body is not wanted.
    std::function<bool(int status, const std::vector<std::string>& lines)> head;
    std::function<bool(const uint8_t* data, size_t n)> body;  // false: enough
    std::shared_ptr<const Load> load = nullptr;               // POST with this; without it GET
};

// A line to a server that stays open between two requests. One thread asks, any thread cancels.
class Line {
public:
    virtual ~Line() = default;
    virtual Trouble ask(const Exchange& x, std::string& detail) = 0;
    virtual void cancel() = 0;                                // what is under way ends at once, later requests do not begin
    virtual void allow() = 0;
};

std::shared_ptr<System> open_system(const std::string& agent, const Limits& limits, Answer& why);
std::unique_ptr<Line> open_line(const std::shared_ptr<System>& s);

}  // namespace bfuzed::https
