#pragma once
// What the server answers: every part of it (Module) names its routes, and what a request needs to be let through. Who asks and what he may is found out here, before a module sees the request.
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chat_format.hpp"
#include "serve/request_handler.hpp"
#include "util/json_out.hpp"

namespace bfuzed {
enum class Right {
    Open,                                                     // everybody: whether the server is there, the files of the page
    Use,                                                      // the API for programs
    See,                                                      // how the server is, without anything private
    Manage,                                                   // change it, and see everything
};

struct Caller {                                               // who asks
    bool local = false;                                       // a program or a person at this computer
    bool uses = false;                                        // what he may:
    bool manages = false;                                     // looked at only where it matters, from Right::See on; for Right::Use always false. So a route that does more for whoever manages needs See
    std::string device;                                       // another device: the name it was given, else its address; empty: this computer
    std::string program;                                      // this computer: the program at the other end, when that was looked at
};

struct Denied {                                               // why a request is not let through
    int status = 0;                                           // 0: it is
    std::string code, message;
    std::string reason;                                       // one word for the list of those who were turned away: "no_key", "wrong_key", "too_many_tries", "website", "name", "closed"
    int retry_after = 0;                                      // seconds
    explicit operator bool() const { return status != 0; }
};

// Decides who may do what: keys, tokens, networks, web pages (server/access.*).
class Gate {
public:
    virtual ~Gate() = default;
    virtual Caller who(const HttpRequest& req, Right needed) = 0;
    virtual Denied check(const HttpRequest& req, const Caller& who, Right needed) = 0;
    // The header lines, each with its end, by which a browser lets the page of another place read the answer; empty: it may not. For OPTIONS all of them, with what such a page may send.
    virtual std::string cors(const HttpRequest& req, const Caller& who, Right needed) = 0;
};

// One request, with everything that was found out about it.
struct Asked {
    const HttpRequest& req;
    Conn& conn;
    const Caller& who;
    const std::string path;                                   // as the route has it: "/chat/completions" was asked for, "/v1/chat/completions" stands here
    const std::string rest;                                   // what stands in the place of '*', decoded
    const std::string cors;
    Json body;                                                // of a POST (Route::raw is the exception); an empty object when nothing was sent
    bool answered = false;

    // ---- what was asked ----
    std::string param(std::string_view name) const;           // of the address, decoded; empty: there is none
    std::string text(const char* name) const;                 // of the body; empty: there is none
    bool flag(const char* name, bool otherwise = false) const;
    std::optional<double> number(const char* name) const;
    std::vector<std::string> list(const char* name) const;    // of texts; a single text is a list of one

    // ---- the answer ----
    void reply(const std::string& json, int status = 200, const std::string& headers = {});
    void reply(const JsonObject& o, int status = 200) { reply(o.str(), status); }
    void refuse(int status, const std::string& code, const std::string& message, const std::string& param = {}, const JsonObject& more = {}, int retry_after = 0);
    void send(int status, const std::string& type, std::string_view content, const std::string& headers = {});    // anything else than JSON
};

struct Route {
    std::string method, path;                                 // "POST", "/v1/load"; "/v1/requests/*" takes everything below
    Right right = Right::Manage;
    std::function<void(Asked&)> f;
    bool raw = false;                                         // the module reads the body by itself; else a POST has to send a JSON object, which stands in Asked::body
};

// A part of the server.
class Module {
public:
    virtual ~Module() = default;
    virtual std::vector<Route> routes() { return {}; }
    virtual void start() {}                                   // everybody is there; no request has come yet
    virtual void stop() {}                                    // no request comes any more; those who depend on this one have stopped
};

class Routes : public RequestHandler {
public:
    explicit Routes(Gate& gate) : gate_(gate) {}
    void add(std::vector<Route> routes);                      // before the first request
    // Who takes what no route does.
    std::function<bool(Asked&)> otherwise;
    // Something went wrong in here that nobody has foreseen: writes it down, and gives the name of the error's file.
    std::function<std::string(const std::string& message)> fault;
    // Told of everybody who was turned away: who, with what, and why.
    std::function<void(const HttpRequest&, const Caller&, const Denied&)> turned_away;
    void handle(const HttpRequest& req, Conn& conn) override;
    // How long a body may be that comes with these headers; 0: whoever sends it is turned away anyway.
    size_t most_body(const HttpRequest& head);

private:
    // The route that is asked for, and `path` as the route has it.
    const Route* route_of(const HttpRequest& req, std::string& path, std::string& rest, std::string& allowed) const;
    const Route* find(const std::string& method, const std::string& path, std::string& rest, std::string& allowed) const;

    Gate& gate_;
    std::map<std::string, std::vector<Route>> exact_, below_;                                              // by path; below_: without the '*'
};

// "%20" and '+' of an address as they were meant.
std::string decoded(std::string_view s);

}  // namespace bfuzed
