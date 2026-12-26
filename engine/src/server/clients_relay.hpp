#pragma once
// The way of a request from the server to the engine, and of its answer back. It is made so that nobody can measure it: connections to the engine are there before they are needed, the body of a request is not copied,
// what the engine says goes on as it comes. There is no clock in it: whoever waits is woken by the engine's next word or by the end of a connection.
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "serve/http_types.hpp"

namespace bfuzed {
// The connections to one engine. Some are kept ready: to make one costs a request more time than all the rest of its way.
class EngineLink {
public:
    EngineLink(int port, std::string key) : port_(port), key_(std::move(key)) {}
    ~EngineLink() { close(); }
    EngineLink(const EngineLink&) = delete;
    EngineLink& operator=(const EngineLink&) = delete;

    static constexpr uintptr_t kNone = ~uintptr_t{0};
    int port() const { return port_; }
    const std::string& key() const { return key_; }           // what the engine wants to see with every request
    uintptr_t take();                                         // a connection, which belongs to the caller now; kNone: the engine does not listen
    void prepare();                                           // makes those that are missing, on the thread of somebody who has nothing else to do
    void close();                                             // those that nobody has taken: the engine is about to end

private:
    static constexpr size_t kReady = 2;
    const int port_;
    const std::string key_;
    std::mutex mu_;
    std::vector<uintptr_t> ready_;
    size_t coming_ = 0;
    bool closed_ = false;
};

// Whether an event stream has come to its end. Every API has a last event, and an error can take its place; what a model writes never looks like one, because there are no line ends inside an event.
class StreamEnd {
public:
    void pass(std::string_view piece);
    bool over() const { return over_; }

private:
    std::string line_;                                        // the beginning of the one that has not ended yet
    bool over_ = false;
};

// One request on its way.
class Relay {
public:
    struct Way {
        std::string target;                                   // as the engine knows it, with its query
        uint64_t number = 0;                                  // of this request, for the engine's reports; 0: it has none
        bool local = false;                                   // a program of this computer asks: it may name files of this computer
        std::string to_engine;                                // header lines for the engine besides those of the client, each with its end
        std::string to_client;                                // header lines for the answer's head (CORS)
        bool begun = false;                                   // the client has the head of an event stream already
    };
    enum class End {
        Whole,                                                // the engine's answer has reached the client
        Gone,                                                 // the client has left, or was cut off
        Nothing,                                              // the engine has ended or was not there, and the client has got nothing of its answer: another one may be asked
        CutOff,                                               // the engine has ended in the middle of its answer
        Refused,                                              // it has answered with an error, and the client has the head of a stream already: error() has to be said to him as an event
    };
    Relay(const HttpRequest& req, Conn& client) : req_(req), client_(client) {}
    End run(EngineLink& link, const Way& way);
    // From any thread, also before run() and behind it.
    void left();                                              // the client has gone: the engine hears of it at once
    void cut();                                               // it ends now, as if the engine had: the client can still be told why, unless it reads nothing
    bool was_cut() const;

    std::function<void()> on_its_way;                         // called when the engine has the request: what the client does not have to wait for is done then
    std::function<void()> begins;                             // called when the engine answers: the client gets it from now on, and nobody else can be asked any more
    int status() const { return status_; }                    // of the engine's answer; 0: there was none
    bool stream() const { return stream_; }
    const std::string& id() const { return id_; }             // of the response
    const std::string& error() const { return error_; }

private:
    bool ask(EngineLink& link, const Way& way, uintptr_t& s);
    bool to_client(std::string_view piece);                   // false: it has gone
    void hold(uintptr_t s);                                   // the connection that left() closes

    const HttpRequest& req_;
    Conn& client_;
    mutable std::mutex mu_;
    uintptr_t engine_ = EngineLink::kNone;
    bool left_ = false, cut_ = false, sends_ = false;         // sends_: something is on its way to the client at this moment
    int status_ = 0;
    bool stream_ = false;
    std::string id_, error_;
};

}  // namespace bfuzed
