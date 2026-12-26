#pragma once
// What the HTTP front hands a parsed request to: the engine's API, or the parts of the server.
#include "serve/http_types.hpp"

namespace bfuzed {
class RequestHandler {
public:
    virtual ~RequestHandler() = default;
    // Answers one request on `conn`. Blocks while the answer is produced (the connection thread is the one that waits).
    virtual void handle(const HttpRequest& req, Conn& conn) = 0;
};

// The headers in which the server tells its engine the client's address, and the name by which the client asked for the server: both say whether it is a program of this computer, which may name files of
// its drives (honoured only with --behind-server).
inline constexpr const char* kPeerHeader = "x-bfuzed-peer";
inline constexpr const char* kHostHeader = "x-bfuzed-host";
// And the number by which it knows the request: the engine's reports about it carry it (serve/reporter.hpp).
inline constexpr const char* kNumberHeader = "x-bfuzed-request";
// The words of a command line that hold for this request alone, as a JSON list: of a preset that the client has named (what of them needs a load is passed over).
inline constexpr const char* kWordsHeader = "x-bfuzed-words";
// A line for the head of an answer that is an error: the libraries of many clients ask again by themselves, twice and at once, and this one would only fail again, or was cancelled for a reason.
inline constexpr const char* kDoNotRepeat = "x-should-retry: false\r\n";

}  // namespace bfuzed
