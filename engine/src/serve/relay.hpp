#pragma once
// Talking to a server of this product on this computer: an engine behind the server, or the server that runs already.
#include <cstddef>
#include <cstdint>
#include <string>

namespace bfuzed {
struct EngineReply {
    int status = 0;
    std::string body;                                         // everything behind the head, as it came
};

// One call to 127.0.0.1:`port` (`key`: what it wants to see; may be empty), answered whole. False when nobody listens there, when the answer is not over within `timeout_ms`, or when it is no HTTP.
bool engine_call(int port, const std::string& key, const std::string& method, const std::string& path, const std::string& body, int timeout_ms, EngineReply& out);

// A connection of one's own to the engine at this port, as a socket of the system.
inline constexpr uintptr_t kNoConnection = ~uintptr_t{0};     // it does not listen
uintptr_t connect_to_engine(int port);
bool send_all_to_engine(uintptr_t socket, const char* data, size_t n);                                      // false: it has ended

}  // namespace bfuzed
