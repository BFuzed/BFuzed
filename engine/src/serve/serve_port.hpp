#pragma once
// The HTTP front over any engine port: the request queue, the API, the listening socket and the loop that feeds the port, until a signal, the closing console or the server's request
// (POST /v1/shutdown) stops them.
#include <functional>
#include <string>

#include "serve/api.hpp"
#include "serve/engine_port.hpp"

namespace bfuzed {
// Serves on the calling thread (it becomes the engine thread). `opt` is complete: dialect, slots, max_seq, model id, sampling defaults. `prepare` runs when the queue exists and nothing
// has started yet. False with `err` when the address cannot be used. After it returns true the port is idle, no connection is open, and the caller ends its engine; then
// shutdown_finished() (serve/shutdown_signal.hpp).
bool serve_port(EnginePort& port, const BpeTokenizer& tok, const ServerOptions& opt, std::string& err, const std::function<void(JobQueue&, Metrics&)>& prepare = {});

}  // namespace bfuzed
