#pragma once
// The engine thread's loop: moves queued jobs into the port, steps the port, and closes finished requests.
#include <atomic>

#include "serve/admission.hpp"
#include "serve/engine_port.hpp"
#include "serve/job.hpp"
#include "serve/metrics.hpp"

namespace bfuzed {
class EngineLoop {
public:
    EngineLoop(EnginePort& port, JobQueue& queue, Metrics& metrics) : port_(port), queue_(queue), metrics_(metrics) {}
    // Runs until request_stop(); call on the thread that owns the engine.
    void run();
    void request_stop() { stop_.store(true); queue_.wake(); }
private:
    EnginePort& port_;
    JobQueue& queue_;
    Metrics& metrics_;
    AdmissionPolicy policy_;
    std::atomic<bool> stop_{false};
};

}  // namespace bfuzed
