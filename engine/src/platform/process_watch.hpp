#pragma once
// Tells when another process has ended. The system does the waiting.
#include <functional>
#include <memory>

namespace bfuzed {
class ProcessWatch {
public:
    // `ended` is called once, on a thread of the system; at once when there is no such process.
    ProcessWatch(long long pid, std::function<void()> ended);
    ~ProcessWatch();                                          // `ended` is not running and will not be called any more
    ProcessWatch(const ProcessWatch&) = delete;
    ProcessWatch& operator=(const ProcessWatch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
