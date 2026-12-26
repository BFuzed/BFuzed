#pragma once
// This server among others: the one of its folder, which a second start finds instead of starting another one; and the program that it belongs to (BFuzed Studio), without which it ends.
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "platform/port.hpp"
#include "platform/process_watch.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class Presence : public Module {
public:
    // `owner`: the process it belongs to; 0: nobody, it goes on by itself.
    Presence(Timers& timers, std::string user_data, RunningServer me, long long owner);
    ~Presence() override { stop(); }

    // Takes the folder for this server. False: another one has it already, at `other`; a server that has just been told to end is waited for.
    bool take(RunningServer& other);
    void tell(int port, const std::string& host, int page_port);                                            // where it is reached now

    std::vector<Route> routes() override;                     // POST /v1/server/owner {"pid": 4711 or null}
    void stop() override;

private:
    void belongs_to(long long pid);
    void alone();                                             // whom it belonged to has ended

    Timers& timers_;
    const std::string user_data_;
    std::mutex mu_;
    RunningServer me_;
    OnlyServer only_;
    std::shared_ptr<ProcessWatch> watch_;
    Timers::Id end_ = 0;
    bool taken_ = false, over_ = false;
};

}  // namespace bfuzed
