#pragma once
// "Remove BFuzed": takes back what the program has put outside of its folder (the start with Windows and what Windows keeps of BFuzed Studio, the rule in the firewall), says what lies where, and ends the server.
// The folder itself is deleted by the user: his models may lie in it.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "platform/firewall.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class RemoveModule : public Module {
public:
    // `home`: the folder that is left to be deleted; `studio`: the file of BFuzed Studio, which takes its own things back; empty: there is none.
    RemoveModule(Timers& timers, std::string home, std::string studio) : timers_(timers), home_(std::move(home)), studio_(std::move(studio)) {}

    // ---- what others know and do. Set while the server is put together ----
    struct Model { std::string path; uint64_t bytes = 0; };
    std::function<std::vector<Model>()> models;               // the files of models that are here, each once
    std::function<void()> no_autostart;                       // turns the setting off, so that a Studio that runs does not put it back
    std::function<bool()> has_rule = [] { return false; };    // the firewall has a rule for this program
    std::function<FirewallChange(std::string& err)> forget_rule = forget_in_firewall;
    std::function<void()> end;                                // ends the server in order

    std::vector<Route> routes() override;                     // POST /v1/remove

private:
    void remove(Asked& a);

    Timers& timers_;
    const std::string home_, studio_;
};

}  // namespace bfuzed
