#pragma once
// Keeps the computer awake while there is work (platform/awake.hpp), as a part of the server: what stands of it in the topic "server".
#include "platform/awake.hpp"
#include "server/facts.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class AwakeModule : public Module {
public:
    explicit AwakeModule(Facts& facts) : facts_(facts), awake_([this] { show(); }) {}
    Awake& awake() { return awake_; }                         // whoever has work tells it here
    void start() override { show(); }

private:
    void show() { facts_.set("awake", JsonObject()("awake", Raw{to_json(awake_.state())})); }

    Facts& facts_;
    Awake awake_;                                             // last: it calls show() from a thread of its own until it has gone
};

}  // namespace bfuzed
