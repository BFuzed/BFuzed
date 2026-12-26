#include "server/remove_module.hpp"

#include <algorithm>
#include <utility>

#include "platform/file_facts.hpp"
#include "platform/helper.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr double kStudio = 15.0;                              // seconds that Studio may take for it
constexpr double kStays = 1.5;                                // so long the server stays, so that the page has the answer

}  // namespace

void RemoveModule::remove(Asked& a) {
    if (!a.who.local) return a.refuse(403, "forbidden", "BFuzed can be removed on its own computer only.");
    std::vector<std::string> notes;
    // The question of Windows comes first: whoever says no to it has changed nothing yet, and may still go on.
    if (has_rule && has_rule()) {
        std::string err;
        const FirewallChange done = forget_rule(err);
        if (done == FirewallChange::Cancelled) notes.emplace_back("The rule in the Windows firewall stays: changing it was not allowed. It lets nothing in once the folder is gone.");
        if (done == FirewallChange::Failed) notes.push_back("The rule in the Windows firewall stays. " + err + " It lets nothing in once the folder is gone.");
    }
    if (no_autostart) no_autostart();
    if (!studio_.empty() && !ask_helper(studio_, {"--forget"}, kStudio)) notes.emplace_back("BFuzed Studio may still start with Windows: turn it off in the Task Manager, under Startup apps.");

    uint64_t inside = 0;
    std::vector<std::string> outside;
    for (const Model& m : models ? models() : std::vector<Model>()) {
        if (files::inside(m.path, home_)) {
            inside += m.bytes;
        } else if (const std::string folder = files::folder_of(m.path); std::find(outside.begin(), outside.end(), folder) == outside.end()) {
            outside.push_back(folder);
        }
    }
    std::sort(outside.begin(), outside.end());
    a.reply(JsonObject()("home", home_)("models", inside)("outside", outside)("notes", notes));
    console::say("BFuzed is removed, the folder %s can be deleted\n", home_.c_str());
    if (end) timers_.after(kStays, end);
}

std::vector<Route> RemoveModule::routes() {
    return {{"POST", "/v1/remove", Right::Manage, [this](Asked& a) { remove(a); }}};
}

}  // namespace bfuzed
