#pragma once
// What stands in the menu, for every state of the engine: the same entries in the same order as in the remote control of the interface, and what only the tray has.
#include <vector>

#include "glance.hpp"
#include "menu.hpp"
#include "options.hpp"

namespace bfuzed::studio {
struct Around {                                               // what the menu has to know besides the engine
    bool server = false;                                      // it runs
    bool ours = true;                                         // and ends with us
    bool from_mini = false;                                   // opened at the mini window: its own entries come along
    std::string shortcut;                                     // "Ctrl+Alt+F12", beside "Pause"
    std::string trouble;                                      // why there is no server
    bool stopped = false;                                     // because somebody wanted it so
    std::string leaves;                                       // it says goodbye for a moment: "BFuzed is being updated."
};
Head menu_head(const Glance& g, const Figures& f, const Around& a);
std::vector<Item> menu_items(const Glance& g, const Options& o, const Around& a);

std::wstring tip_of(const Glance& g, const Figures& f, const Around& a);                              // of the icon: two lines
std::string word_of(const Glance& g);                         // "Working", "Paused for Cyberpunk 2077"
// The question when a call would end running requests: what can be done ("The model can be unloaded when they have finished."), and what the way back is called ("Keep it loaded"). As the page says it.
std::string busy_text(int requests, const std::string& what);
std::string stay_text(const std::string& what, const std::string& model);
std::string requests_text(int n);                             // "2 requests are running."

}  // namespace bfuzed::studio
