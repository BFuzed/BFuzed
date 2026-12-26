#pragma once
// Opens an address in the browser that the user has chosen for this computer.
#include <string>

namespace bfuzed {
bool open_in_browser(const std::string& address);             // false: there is none, or no screen
std::string way_in(int port);                                 // this computer has no screen, and whoever is here has come by ssh: the command by which he reaches it from his own computer; empty: it has one
bool no_screen();                                             // nobody sees a window of this computer from here: it has no display, or whoever types has come by ssh
bool own_console();                                           // this program was started by a double click: the console it has was made for it alone

}  // namespace bfuzed
