#pragma once
// Studio's own settings. The server keeps them with all the others (group `studio`), writes their file, and tells of every change; here they are only read, so page, tray, backup and a second window never have
// two truths. At the start they come from the file, because tray and shortcut are there before the server is.
#include <map>
#include <string>

#include "glance.hpp"

namespace bfuzed::studio {
struct Options {
    bool autostart = false;
    std::string autostart_show = "tray";                      // tray, window, mini
    std::string autostart_load = "nothing";                   // nothing, last, the id of a level
    bool close_quits = false;
    bool click_opens_mini = false;
    std::string on_game = "pause";                            // pause, ask, nothing
    bool game_reload = true, game_downloads = true;
    std::string shortcut;                                     // "Ctrl+Alt+F12"; empty: none
    bool shortcut_sound = true;
    std::map<std::string, std::string> programs;              // what the user decided: a folder or a program, "pause" or "nothing"
    bool mini = false;                                        // it is open
    std::string mini_size = "medium";                         // small, medium, large
    bool mini_top = true, mini_steps_aside = true, mini_snap = true, mini_through = false, mini_beside_window = false;
    int mini_opacity = 100;
    bool notify_game = true, notify_shortcut = true;          // (what the server tells of, it keeps back itself when the user does not want it)

    void take(const Json& values);                            // the names of the settings and their values; what is missing has its default
};
Options read_options(const std::string& file);

}  // namespace bfuzed::studio
