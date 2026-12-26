#pragma once
// Where the windows stood, for each arrangement of screens, and how the interface was zoomed. Not a setting but a habit: a private file of this program (UserData/cache/windows.json), written a moment after
// something has moved and not while it moves.
#include <functional>
#include <map>
#include <string>

#include "win.hpp"

namespace bfuzed::studio {
struct Place {
    int x = 0, y = 0, w = 0, h = 0;                           // of the window when it is neither maximised nor minimised, in dots of the screen
    bool maximised = false;
    bool known() const { return w > 0; }
};

class Places {
public:
    explicit Places(std::string file);
    Place window() const;                                     // for the screens there are now; unknown: never stood on them
    Place mini() const;                                       // x, y only
    void window(const Place& p);
    void mini(const Place& p);
    std::string at;                                           // the place in the interface: "#models/qwen4-35b"
    double zoom = 1;
    std::string theme;                                        // what the interface was told: "dark", "light", "system"; empty: nothing chosen, dark
    std::map<std::string, std::string> said;                  // what is told only once
    struct Seen { std::string name, path, kind; double last = 0; };
    std::map<std::string, Seen> programs;                     // games and others that wanted the card, for the list in the settings: at most 40, those that ran last
    void seen(const std::string& id, Seen s);
    std::function<void()> changed;                            // something is to be written, soon
    void keep() {
        dirty_ = true;
        if (changed) changed();
    }
    void write();                                             // if something has changed

private:
    static std::string screens();                             // a name for the arrangement
    std::string file_;
    std::map<std::string, std::pair<Place, Place>> all_;      // window, mini window
    bool dirty_ = false;
};

// Moves a rectangle so that it can be seen and taken hold of, whatever screens are gone.
RECT visible(RECT r, int least_w, int least_h);

}  // namespace bfuzed::studio
