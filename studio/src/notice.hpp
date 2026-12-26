#pragma once
// Notifications of Windows, with keys on them, from a program that nobody has installed. Windows wants to know the name and the picture of who speaks: one entry of the user's in the registry, made with the first
// notification and gone when the user signs out. When it does not want ours, the icon of the tray says it, without keys.
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "win.hpp"

namespace bfuzed::studio {
class Tray;

class Notices {
public:
    Notices(HWND window, Tray& tray) : window_(window), tray_(tray) {}
    ~Notices() { clear(); }

    // Pressed: which key (0, 1, 2), or -1: the notification itself. Comes on the thread of the window.
    using Pressed = std::function<void(int key)>;
    void show(const std::string& id, const std::string& title, const std::string& text, const std::vector<std::string>& keys, bool silent, Pressed pressed);
    void take_back(const std::string& id);
    void clear();                                             // what still stands in the notification centre: nobody would hear its keys any more

    // From the window.
    void on_later(WPARAM what, LPARAM key);
    void on_balloon();
    static constexpr UINT kPressed = WM_APP + 40;             // w = number of the notice, l = the key

private:
    bool toast(const std::string& title, const std::string& text, const std::vector<std::string>& keys, bool silent, unsigned number);
    HWND window_;
    Tray& tray_;
    struct One { std::string id; Pressed pressed; ComPtr<IUnknown> note; };
    std::map<unsigned, One> shown_;
    unsigned count_ = 0, balloon_ = 0;
    ComPtr<IUnknown> notifier_;
    bool refused_ = false;
};

}  // namespace bfuzed::studio
