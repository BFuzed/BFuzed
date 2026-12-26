#pragma once
// The mini window for a screen reader: everything that is to be read in it, each thing by itself, and its keys by their names.
#include <functional>
#include <string>
#include <vector>

#include "win.hpp"

struct IRawElementProviderSimple;

namespace bfuzed::studio {
struct Spoken {
    std::wstring name;
    RECT place{};                                             // on the screen
    int key = 0;                                              // what is pressed; 0: only words
    bool switches = false, on = false;                        // it is on or off
    bool focus = false;
};

class MiniProvider;
class MiniReader {
public:
    MiniReader() = default;
    ~MiniReader() { gone(); }
    MiniReader(const MiniReader&) = delete;
    MiniReader& operator=(const MiniReader&) = delete;

    std::function<std::vector<Spoken>()> says;                // now, in the order in which it is read
    std::function<void(int key)> presses;                     // (from any thread of the system: only a message to the window)
    LRESULT answer(HWND window, WPARAM w, LPARAM l);          // to WM_GETOBJECT; 0: it is not for us
    void focus(HWND window, int key);                         // the keyboard has come to this key
    void gone();                                              // the window is closed

private:
    friend class MiniProvider;
    MiniProvider* root(HWND window);
    MiniProvider* provider_ = nullptr;
};

}  // namespace bfuzed::studio
