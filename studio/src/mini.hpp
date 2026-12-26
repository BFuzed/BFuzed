#pragma once
// The mini window: one look from the corner of the eye says whether it works, how fast, how full the card is, and what waits. Three sizes, chosen by the user; everything else follows from the size.
//
// Drawn by the processor and only when something in it has changed: at rest it costs nothing. It never takes the focus, and it steps aside for whatever fills the screen. Its shadow is a second window below it,
// which the pointer goes through, so that a click beside it reaches what lies there.
#include <functional>
#include <string>
#include <vector>

#include "draw.hpp"
#include "look.hpp"
#include "menu.hpp"
#include "mini_look.hpp"
#include "mini_reader.hpp"
#include "mini_words.hpp"
#include "options.hpp"
#include "places.hpp"
#include "win.hpp"

namespace bfuzed::studio {
class Mini {
public:
    Mini(HINSTANCE inst, Places& places) : inst_(inst), places_(places) {}
    ~Mini() { destroy(); }
    Mini(const Mini&) = delete;
    Mini& operator=(const Mini&) = delete;

    std::function<void(const std::string& place)> opens;      // the main window, at the place that belongs to what was pressed twice
    std::function<void(Act, const std::string& with)> presses;                                        // the one key that fits the state; `with` as in the menu
    std::function<void(POINT at)> menu;
    std::function<void()> switches_theme;
    std::function<void(const std::string& key, const std::string& json)> sets;                        // one of its settings: "mini-top", "false"
    std::function<void(bool)> seen;                           // it can be seen now, or not (behind a film, on a locked screen): then nothing need be asked for it. Also when it has another size, which shows other things

    void open(const Options& o, const Theme& t);
    void close();
    bool is_open() const { return window_ != nullptr; }
    bool is_seen() const { return window_ && !aside_ && !locked_; }
    MiniForm form() const { return form_; }
    void options(const Options& o);
    void look(const Theme& t);
    void show(const MiniWords& w, bool beat = false);         // beat: with the pulse of the server, when all figures move
    void full_screen(bool begins, HMONITOR where);            // a program fills a screen
    void locked(bool yes);                                    // the screen of the computer
    void screens_changed();                                   // another arrangement or size, or the taskbar has moved

private:
    using Spot = MiniPicture::Spot;
    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l);
    LRESULT on(UINT m, WPARAM w, LPARAM l);
    void destroy();
    void styles();
    void resize(size_t cards);                                // stays at the corner or edge where it stands
    SIZE dots() const { return MiniPicture::dots(form_, cards_, scale_); }
    RECT rect() const;
    bool settle(const RECT& stood);                           // in the size that belongs there, at the edges where it stood; true: the size is another one
    void anew();                                              // the picture, in another size
    void fit(const RECT& where);                              // the scale of the screen, and the form that is set; one that is higher than the screen gives way to the medium one
    std::string place_at(float x, float y) const;             // in the interface, of what lies there
    void put(POINT at, const RECT* only = nullptr);           // only: nothing else in the picture has changed
    void paint();
    void paint_soon(bool at_once);
    void cast();                                              // the shadow
    void step();                                              // of a movement
    void pointer(POINT screen);                               // it is over us
    void leaves();
    void press(Spot s);
    void pull(POINT screen);
    void remember();
    POINT first_place(SIZE s) const;
    int code_at(POINT screen) const;
    float opacity() const;
    int px(float v) const { return static_cast<int>(v * scale_ + .5f); }

    HINSTANCE inst_;
    Places& places_;
    HWND window_ = nullptr, shade_window_ = nullptr;
    Options options_;
    const Theme* theme_ = &kDark;
    MiniForm form_ = MiniForm::Medium;
    size_t cards_ = 1;                                        // its height hangs on them
    float scale_ = 1;
    POINT at_{};                                              // the upper left corner on the screen
    RECT work_{};                                             // the screen without the taskbar, when it was put there
    MiniWords words_;
    MiniHand hand_;
    MiniPicture picture_;
    draw::Sheet sheet_, shade_;
    const Theme* shade_theme_ = nullptr;
    int shade_air_ = 0;
    POINT shade_at_{};                                        // as it was shown last
    float shade_seen_ = -1;
    bool aside_ = false, locked_ = false, painted_ = false, comes_ = false;
    HMONITOR filled_ = nullptr;                               // the screen that a program fills
    POINT grab_{};                                            // where in the window it is held
    int pulled_ = 0;                                          // the edge that is being pulled
    Spot pressed_ = MiniPicture::None;
    std::vector<Spoken> spoken() const;                       // what a screen reader finds in it
    std::vector<std::pair<float, float>> turned() const;      // where the light in the rings ends now

    MiniReader reader_;
    std::vector<std::pair<float, float>> ring_from_;          // before the figures that are shown now
    bool gathers_ = false;                                    // figures wait for the beat
    ULONGLONG turned_at_ = 0;
    ULONGLONG opened_at_ = 0, painted_at_ = 0, appeared_ = 0, flared_ = 0, light_since_ = 0;
    float light_from_ = 0, light_to_ = -1;
};

}  // namespace bfuzed::studio
