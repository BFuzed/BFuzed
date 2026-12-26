#pragma once
// The look of what this program draws by itself: the colours of both themes (the same as web/look/tokens.css) and the things that appear more than once.
#include <span>
#include <string>

#include "draw.hpp"
#include "glance.hpp"

namespace bfuzed::studio {
using Fade = std::span<const draw::Stop>;                     // a gradient from top to bottom
struct Tint { unsigned rgb; float a = 1; };

struct Theme {
    bool dark;
    unsigned ground;                                          // of the window, before the page is there
    Fade head;                                                // the strip on top of it, and the line below
    unsigned head_line, frame;
    Fade sheet;                                               // a menu, from its upper edge; the second colour is reached after 64
    unsigned sheet_edge;
    Tint sheet_lit;                                           // the lit line under the upper edge
    unsigned row, line;                                       // a hairline, a stronger one
    Tint over;                                                // under the pointer
    Fade key, key_over, key_down;
    unsigned key_edge;
    Tint key_lit;
    unsigned key_text, main_edge;
    unsigned text, text2, text3;
    unsigned ink_amber, hot, bad, focus;
    unsigned well, well_edge;
    // steel, as the light falls on it
    Fade steel, top, arm, low;
    unsigned face, rim;
    // the mini window
    Fade plate;
    unsigned plate_edge;
    Tint plate_lit, plate_row;
    Fade cap, collar, lip, channel;                           // the steel ends of a bar and their inner rings; a channel for a ring, let into the plate: its edge, its depth
    float cap_satin, plate_satin, grain;                      // how much of the grain of steel is seen: on those ends, on the plate, on the caps of the engine
    unsigned cap_edge, engrave, line_bed;                     // words are cut into the steel; the line under a request lies in a groove
    Tint engrave_lit, under, cut_dark, cut_lit, line_lip;     // the light on the lower edge of a letter; the shadow of a bar; a line cut into the plate
    draw::Fall falls[2];                                      // its shadows, in units of the drawing
    draw::Fall menu_fall;
};
extern const Theme kDark, kLight;

// what stands in the glass has the same colours in both themes: light is only seen in the dark
inline constexpr unsigned kGlass = 0x0a0604, kGlassText = 0xfffaf0, kGlassText2 = 0xdccab4, kGlassWord = 0xeee0cf, kGlassBad = 0xff9b86, kCold = 0x82746a, kCalm = 0xa86e32;
inline constexpr float kLean = .42447f;                       // the slant of the wordmark, 23 degrees: across for one down
inline constexpr draw::Stop kMainKey[] = {{0, 0xffd99c}, {.48f, 0xffb347}, {1, 0xf0942a}}, kMainOver[] = {{0, 0xffe3b4}, {.48f, 0xffc163}, {1, 0xf7a23c}}, kMainDown[] = {{0, 0xe88a22}, {1, 0xf3a23e}};

// The symbol, 80 x 28 units, `width` wide: its two wires say how the engine is. `done`: 0 to 1 while something comes.
void draw_symbol(draw::Pen& p, const Theme& t, State state, float x, float y, float width, float done = 0);
// The logo itself, as in the header of the page: `width` wide and a third as high, with its light or without.
void draw_mark(draw::Pen& p, float x, float y, float width, bool lit);
// The symbol in full, for 200 to 800 units of width: cold, or torn when it has failed.
void draw_symbol_large(draw::Pen& p, const Theme& t, State state, float x, float y, float width);
// A memory as a glass between steel ends: weights, KV cache, buffers, prompt cache, other programs. `total` 0: nobody knows.
void draw_memory(draw::Pen& p, const Theme& t, const Parts& of, double total, float x, float y, float w, float h);
Fade light_of(size_t part);                                   // of one of them, in that order
// A key of steel, or the amber one: the next step.
struct KeyLook { bool main = false, rests = false, over = false, down = false, focus = false; float corner = 8, size = 15; };
void draw_key(draw::Pen& p, const Theme& t, float x, float y, float w, float h, const std::wstring& text, const KeyLook& how);

bool windows_is_dark();                                       // for programs
bool taskbar_is_dark();
bool moves_allowed();                                         // the user has not asked Windows for less movement

}  // namespace bfuzed::studio
