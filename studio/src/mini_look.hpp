#pragma once
// The picture in the mini window: the logo itself, small. Three forms of one thing:
//   small    the fuse: its outline is the outline of the window; cap, wires, words, cap
//   medium   a close look at the engine: a plate of steel, the glass through it, the tips of both caps at its edges; below it VRAM, RAM, the readings of the card, the key that fits
//   large    the same, and below it everything that is known: each card and the RAM with their parts, the computer, the requests, the reason
// All three are equally wide, and their height hangs only on the number of cards, never on what runs.
// Everything stands in units of 1/96 inch and is drawn for the dots of the screen it is on.
#include <functional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "draw.hpp"
#include "glance.hpp"
#include "look.hpp"

namespace bfuzed::studio {
enum class MiniForm { Small, Medium, Large };
inline constexpr size_t kMiniRows = 3;                        // of requests in the large one, always so many

struct MiniSays {                                             // everything that is to be read in it
    enum Part { Weights, Kv, Buffers, Cache, Others, Free };
    enum Tone { Plain, Warns, Bad };

    State state = State::Starting;
    bool downloading = false;                                 // a download is what comes, not a model
    bool dim = false;                                         // there is no server: the figures are what was known last
    float done = 0;                                           // 0 to 1
    std::vector<float> light, flash;                          // seconds of work, oldest first: output and prefill

    // the glass
    std::wstring figure, unit, brief;                         // "391", "tokens/s", what the small form says instead of the unit
    std::wstring last_figure;                                 // quiet, at the right end of that line: "last 391 tokens/s", "unloads at 15:48"
    std::wstring model, context, lossless;                    // "64K context"
    std::wstring second, second_unit;                         // the other speed: "11,362", "prefill"
    std::vector<std::wstring> say;                            // the sentence of the state, in place of the model and the requests
    struct Lamps {                                            // the places for requests that run at the same time
        int all = 0, lit = 0, waiting = 0;
        bool operator==(const Lamps&) const = default;
    } lamps;
    std::wstring beside;                                      // "2 of 8, 1 queued"

    // VRAM of each card that the engine uses, and RAM: how full, and with what
    struct Named {
        std::wstring word, figure;
        Part part = Weights;
        bool operator==(const Named&) const = default;
    };
    struct Bar {
        std::wstring name, sum, percent;                      // "VRAM" or "5090", "28.4 / 31.4" (GB), "90 %"
        bool full = false;                                    // the light reaches the other end
        Parts parts;
        double all = 0;                                       // bytes; 0: not known
        std::vector<Named> named;                             // the parts with their figures
        Tone tone = Plain;
        bool operator==(const Bar& o) const { return name == o.name && sum == o.sum && named == o.named && tone == o.tone && percent == o.percent; }                  // (as fine as the figures are)
    };
    std::vector<Bar> cards;
    Bar ram;
    // what has a limit
    struct Ring {
        std::wstring figure, unit, word, below;               // "95", "%", "GPU", "2,610 MHz"; the small form has three tiny ones, the last without a word
        float at = 0, second = -1;                            // 0 to 1; second: of the second card, -1: there is none
        Tone tone = Plain;
        bool operator==(const Ring& o) const { return figure == o.figure && unit == o.unit && word == o.word && below == o.below && tone == o.tone && (second < 0) == (o.second < 0); }
    };
    std::vector<Ring> rings;

    struct Row {                                              // large: what runs, what waits, what comes in, then what ran last
        enum Kind { Runs, Waits, Download, Past } kind = Runs;
        std::wstring who, what, figure;                       // "Claude Code", "1,428 tokens", "198"
        float done = 0;                                       // of its line, 0 to 1
        bool operator==(const Row& o) const { return kind == o.kind && who == o.who && what == o.what && figure == o.figure; }
    };
    std::vector<Row> rows;
    std::wstring more;                                        // "5 more"
    std::vector<std::pair<std::wstring, std::wstring>> quiet[2];                                       // two lines of a word and its figure each: "First token", "0.31 s"
    std::wstring wrong;                                       // "1 new error"

    std::wstring right;                                       // small: what it says instead of the rings
    std::wstring key;                                         // the one that fits; empty: none
    bool main = false;                                        // it is the next step
    bool operator==(const MiniSays& o) const = default;
};

struct MiniHand {                                             // what the pointer, the keyboard and the clock add
    bool inside = false;                                      // the quiet keys are there
    int over = 0;                                             // the key under the pointer: MiniPicture::Spot
    bool down = false, pinned = true;
    int focus = 0;                                            // the key that the keyboard is on
    float light = -1;                                         // how much of the caps is lit; -1: as the state has it
    std::vector<std::pair<float, float>> turned;              // where the light in the rings ends while it follows its figure; empty: where it belongs
    float flare = 0;                                          // of the core, 1 to 0, when the wires have met
};

class MiniPicture {
public:
    enum Spot { None, Sun, Pin, Open, Close, Key };        // the keys: sun or moon, always on top, open BFuzed, close, and the one that fits the state
    enum Area { Glass, Memory, Readings, Requests, Download, Quiet, Wrong, Today };                    // what lies under the pointer
    static D2D1_SIZE_F size(MiniForm f, size_t cards);
    static SIZE dots(MiniForm f, size_t cards, float scale);
    static float shine(const MiniSays& s);                    // how much of the caps the state lights

    bool draw(draw::Sheet& on, MiniForm f, float scale, const Theme& t, const MiniSays& says, const MiniHand& hand);
    // Only the rings anew, in the picture that was drawn last: they move while everything else stands still.
    bool turn(draw::Sheet& on, const MiniSays& says, const MiniHand& hand);
    RECT turned() const;                                      // what that has changed, in dots
    Spot at(float x, float y, bool inside) const;             // in units
    D2D1_RECT_F place(Spot s) const;
    Area area(float x, float y) const;
    void let_go();

private:
    using Pen = draw::Pen;
    void prepare(ID2D1RenderTarget* rt, MiniForm f, float scale, const Theme& t, int w, int h);
    void ground(MiniForm f);
    void caps(MiniForm f);
    void caps_lit(MiniForm f);
    void wires(const MiniSays& s, const MiniHand& hand);
    void wires_apart(const MiniSays& s);
    void fuse(const MiniSays& s, const MiniHand& hand);        // the small form
    void plate(MiniForm f, const MiniSays& s, const MiniHand& hand);
    void quiet(float x, float y, const MiniHand& hand);
    void steel(const char* shape, float x, float k, float y0, float y1, Fade light, float satin);
    void glow(const char* shape, float x, float k, float width);
    void glass(const MiniSays& s, const MiniHand& hand, bool large);                                   // the words in it
    void bar(const MiniSays::Bar& b, bool dim, float y, float h, float a, float b_);                   // a fuse: name and GB on its steel ends, in the glass between them the parts and the percent
    void named(const MiniSays::Bar& b, bool dim, float y);    // the parts of a bar with their figures
    void rings(const MiniSays& s, const MiniHand& hand);
    std::tuple<float, float, float> ring_at(size_t i) const;  // the middle across, the radius, the thickness of its channel
    void channel(float x, float y, float r, float w);
    void ring(float x, float y, float r, float w, float share, MiniSays::Tone tone);
    void dial(const MiniSays::Ring& q, bool dim, float x, float y, float r, float w, float size, float at, float second);
    void tiny(const MiniSays& s, float after);                // the rings of the small form; after: where the words end
    float lamps(const MiniSays::Lamps& l, float x, float y, bool right);                               // how wide they are
    static float lamps_wide(const MiniSays::Lamps& l);        // 0: too many of them, only a figure says it
    void requests(const MiniSays& s, float y);
    void quiet_lines(const MiniSays& s, float y);
    void groove(float y);
    float say(const std::wstring& s, float x, float y, draw::Words how, bool cut = false);             // every word begins on a whole unit; cut: into steel
    float key_wide(const MiniSays& s);
    void put(ID2D1Bitmap* b, float opacity = 1, float from = 0);
    struct Piece {                                            // what lies between these heights, for the pictures to come; `to` null: only a preparation
        ComPtr<ID2D1Bitmap>* to;
        float from, end;
        std::function<void()> paint;
    };
    void keep(ComPtr<ID2D1Bitmap>& to, float from, float end, const std::function<void()>& paint);
    // All on one sheet that goes from top to bottom, also when only one of them is drawn: the last bit of a gradient hangs on the place on its sheet.
    void keep(std::span<const Piece> all, float top, float bottom);

    Pen pen_;
    const Theme* theme_ = nullptr;
    float scale_ = 1, w_ = 0, h_ = 0;                         // in units, as the dots of the window make them
    // what stays the same from picture to picture, for a form, a theme and a scale
    MiniForm form_ = MiniForm::Medium;
    ID2D1RenderTarget* of_ = nullptr;
    ComPtr<ID2D1Bitmap> ground_, caps_, lit_;
    ComPtr<ID2D1Bitmap> wires_;                               // work as light goes on once a second, the figures beside it change more often
    State wires_of_ = State::Starting;
    struct Kept {                                             // a bar with its words: only one on which something is another is drawn again
        MiniSays::Bar of;
        bool dim = false;
        float a = 0, b = 0;                                   // where its glass begins and ends
        ComPtr<ID2D1Bitmap> picture;
    };
    std::vector<Kept> bars_;
    ComPtr<ID2D1Bitmap> channels_;                            // of the rings: how many, and whether each has two
    std::pair<size_t, bool> channels_of_;
    std::vector<float> light_, flash_;
    ComPtr<ID2D1BitmapBrush> satin_;                          // grain of the steel, for the picture in hand
    std::vector<unsigned> grain_;                             // its dots, worked out once for a scale
    float grain_scale_ = 0;
    bool broken_ = false;                                     // a part could not be drawn: all of it is made again
    D2D1_RECT_F key_{};
    float quiet_x_ = 0, quiet_y_ = 0;
    D2D1_RECT_F rings_{};
    float ring_y_ = 0;
    std::vector<std::pair<float, Area>> areas_;               // from this height on
    float wrong_end_ = 0;                                     // of "1 new error"
};

}  // namespace bfuzed::studio
