#include "look.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "../res/resource.h"

namespace bfuzed::studio {
namespace {
using draw::Stop;

constexpr Stop kHeadD[] = {{0, 0x2a2320}, {.55f, 0x1a1513}, {1, 0x120e0c}}, kHeadL[] = {{0, 0xfffbf5}, {.55f, 0xfaeede}, {1, 0xf7e8d6}};
constexpr Stop kSheetD[] = {{0, 0x332a27}, {.5f, 0x211a18}, {1, 0x1a1513}}, kSheetL[] = {{0, 0xfffdf9}, {.5f, 0xfff8ef}, {1, 0xfef5ea}};
constexpr Stop kKeyD[] = {{0, 0x6a5f5a}, {.48f, 0x4d4440}, {1, 0x3a322f}}, kKeyL[] = {{0, 0xffffff}, {.48f, 0xf7ece1}, {1, 0xead9c8}};
constexpr Stop kKeyOverD[] = {{0, 0x7a6e68}, {.48f, 0x5a504b}, {1, 0x453c38}}, kKeyOverL[] = {{0, 0xffffff}, {.48f, 0xfbf2e8}, {1, 0xf0e2d3}};
constexpr Stop kKeyDownD[] = {{0, 0x2c2522}, {1, 0x3a322e}}, kKeyDownL[] = {{0, 0xe2cfbc}, {1, 0xeddfd0}};
constexpr Stop kSteelD[] = {{0, 0xfdf7f2}, {.07f, 0xa0948d}, {.2f, 0x8d807a}, {.4f, 0xddd0c6}, {.5f, 0xa89a90}, {.62f, 0x6d605a}, {.84f, 0x40332e}, {1, 0x8a7a73}};
constexpr Stop kSteelL[] = {{0, 0xffffff}, {.07f, 0xcdbcab}, {.2f, 0xd9cabb}, {.4f, 0xfbf4ed}, {.5f, 0xcbb9a8}, {.62f, 0xa08d7d}, {.84f, 0x836f60}, {1, 0xa8937f}};
constexpr Stop kTopD[] = {{0, 0x7f7777}, {.2f, 0x857c79}, {.36f, 0xa69c96}, {.53f, 0xcec5bf}, {.69f, 0xe5ddd8}, {.86f, 0xf6eeee}, {1, 0xfcf7f6}}, kTopL[] = {{0, 0xb6aba2}, {.2f, 0xb8ada2}, {.36f, 0xcbc0b4}, {.53f, 0xe2d7cc}, {.69f, 0xefe5db}, {.86f, 0xf9f0e8}, {1, 0xfef6ee}};
constexpr Stop kArmD[] = {{0, 0xb0a59e}, {.28f, 0xa0938d}, {1, 0x927e70}}, kArmL[] = {{0, 0xded4c9}, {.28f, 0xd3c7bc}, {1, 0xc5b3a1}};
constexpr Stop kLowD[] = {{0, 0x523e33}, {.16f, 0x44322c}, {.45f, 0x392a27}, {1, 0x504140}}, kLowL[] = {{0, 0xb7a799}, {.16f, 0xaa998c}, {.45f, 0xa39386}, {1, 0xb2a296}};
constexpr Stop kPlateD[] = {{0, 0x332a27}, {.22f, 0x211a18}, {1, 0x120e0c}}, kPlateL[] = {{0, 0xfffdf9}, {.3f, 0xfef6ec}, {1, 0xf6e6d4}};
constexpr Stop kCapD[] = {{0, 0x7f7675}, {.16f, 0x847b78}, {.34f, 0x9c928d}, {.54f, 0xb8aea7}, {.74f, 0xcdc4be}, {.9f, 0xddd5cf}, {1, 0xe9e2dd}}, kCapL[] = {{0, 0xb9aea5}, {.16f, 0xbdb2a8}, {.34f, 0xcfc4b9}, {.54f, 0xe3d8cd}, {.74f, 0xf0e6dd}, {.9f, 0xfaf2ea}, {1, 0xfff8f1}};
constexpr Stop kCollarD[] = {{0, 0xf4ece6}, {.12f, 0x9a8d85}, {.38f, 0xefe6df}, {.55f, 0xb0a39a}, {.8f, 0x5f524b}, {1, 0x8a7d75}}, kCollarL[] = {{0, 0xffffff}, {.12f, 0xcbbbac}, {.38f, 0xffffff}, {.55f, 0xd3c4b5}, {.8f, 0x8d7968}, {1, 0xb3a08f}};
constexpr Stop kLipD[] = {{0, 0x000000, 0}, {.3f, 0x000000, .251f}, {.62f, 0xffffff, .078f}, {1, 0xfff0e2, .278f}}, kLipL[] = {{0, 0x6e3c14, .314f}, {.3f, 0x6e3c14, .188f}, {.62f, 0xffffff, .502f}, {1, 0xffffff}};
constexpr Stop kChannelD[] = {{0, 0x030201}, {.5f, 0x0b0705}, {1, 0x17100d}}, kChannelL[] = {{0, 0x453022}, {.5f, 0x5c4434}, {1, 0x765c49}};

// The drawings of web/look/symbol.js, in units of 80 x 28.
constexpr const char* kPlates =
    "M11 .6C8.6 .8 6.6 2.6 4.4 5C2.2 7.4 .7 10.8 .7 14.4C.8 18 3 21 4.7 23.3V11.7C4.7 9.4 6 8.4 8 8.4H19.5C20.5 6.4 22 4 23 2.7C23.7 1.8 24.3 1.1 25 .6ZM10.3 12.5H25.5L23.2 16.4H16C15.2 16.4 14.9 16.8 14.6 17.5L10.4 27.1C8.8 26.8 7 25.6 5.5 24"
    "C6.1 21.8 6.8 19 7.6 16.5L8.7 14C9 13 9.5 12.5 10.3 12.5ZM56.3 .9H70C75 1 79.3 7 79.3 14S75 27.1 70 27.1H56C58 25.8 60 23.2 61.5 20.2H71.3C74.4 20.2 76.2 17.6 76.2 14.4S74.4 8.7 71.3 8.7H61.7C60.4 5.8 59 3.4 57.6 2ZM58.7 12.5H74.7L73.2 15.2"
    "C72.9 15.9 72.4 16.2 71.7 16.2L56.5 16.4Z";
constexpr const char *kTubeOf = "M22 2.9H58L61.5 9V19L56 25.1H15L16 16.4H23L25.5 12.5Z", *kRims = "M23.5 3.1H57M15.5 24.9H56.5";
constexpr const char *kWireA = "M19 10.5H26.5C31.5 10.5 33.5 14 40 14S48.5 17.5 53.5 17.5H61", *kWireB = "M19 17.5H26.5C31.5 17.5 33.5 14 40 14S48.5 10.5 53.5 10.5H61";
constexpr const char* kApart = "M19 10.5H26.5C29 10.5 30.5 11.3 32 12.2M19 17.5H26.5C29 17.5 30.5 16.7 32 15.8M61 10.5H53.5C51 10.5 49.5 11.3 48 12.2M61 17.5H53.5C51 17.5 49.5 16.7 48 15.8";
constexpr const char* kTorn = "M19 10.5H27C30.5 10.5 32 12 33 14.5M19 17.5H26.5C29 17.5 30 18 31.5 19.5M61 10.5H53.5C51 10.5 50 10 48.5 8.5M61 17.5H53C49.5 17.5 48 16 47 13.5";
constexpr const char* kPauseBars = "M37.3 9.5V18.5M42.7 9.5V18.5";

DWORD personal(const wchar_t* what) {
    DWORD v = 1, n = sizeof(v);
    RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize", what, RRF_RT_REG_DWORD, nullptr, &v, &n);
    return v;
}

}  // namespace

const Theme kDark = {
    .dark = true, .ground = 0x000000, .head = kHeadD, .head_line = 0x3d322d, .frame = 0x3a302b, .sheet = kSheetD, .sheet_edge = 0x574a44, .sheet_lit = {0xffecdc, .10f}, .row = 0x2b2320, .line = 0x4d413b, .over = {0xffe2c8, .055f},
    .key = kKeyD, .key_over = kKeyOverD, .key_down = kKeyDownD, .key_edge = 0x0c0807, .key_lit = {0xfff3e8, .34f}, .key_text = 0xfdf6ef, .main_edge = 0x7a430a, .text = 0xf6eee6, .text2 = 0xc6b9ad, .text3 = 0xa19287, .ink_amber = 0xffb858, .hot = 0xffdc9c,
    .bad = 0xff8a74, .focus = 0xffcf87, .well = 0x080504, .well_edge = 0x453a35, .steel = kSteelD, .top = kTopD, .arm = kArmD, .low = kLowD, .face = 0x3a302c, .rim = 0xfdf9f6, .plate = kPlateD, .plate_edge = 0x574a44, .plate_lit = {0xffecdc, .15f}, .plate_row = {0xffffff, .08f}, .cap = kCapD, .collar = kCollarD, .lip = kLipD, .channel = kChannelD, .cap_satin = .05f, .plate_satin = .035f, .grain = 1, .cap_edge = 0x0a0605, .engrave = 0x1a110b, .line_bed = 0x080504,
    .engrave_lit = {0xfff8f0, .302f}, .under = {0x000000, .349f}, .cut_dark = {0x000000, .502f}, .cut_lit = {0xfff0e2, .071f}, .line_lip = {0xfff0e2, .078f},
    .falls = {{7, 12, 0x000000, .38f}, {1, 2, 0x000000, .40f}}, .menu_fall = {12, 17, 0x000000, .80f}};
const Theme kLight = {
    .dark = false, .ground = 0xfaecda, .head = kHeadL, .head_line = 0xe0c8ae, .frame = 0xd9bea2, .sheet = kSheetL, .sheet_edge = 0xd9bea2, .sheet_lit = {0xffffff, 1}, .row = 0xf0dfcb, .line = 0xd5b999, .over = {0x965a28, .07f},
    .key = kKeyL, .key_over = kKeyOverL, .key_down = kKeyDownL, .key_edge = 0xb9997d, .key_lit = {0xffffff, 1}, .key_text = 0x2a190d, .main_edge = 0xa8611a, .text = 0x2a190d, .text2 = 0x5b4535, .text3 = 0x735a47, .ink_amber = 0x934600, .hot = 0x934600,
    .bad = 0xb3260f, .focus = 0x9a4a00, .well = 0xfffefb, .well_edge = 0xcfb296, .steel = kSteelL, .top = kTopL, .arm = kArmL, .low = kLowL, .face = 0x7d6a5c, .rim = 0xffffff, .plate = kPlateL, .plate_edge = 0xd3b696, .plate_lit = {0xffffff, 1}, .plate_row = {0x7a4a20, .12f}, .cap = kCapL, .collar = kCollarL, .lip = kLipL, .channel = kChannelL, .cap_satin = .03f, .plate_satin = 0, .grain = .45f, .cap_edge = 0x7d6957, .engrave = 0x2a190d, .line_bed = 0xd5bda5,
    .engrave_lit = {0xffffff, .702f}, .under = {0x6e3c14, .251f}, .cut_dark = {0x6e3c14, .22f}, .cut_lit = {0xffffff, .753f}, .line_lip = {0xffffff, .816f},
    .falls = {{7, 12, 0x6e3c14, .30f}, {1, 2, 0x6e3c14, .24f}}, .menu_fall = {12, 17, 0x603412, .28f}};

bool windows_is_dark() { return personal(L"AppsUseLightTheme") == 0; }
bool taskbar_is_dark() { return personal(L"SystemUsesLightTheme") == 0; }
bool moves_allowed() {
    BOOL yes = TRUE;
    SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &yes, 0);
    return yes != FALSE;
}

// The resource holds both pictures over each other, lit and dark, two dots for each of the page's header. Each dot of the screen gets the mean of those it stands for.
void draw_mark(draw::Pen& p, float x, float y, float width, bool lit) {
    constexpr int kW = 136, kH = 46;
    const HBITMAP b = static_cast<HBITMAP>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDB_MARK), IMAGE_BITMAP, 0, 0, LR_CREATEDIBSECTION));
    DIBSECTION d{};
    if (b && GetObjectW(b, sizeof(d), &d) == sizeof(d) && d.dsBm.bmBits && d.dsBm.bmWidth == kW && d.dsBm.bmHeight == 2 * kH && d.dsBm.bmBitsPixel == 32) {
        const auto* const dots = static_cast<const unsigned char*>(d.dsBm.bmBits);                   // the lowest row first
        float dpi = 96, same = 96;
        p.rt->GetDpi(&dpi, &same);
        const float k = dpi / 96;
        const int w = std::max(1, static_cast<int>(std::lround(width * k))), h = std::max(1, static_cast<int>(std::lround(width * k * kH / kW)));
        std::vector<unsigned char> to(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
        for (int v = 0; v < h; ++v)
            for (int u = 0; u < w; ++u) {
                const float x0 = static_cast<float>(u) * kW / static_cast<float>(w), x1 = static_cast<float>(u + 1) * kW / static_cast<float>(w), y0 = static_cast<float>(v) * kH / static_cast<float>(h), y1 = static_cast<float>(v + 1) * kH / static_cast<float>(h);
                float sum[4] = {};
                for (int j = static_cast<int>(y0); j < std::min(kH, static_cast<int>(std::ceil(y1))); ++j)
                    for (int i = static_cast<int>(x0); i < std::min(kW, static_cast<int>(std::ceil(x1))); ++i) {
                        const float part = (std::min(x1, static_cast<float>(i + 1)) - std::max(x0, static_cast<float>(i))) * (std::min(y1, static_cast<float>(j + 1)) - std::max(y0, static_cast<float>(j)));
                        const unsigned char* const q = dots + 4 * ((2 * kH - 1 - (lit ? 0 : kH) - j) * kW + i);
                        for (int c = 0; c < 4; ++c) sum[c] += part * q[c];
                    }
                for (int c = 0; c < 4; ++c) to[4 * (static_cast<size_t>(v) * static_cast<size_t>(w) + static_cast<size_t>(u)) + static_cast<size_t>(c)] = static_cast<unsigned char>(std::lround(sum[c] / ((x1 - x0) * (y1 - y0))));
            }
        ComPtr<ID2D1Bitmap> picture;
        const D2D1_BITMAP_PROPERTIES how = {{DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED}, dpi, dpi};
        if (SUCCEEDED(p.rt->CreateBitmap({static_cast<UINT32>(w), static_cast<UINT32>(h)}, to.data(), static_cast<UINT32>(w) * 4, &how, &picture))) {
            const float left = std::round(x * k) / k, top = std::round(y * k) / k;
            p.rt->DrawBitmap(picture.Get(), {left, top, left + static_cast<float>(w) / k, top + static_cast<float>(h) / k}, 1, D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR);
        }
    }
    if (b) DeleteObject(b);
}

void draw_symbol(draw::Pen& p, const Theme& t, State state, float x, float y, float width, float done) {
    const draw::Pen::Moved here(p, x, y, width / 80);
    const float thick = width < 60 ? 2.6f : 1.9f;
    const auto wire = [&](const char* d, unsigned rgb, float w) { p.stroke(p.path(d, false), p.ink(rgb), w); };
    const auto both = [&](unsigned rgb, float w) { wire(kWireA, rgb, w), wire(kWireB, rgb, w); };
    const auto glow = [&](float rx, float ry, float a) { p.pool(40, 14, rx, ry, {{0, 0xffb43e, .85f * a}, {.45f, 0xf08c1c, .35f * a}, {1, 0xb45c10, 0}}); };
    p.rt->FillGeometry(p.path(kTubeOf), p.ink(kGlass));
    p.stroke(p.path(kRims, false), p.ink(0xb9aea6, .6f), 1);
    switch (state) {
        case State::Working:
            glow(26, 13, 1);
            both(0xffab30, thick + 1.2f);
            both(0xfff1c9, thick * .55f);
            p.pool(40, 14, 12, 4.6f, {{0, 0xffffff}, {.4f, 0xfff6d8}, {.68f, 0xffd36a, .8f}, {1, 0xffa62e, 0}});
            break;
        case State::Ready:
            glow(18, 9, .34f);
            both(0xd08a35, thick);
            p.rt->FillEllipse({{40, 14}, 4.5f, 2.4f}, p.ink(0xffd596));
            break;
        case State::Loading:
        case State::Updating: {                               // the light comes in from both ends and meets in the middle
            wire(kApart, 0x5d514a, thick);
            const float part = std::clamp(done, 0.f, 1.f) / 2;
            for (const auto& [rgb, w] : {std::pair{0xffab30u, thick + .6f}, {0xfff1c9u, thick * .5f}})
                for (const char* d : {kWireA, kWireB}) {
                    p.stroke_part(p.path(d, false), p.ink(rgb), w, 0, part);
                    p.stroke_part(p.path(d, false), p.ink(rgb), w, 1 - part, 1);
                }
            break;
        }
        case State::Unloading: both(0x8a5a24, thick); break;
        case State::Paused:
            wire(kApart, 0x9a8c82, thick);
            wire(kPauseBars, 0xf3e2cc, 2.6f);
            break;
        case State::Failed: wire(kTorn, 0xff6a50, thick + .3f); break;
        case State::Ended:
        case State::Starting: wire(kApart, 0x6e645d, thick); break;
        default: wire(kApart, 0x9a8c82, thick); break;
    }
    if (state == State::Ended) p.rt->FillGeometry(p.path(kPlates), p.ink(0x857b74));
    else p.rt->FillGeometry(p.path(kPlates), p.down(.6f, 27.1f, t.steel).Get());
}

Fade light_of(size_t part) {
    static constexpr Stop kWeights[] = {{0, 0xffe2a4}, {.2f, 0xffb443}, {.6f, 0xf4951f}, {1, 0xc26a0e}}, kKv[] = {{0, 0xfffaf0}, {.4f, 0xffe9c4}, {1, 0xdcb883}}, kBuffers[] = {{0, 0xbcaea3}, {.5f, 0x94867b}, {1, 0x6a5d55}},
                          kCache[] = {{0, 0xe2c69b}, {.5f, 0xc09a63}, {1, 0x87693f}}, kOthers[] = {{0, 0x5f554f}, {1, 0x453c38}};
    static constexpr Fade kAll[] = {kWeights, kKv, kBuffers, kCache, kOthers};
    return kAll[std::min<size_t>(part, 4)];
}

void draw_memory(draw::Pen& p, const Theme& t, const Parts& of, double total, float x, float y, float w, float h) {
    const float cap = h * .55f, lean = h * kLean;
    const auto body = draw::plate(x, y, w, h, std::min(5.f, h * .4f));
    const draw::Pen::Inside in(p, body.Get());
    p.rt->FillRectangle({x, y, x + w, y + h}, p.down(y, y + h, {{0, 0x5b5350}, {.16f, 0x14100d}, {.7f, 0x080504}, {1, 0x3a302b}}).Get());
    if (total > 0) {
        float at = x + cap;
        const double parts[] = {of.weights, of.kv, of.buffers, of.cache, of.others};
        for (size_t i = 0; i < 5; ++i) {
            const float e = static_cast<float>(std::max(0.0, parts[i]) / total) * (w - 2 * cap);
            if (e > .4f) {
                const float to = std::max(at + 1.2f, at + e - 1.2f);
                p.rt->FillGeometry(draw::Track(true).M(at + lean / 2, y + 1.5f).H(to + lean / 2).L(to - lean / 2, y + h - 1.5f).H(at - lean / 2).Z().done(), p.down(y + 1.5f, y + h - 1.5f, light_of(i)).Get());
            }
            at += e;
        }
    }
    const float end = cap * .9f;                              // the steel ends, cut with the slant of the wordmark
    const auto steel = p.down(y, y + h, t.steel);
    p.rt->FillGeometry(draw::Track(true).M(x, y).H(x + end + lean / 2).L(x + end - lean / 2, y + h).H(x).Z().done(), steel.Get());
    p.rt->FillGeometry(draw::Track(true).M(x + w, y + h).H(x + w - end - lean / 2).L(x + w - end + lean / 2, y).H(x + w).Z().done(), steel.Get());
    p.rt->FillRectangle({x, y, x + w, y + h * .4f}, p.ink(0xffffff, .125f));                         // light on the glass
}

void draw_key(draw::Pen& p, const Theme& t, float x, float y, float w, float h, const std::wstring& text, const KeyLook& how) {
    if (how.rests) {                                          // only its edge, and the word
        p.rt->DrawRoundedRectangle({{x + .5f, y + .5f, x + w - .5f, y + h - .5f}, how.corner - .5f, how.corner - .5f}, p.ink(t.line), 1);
        p.write(text, x + w / 2, y + h / 2 + how.size * .344f, {.font = draw::Font::Medium, .size = how.size, .rgb = t.text2, .side = draw::Words::Middle, .on_line = true});
        return;
    }
    const D2D1_ROUNDED_RECT body = {{x, y, x + w, y + h}, how.corner, how.corner}, edge = {{x + .5f, y + .5f, x + w - .5f, y + h - .5f}, how.corner - .5f, how.corner - .5f};
    p.rt->FillRoundedRectangle(body, p.down(y, y + h, how.main ? (how.down ? Fade(kMainDown) : how.over ? Fade(kMainOver) : Fade(kMainKey)) : how.down ? t.key_down : how.over ? t.key_over : t.key).Get());
    p.rt->DrawRoundedRectangle(edge, p.ink(how.main ? t.main_edge : t.key_edge), 1);
    if (!how.down) p.rt->DrawLine({x + how.corner, y + 1.5f}, {x + w - how.corner, y + 1.5f}, how.main ? p.ink(0xffffff, .7f) : p.ink(t.key_lit.rgb, t.key_lit.a), 1);
    p.write(text, x + w / 2, y + h / 2 + how.size * .344f + (how.down ? 1 : 0), {.font = how.main ? draw::Font::Strong : draw::Font::Medium, .size = how.size, .rgb = how.main ? 0x241202 : t.key_text, .side = draw::Words::Middle, .on_line = true});
    if (how.focus) p.rt->DrawRoundedRectangle({{x - 2, y - 2, x + w + 2, y + h + 2}, how.corner + 2, how.corner + 2}, p.ink(t.focus), 2);
}

}  // namespace bfuzed::studio
