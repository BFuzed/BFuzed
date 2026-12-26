// The symbol in full, as the interface has it in web/look/symbol-large.js: two caps of satin steel, a glass, and the wires in it. Only cold: this program draws it large when no page can be there, and then
// nothing works that could light it.
#include "look.hpp"

namespace bfuzed::studio {
namespace {
using draw::Stop;

struct Metal { Fade plate, arm, stem, low, facet_left, facet_right; unsigned line, line_low, face; };

constexpr Stop kPlateD[] = {{0, 0x7f7777}, {.1f, 0x7f7776}, {.2f, 0x857c79}, {.36f, 0xa69c96}, {.53f, 0xcec5bf}, {.69f, 0xe5ddd8}, {.86f, 0xf6eeee}, {1, 0xfcf7f6}}, kPlateL[] = {{0, 0xb6aba2}, {.1f, 0xb3a89f}, {.2f, 0xb8ada2}, {.36f, 0xcbc0b4}, {.53f, 0xe2d7cc}, {.69f, 0xefe5db}, {.86f, 0xf9f0e8}, {1, 0xfef6ee}};
constexpr Stop kArmD[] = {{0, 0xb0a59e}, {.28f, 0xa0938d}, {.75f, 0x8f807a}, {1, 0x927e70}}, kArmL[] = {{0, 0xded4c9}, {.28f, 0xd3c7bc}, {.75f, 0xc7b9ad}, {1, 0xc5b3a1}};
constexpr Stop kStemD[] = {{0, 0x342a28}, {.2f, 0x322723}, {.38f, 0x3e2f26}, {.55f, 0x573e2d}, {.75f, 0x71523d}, {1, 0x86706c}}, kStemL[] = {{0, 0xa19286}, {.2f, 0x97887b}, {.38f, 0x9c8b7c}, {.55f, 0xa89381}, {.75f, 0xb7a08c}, {1, 0xc6b3a4}};
constexpr Stop kLowD[] = {{0, 0x523e33}, {.16f, 0x44322c}, {.45f, 0x392a27}, {.75f, 0x3c2a2a}, {1, 0x504140}}, kLowL[] = {{0, 0xb7a799}, {.16f, 0xaa998c}, {.45f, 0xa39386}, {.75f, 0xa49387}, {1, 0xb2a296}};
constexpr Stop kFacetLeftD[] = {{0, 0x6c6462}, {.22f, 0x5d5654}, {.34f, 0xa49b9d}, {.44f, 0x575655}, {.55f, 0x2a2b2b}, {.7f, 0x171416}, {.85f, 0x232222}, {1, 0x2e2a29}};
constexpr Stop kFacetLeftL[] = {{0, 0xc6b8ab}, {.22f, 0xbcaea1}, {.34f, 0xf4ece5}, {.44f, 0xc0b2a6}, {.55f, 0x968678}, {.7f, 0x7d6d61}, {.85f, 0x8d7d70}, {1, 0xa29183}};
constexpr Stop kFacetRightD[] = {{0, 0x4d4744}, {.2f, 0x8a7f7b}, {.33f, 0xd8cfcc}, {.4f, 0x8f8581}, {.68f, 0x7c6e6a}, {.8f, 0x40352f}, {1, 0x2a2322}};
constexpr Stop kFacetRightL[] = {{0, 0xbdaea1}, {.2f, 0xdccfc3}, {.33f, 0xfffaf5}, {.4f, 0xd3c5b8}, {.68f, 0xb5a395}, {.8f, 0x8d7b6e}, {1, 0x86756a}};
constexpr Metal kDarkMetal = {kPlateD, kArmD, kStemD, kLowD, kFacetLeftD, kFacetRightD, 0xfdf9f6, 0x9a857b, 0x3a302c}, kLightMetal = {kPlateL, kArmL, kStemL, kLowL, kFacetLeftL, kFacetRightL, 0xffffff, 0xd8c7b7, 0x7d6a5c};

// 800 x 278 units, traced from the original.
constexpr const char* kBodies = "M110 6.2C86 8 66 26 44 50C22 74 7 108 7.2 144C7.6 180 34 226 66 254C82 266 92 270.4 108 270.4H130C137 268 143 262 147 251L208 92L262.5 30L269.9 29C268 14 262 6.2 254 6.2ZM563 8.5H700C745 10 791 70 792.6 139C793 214 742 268 700 270.4H560C552 268 548 260 546.7 251.7L607.9 198V92L543.4 29.5C544 18 551 8.5 563 8.5Z";
constexpr const char *kHoleL = "M40 270V86H208L262 30H352V250H147L130 270.4Z", *kHoleR = "M608 80H800V270H560L458 250V30H543Z", *kGround = "M208 29.5H674V250H162Q148 250 152 236L208 92Z";
constexpr const char* kPlateLeft = "M110 7C92 9 76 25 66 37.6C57 52 50.6 70 49.7 91.4C56 86.5 66 83.9 79.8 83.9H195.5C205 64 219 40 230.4 26.8C237 18 243 11.5 249.3 7Z";
constexpr const char* kFacetLeft = "M110 6.2C86 8 66 26 44 50C22 74 7 108 7.2 144C7.4 178 24 206 45.7 233V116.5C45.7 106 47 97 49.7 91.4C50.6 70 57 52 66 37.6C76 25 92 9 110 7Z";
constexpr const char* kUnderLeft = "M195.5 83.5L208 91.8V92.6H52C57 86.5 66 83.9 79.8 83.9Z";
constexpr const char* kMouthLeft = "M249.3 7C252 6 254 6 255.6 6.2C263 8 268.5 17 269.9 29.5L257.3 30.1C240 36 226 55 208 91.5L195.5 83.2C205 64 219 40 230.4 26.8C237 18 243 11.5 249.3 7Z";
constexpr const char* kArmLeft = "M103.2 125.6H254.6L231.3 164H160.5C152 164 149 167 146.2 173L142 164.5H76.2L87 139.8C90.5 131 95 125.6 103.2 125.6Z";
constexpr const char* kStemLeft = "M76.2 164.9L146 163.8L160 164C152 164 149 168 146.2 175.7L128.2 215.2L104.5 270.4C88 268 70 256 54.7 240.3C61 218 68 190 76.2 164.9Z";
constexpr const char* kWallLeft = "M160.5 164H175L146.2 226L130 270.4H104.5L128.2 215.2L146.2 175.7C149 168 152 164 160.5 164Z";
constexpr const char* kPlateRight = "M563 9.5H700.3C722 10 738 28 747 46.6C752 60 755 74 757 86.9H616.9C604 58 590 34 576.6 20.6C572 15.5 568 12 563 9.5Z";
constexpr const char* kFacetRight = "M700 8.5C745 10 791 70 792.6 125C789 108 777 90 757 86.9C755 74 752 60 747 46.6C738 28 722 10 700.3 9.2Z";
constexpr const char* kUnderRight = "M616.9 86.2H757C772 88.5 782 97 788 108C778 98 768 92.8 752 92.8H608.9Z";
constexpr const char* kMouthRight = "M563 9.2C560 8 558 8 556.8 8C549 11 544 19 543.4 29.5L556.8 30.8C576 38 592 60 608.9 92L616.9 86C604 58 590 34 576.6 20.6C572 15.5 568 12 563 9.2Z";
constexpr const char* kArmRight = "M587.3 125.5H747.8L732.6 153.3C729 160 724 162.4 716.4 162.4L564.9 164Z";
constexpr const char* kLowRight = "M615.5 202.6H740C745 202.4 750 202.2 754.1 201.2C752 222 743 244 724 262C716 268 708 270.4 700 270.4H560C580 258 600 232 615.5 202.6Z";
constexpr const char* kFacetLow = "M754.1 201.2C772 196 786 180 791 164C784 222 740 268 700 270.4C708 270.4 716 268 724 262C743 244 752 222 754.1 201.2Z";
constexpr const char* kMouthLow = "M607.9 198.1L615.5 202.6C600 232 580 258 560 270.4C552 268 547.5 261 546.7 251.7L555 253.7C576 247 592 226 607.9 198.1Z";
constexpr const char* kSeams = "M288 57C277 76 266 100 262 124M282 174L258 237M524.6 56.4C536 76 548 108 553 141M524.6 177.5L543.4 233L560 206L576 165";
constexpr const char* kEnds = "M176 105H262C290 105 306 113 326 122M622 105H552C524 105 508 113 488 122M176 173H262C290 173 306 165 326 156M622 173H552C524 173 508 165 488 156";
constexpr const char* kTorn = "M176 105H262C296 105 318 117 334 143M622 105H552C518 105 496 117 480 131M176 173H262C296 173 318 161 334 147M622 173H552C518 173 496 161 480 135";

}  // namespace

void draw_symbol_large(draw::Pen& p, const Theme& t, State state, float x, float y, float width) {
    const Metal& m = t.dark ? kDarkMetal : kLightMetal;
    const draw::Pen::Moved here(p, x, y, width / 800);
    const auto fill = [&](const char* d, ID2D1Brush* b) { p.rt->FillGeometry(p.path(d), b); };
    const auto metal = [&](const char* d, float y0, float y1, Fade f) { fill(d, p.down(y0, y1, f).Get()); };
    const auto line = [&](const char* d, unsigned rgb, float w, float a = 1) { p.stroke(p.path(d, false), p.ink(rgb, a), w); };
    const auto edge = [&](const char* d, float w, float a = 1) { p.stroke(p.path(d, false), p.down(7, 240, {{0, m.line, a}, {.35f, m.line, a}, {.6f, t.dark ? 0xb9a7a2u : 0xefe4d9u, a}, {1, m.line_low, a}}).Get(), w); };

    // behind the glass: the hollow of both caps, dark in both themes
    fill(kGround, p.ink(kGlass));
    {
        const draw::Pen::Inside in(p, p.path(kBodies));
        fill(kHoleL, p.across(44, 320, {{0, 0x0c0907}, {.42f, 0x150e09}, {.7f, 0x150e09, .5f}, {1, 0x150e09, 0}}).Get());
        fill(kHoleR, p.across(490, 740, {{0, 0x150e09, 0}, {.3f, 0x150e09, .5f}, {.58f, 0x150e09}, {1, 0x0c0907}}).Get());
    }
    {
        // the glass fades into the caps on both sides
        const auto fade = p.across(172, 634, {{0, 0xffffff, 0}, {.1515f, 0xffffff}, {.8485f, 0xffffff}, {1, 0xffffff, 0}});
        p.rt->PushLayer(D2D1::LayerParameters({172, 29.5f, 634, 250}, nullptr, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1::IdentityMatrix(), 1, fade.Get()), nullptr);
        p.rt->FillRectangle({172, 29.5f, 634, 250}, p.down(29.5f, 250, {{0, 0xefe9e6, .95f}, {.012f, 0xcfcac9, .85f}, {.045f, 0xa39d9b, .66f}, {.08f, 0x5f5957, .6f}, {.112f, 0x332e2c, .6f}, {.118f, 0xa39c99, .6f}, {.127f, 0x57504d, .34f}, {.2f, 0x2f2824, .3f}, {.36f, 0x120d0a, .1f}, {.55f, 0x0a0705, 0},
                                                                                         {.72f, 0x1d1613, .16f}, {.84f, 0x4b423f, .34f}, {.925f, 0xaaa29f, .5f}, {.938f, 0xe2dcd9, .8f}, {.944f, 0x4e4645, .7f}, {.975f, 0x6d6568, .66f}, {.992f, 0x2f2a2b, .8f}, {1, 0x8b8385, .9f}}).Get());
        p.rt->PopLayer();
    }
    line(kSeams, 0xe0b98c, 1.1f, .42f);
    if (state == State::Failed || state == State::Ended) {
        line(kTorn, 0xff6a50, 14, .10f);
        line(kTorn, 0xff6a50, 8, .16f);
        line(kTorn, 0xff6a50, 3.4f);
        for (const D2D1_POINT_2F c : {D2D1_POINT_2F{334, 143}, {334, 147}, {480, 131}, {480, 135}}) p.rt->FillEllipse({c, 4.5f, 4.5f}, p.ink(0xff8a70));
    } else {
        line(kEnds, 0x8a7d74, 2.6f);
    }

    // the left cap
    fill(kWallLeft, p.ink(0x150e09));
    metal(kFacetLeft, 6, 250, m.facet_left);
    metal(kPlateLeft, 7, 84, m.plate);
    fill(kUnderLeft, p.ink(m.face, .5f));
    fill(kMouthLeft, p.ink(m.face));
    line("M249.3 7.5C243 11.5 237 18 230.4 26.8C219 40 205 64 195.5 83", 0x0d0806, 1.6f, .75f);
    edge("M110 7.6H246", 1.8f, .85f);
    line("M110 7C92 9 76 25 66 37.6C57 52 50.6 70 49.7 91.4", m.line, 2, .92f);
    edge("M194 84H79.8C66 84 57 87.5 51.5 95C47 101 45.7 108 45.7 116.5V232", 1.8f);
    metal(kStemLeft, 164, 270, m.stem);
    metal(kArmLeft, 125, 164, m.arm);
    line("M76.2 164.9L87 139.8", m.line, 1.2f, .5f);
    line("M76.2 165L152 163.8", m.line, 1.1f, .5f);
    edge("M76.2 165C68 190 61 218 54.7 240.3", 1.3f, .8f);
    line("M85.5 143L87 139.8C90.5 131 95 125.6 103.2 125.6H253", m.line, 2, .9f);
    line("M254 126L231.3 164H160.5C152 164 149 168 146.2 175.7L128.2 215.2L105 269.5", m.line, 1.2f, .35f);

    // the right one
    metal(kFacetRight, 8, 270, m.facet_right);
    metal(kFacetLow, 8, 270, m.facet_right);
    metal(kPlateRight, 7, 84, m.plate);
    fill(kUnderRight, p.ink(m.face, .5f));
    fill(kMouthRight, p.ink(m.face));
    fill(kMouthLow, p.ink(m.face));
    edge("M563 9.8H700", 1.8f, .85f);
    line("M700.3 9.5C722 10 738 28 747 46.6C752 60 755 74 757 86.9", m.line, 2, .92f);
    edge("M617 86.5H757C774 89 786 102 790 118", 1.8f);
    line("M563 9.5C568 12 572 15.5 576.6 20.6C590 34 604 58 616.9 86", m.line, 1, .4f);
    metal(kLowRight, 202, 270, m.low);
    metal(kArmRight, 125, 164, m.arm);
    line("M587.3 125.5H747.8L732.6 153.3C729 160 724 162.4 716.4 162.4L640 163.2", m.line, 1.8f, .95f);
    line("M587.3 125.5L564.9 164L650 163.2", m.line, 1.2f, .35f);
    line("M754.1 201.2C752 222 743 244 724 262", m.line, 1.2f, .55f);
    line("M616 202.6H740C764 202 784 188 790.5 166", m.line, 1.5f, .55f);
}

}  // namespace bfuzed::studio
