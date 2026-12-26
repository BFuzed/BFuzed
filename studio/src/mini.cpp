#include "mini.hpp"

#include <dwmapi.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace bfuzed::studio {
namespace {
constexpr const wchar_t *kClass = L"BFuzed.Mini", *kShadeClass = L"BFuzed.MiniShadow";
constexpr UINT_PTR kSoon = 1, kLeaves = 2, kMoves = 3;
constexpr ULONGLONG kBeat_ms = 1100, kBetween_ms = 250;       // a second and a little: the pulse of the server is expected before; four pictures a second at most, whatever happens
constexpr ULONGLONG kTurns_ms = 200;                          // the light in a ring, until it is where its figure says
constexpr float kStep = .06f;                                 // of a ring: a smaller step it takes in one picture, together with its figure
constexpr UINT kPressed = WM_APP + 1;                         // by a screen reader: w = the key
constexpr ULONGLONG kAppears_ms = 160, kGoes_ms = 100, kFlare_ms = 560, kLight_ms = 400;
constexpr float kMargin = 12, kCatch = 8;                     // of the edges of the screen, and how near it is drawn there
constexpr float kPull = 5;                                    // so much of the upper and the lower edge can be pulled

MiniForm form_of(const std::string& s) { return s == "small" ? MiniForm::Small : s == "large" ? MiniForm::Large : MiniForm::Medium; }
const char* name_of(MiniForm f) { return f == MiniForm::Small ? "small" : f == MiniForm::Large ? "large" : "medium"; }

// Figures move together, once a second. What happens is drawn at once, by the rule of the page (web/base/store.js): another state, a request that comes, goes or begins its reply, a gigabyte that is taken or
// given back.
bool happens(const MiniSays& was, const MiniSays& now) {
    const auto memory = [](const MiniSays& s) {
        std::vector<long> all;
        for (const MiniSays::Bar& c : s.cards) all.push_back(std::lround((c.parts.ours() + c.parts.others) / (1 << 30)));
        return all;
    };
    const auto requests = [](const MiniSays& s) {
        std::wstring all = s.more;
        for (const MiniSays::Row& r : s.rows) all += L"|" + std::to_wstring(r.kind) + r.who + (r.what.rfind(L"prefill", 0) == 0 ? L" reads" : L"");
        return all;
    };
    return was.state != now.state || was.dim != now.dim || was.downloading != now.downloading || was.key != now.key || was.model != now.model || was.say != now.say || was.wrong != now.wrong || !(was.lamps == now.lamps) ||
           memory(was) != memory(now) || requests(was) != requests(now);
}

RECT work_at(const RECT& r) {
    MONITORINFO m{};
    m.cbSize = sizeof(m);
    GetMonitorInfoW(MonitorFromRect(&r, MONITOR_DEFAULTTONEAREST), &m);
    return m.rcWork;
}

float ease(float t) { return 1 - (1 - t) * (1 - t) * (1 - t); }
float since(ULONGLONG begin, ULONGLONG length) { return std::min(1.f, static_cast<float>(GetTickCount64() - begin) / static_cast<float>(length)); }

// Where one side stands after the screen has changed: as far from the nearer edge as before.
LONG kept(LONG at, LONG length, LONG a, LONG b, LONG new_a, LONG new_b) { return at - a <= b - at - length ? new_a + (at - a) : new_b - (b - at); }

bool pulls(int code) { return code == HTTOP || code == HTBOTTOM; }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- there and gone

void Mini::open(const Options& o, const Theme& t) {
    if (window_ || !draw::kit().open()) return;
    static const ATOM known = [this] {
        WNDCLASSEXW c{};
        c.cbSize = sizeof(c);
        c.lpfnWndProc = hear;
        c.hInstance = inst_;
        c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        c.lpszClassName = kClass;
        RegisterClassExW(&c);
        c.lpfnWndProc = DefWindowProcW;
        c.lpszClassName = kShadeClass;
        return RegisterClassExW(&c);
    }();
    if (!known) return;
    options_ = o;
    theme_ = &t;
    form_ = form_of(o.mini_size);
    aside_ = painted_ = false;
    filled_ = nullptr;
    hand_ = {};
    light_to_ = -1;
    comes_ = false;
    turned_at_ = 0;
    ring_from_.clear();
    reader_.says = [this] { return spoken(); };
    reader_.presses = [this](int k) { PostMessageW(window_, kPressed, static_cast<WPARAM>(k), 0); };

    const Place p = places_.mini();
    RECT r = {p.x, p.y, p.x + std::max(p.w, 1), p.y + std::max(p.h, 1)};
    if (!p.known()) GetWindowRect(GetDesktopWindow(), &r), r.right = r.left + 1, r.bottom = r.top + 1;
    const DWORD more = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    // the shadow owns the window: so it always lies below it, wherever the two go
    shade_window_ = CreateWindowExW(more | WS_EX_TRANSPARENT, kShadeClass, L"", WS_POPUP, r.left, r.top, 1, 1, nullptr, nullptr, inst_, nullptr);
    window_ = CreateWindowExW(more, kClass, L"BFuzed", WS_POPUP, r.left, r.top, 1, 1, shade_window_, nullptr, inst_, this);
    if (!window_) return destroy();
    if (!p.known()) {
        fit(r);
        const SIZE s = dots();
        const POINT at = first_place(s);
        r = {at.x, at.y, at.x + s.cx, at.y + s.cy};
    }
    settle(r);
    styles();
    appeared_ = moves_allowed() ? GetTickCount64() : 0;
    if (appeared_) SetTimer(window_, kMoves, 15, nullptr);
    opened_at_ = GetTickCount64();                            // (there is a picture with the first show())
    ShowWindow(shade_window_, SW_SHOWNOACTIVATE);
    ShowWindow(window_, SW_SHOWNOACTIVATE);
    if (seen) seen(true);
}

void Mini::close() {
    if (!window_) return;
    remember();
    if (painted_ && is_seen() && moves_allowed()) {
        const ULONGLONG begin = GetTickCount64();
        const float full = opacity();
        for (float t = 0; t < 1; t = since(begin, kGoes_ms)) {                                        // a tenth of a second in which nothing else has to be heard
            sheet_.show(window_, full * (1 - t));
            shade_.show(shade_window_, full * (1 - t));
            DwmFlush();
        }
    }
    destroy();
    if (seen) seen(false);
}

void Mini::destroy() {
    reader_.gone();
    const HWND w = std::exchange(window_, nullptr), s = std::exchange(shade_window_, nullptr);
    if (w) DestroyWindow(w);
    if (s) DestroyWindow(s);
    picture_.let_go();
    sheet_.let_go();
    shade_.let_go();
    shade_theme_ = nullptr;
    words_ = {};
}

// In the corner beside the clock, where nothing that one presses all the time lies.
POINT Mini::first_place(SIZE s) const {
    RECT r{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &r, 0);
    return {r.right - s.cx - px(kMargin), r.bottom - s.cy - px(kMargin)};
}

void Mini::remember() {
    const SIZE s = dots();
    places_.mini({at_.x, at_.y, s.cx, s.cy, false});
}

// ---------------------------------------------------------------------------------------------------------------- what is set

// Pinned it lies above everything, is in no list of windows and takes no focus. Not pinned it is a window like others: Alt Tab finds it, Tab goes through its keys.
void Mini::styles() {
    if (!window_) return;
    const LONG_PTR now = GetWindowLongPtrW(window_, GWL_EXSTYLE);
    LONG_PTR want = now & ~static_cast<LONG_PTR>(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT);
    if (options_.mini_top) want |= WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    if (options_.mini_through) want |= WS_EX_TRANSPARENT;
    if (want != now) SetWindowLongPtrW(window_, GWL_EXSTYLE, want);
    const HWND where = options_.mini_top ? HWND_TOPMOST : HWND_NOTOPMOST;
    for (const HWND w : {shade_window_, window_}) SetWindowPos(w, where, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    hand_.pinned = options_.mini_top;
}

void Mini::options(const Options& o) {
    const Options was = std::exchange(options_, o);
    if (!window_) return;
    if (o.mini_top != was.mini_top || o.mini_through != was.mini_through) styles();
    if (o.mini_steps_aside != was.mini_steps_aside && filled_) full_screen(true, filled_);
    if (o.mini_size != was.mini_size) resize(cards_);
    else paint();
}

void Mini::look(const Theme& t) {
    if (&t == theme_) return;
    theme_ = &t;
    paint();
}

void Mini::fit(const RECT& where) {
    scale_ = static_cast<float>(GetDpiForWindow(window_)) / 96;
    const RECT a = work_at(where);
    form_ = form_of(options_.mini_size);
    if (dots().cy > a.bottom - a.top) form_ = MiniForm::Medium;
}

RECT Mini::rect() const {
    const SIZE s = dots();
    return {at_.x, at_.y, at_.x + s.cx, at_.y + s.cy};
}

// The size that belongs where it stands. At the right or at the lower edge of the screen it keeps that edge. True: the size is another one.
bool Mini::settle(const RECT& stood) {
    const SIZE was = dots();
    fit(stood);
    const RECT work = work_at(stood);
    const LONG near_ = px(2 * kMargin);
    const bool right = work.right - stood.right <= near_ && stood.left - work.left > near_, low = work.bottom - stood.bottom <= near_ && stood.top - work.top > near_;
    const SIZE s = dots();
    const LONG x = right ? stood.right - s.cx : stood.left, y = low ? stood.bottom - s.cy : stood.top;
    const RECT v = visible({x, y, x + s.cx, y + s.cy}, s.cx, s.cy);
    at_ = {v.left, v.top};
    work_ = work_at(v);
    return s.cx != was.cx || s.cy != was.cy;
}

void Mini::anew() {
    painted_ = false;
    turned_at_ = 0;
    paint();
    if (seen) seen(is_seen());
}

void Mini::resize(size_t cards) {
    const RECT stood = rect();
    cards_ = cards;
    settle(stood);
    anew();
    remember();
}

void Mini::full_screen(bool begins, HMONITOR where) {
    filled_ = begins ? where : nullptr;
    if (!window_) return;
    const bool aside = begins && options_.mini_steps_aside && where == MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST);
    if (aside == aside_) return;
    aside_ = aside;
    for (const HWND w : {shade_window_, window_}) ShowWindow(w, aside ? SW_HIDE : SW_SHOWNOACTIVATE);
    if (!aside) paint();
    if (seen) seen(is_seen());
}

void Mini::locked(bool yes) {
    if (yes == locked_) return;
    locked_ = yes;
    if (!window_) return;
    if (!yes) paint();
    if (seen) seen(is_seen());
}

void Mini::screens_changed() {
    if (!window_) return;
    const SIZE s = dots();
    const Place p = places_.mini();
    const RECT work = work_at(rect());
    if (EqualRect(&work, &work_)) return;
    if (p.known() && (p.x != at_.x || p.y != at_.y)) at_ = {p.x, p.y};                                // it has stood on these screens before
    else at_ = {kept(at_.x, s.cx, work_.left, work_.right, work.left, work.right), kept(at_.y, s.cy, work_.top, work_.bottom, work.top, work.bottom)};
    if (settle(rect())) anew();                               // the screen is lower now, or higher again
    else put(at_);
}

// ---------------------------------------------------------------------------------------------------------------- the picture

void Mini::show(const MiniWords& w, bool beat) {
    if (!window_) return;
    if (painted_ && w.says == words_.says) {
        if (beat && gathers_) paint();
        return;
    }
    const MiniSays& s = w.says;
    const bool comes = s.state == State::Loading || s.state == State::Updating, up = s.state == State::Ready || s.state == State::Working;
    const float light = MiniPicture::shine(s);
    if (moves_allowed() && painted_ && is_seen()) {
        if (comes_ && up) flared_ = GetTickCount64();         // the wires have met
        if (light != light_to_ && !comes) light_from_ = hand_.light < 0 ? light_to_ : hand_.light, light_since_ = GetTickCount64();
        // the light in the rings follows; a small step it takes at once: a load that trembles is no movement
        const auto &was = words_.says.rings, &now = s.rings;
        bool turns = !s.dim && was.size() == now.size() && !now.empty();
        float most = 0;
        for (size_t i = 0; turns && i < now.size(); ++i) turns = now[i].word == was[i].word, most = std::max({most, std::abs(now[i].at - was[i].at), std::abs(now[i].second - was[i].second)});
        if (turns && most >= kStep) ring_from_ = turned(), turned_at_ = GetTickCount64();
        if (flared_ || light_since_ || turned_at_) SetTimer(window_, kMoves, 33, nullptr);
    }
    light_to_ = light;
    comes_ = comes;
    if (w.summary != words_.summary) SetWindowTextW(window_, w.summary.c_str());
    const bool at_once = beat || happens(words_.says, s);
    words_ = w;
    if (const size_t n = std::max<size_t>(1, w.says.cards.size()); n != cards_ && !w.says.cards.empty()) return resize(n);
    paint_soon(at_once);
}

void Mini::paint_soon(bool at_once) {
    if (!is_seen()) return;                                   // it is drawn when it comes back
    const ULONGLONG now = GetTickCount64(), gone = now - painted_at_;
    if (!painted_ || now - opened_at_ < 1000 || (at_once && gone >= kBetween_ms)) return paint();     // in the first moment everything it has to say comes one after the other
    if (gathers_ && !at_once) return;
    gathers_ = true;
    SetTimer(window_, kSoon, static_cast<UINT>(at_once ? kBetween_ms - gone : kBeat_ms), nullptr);
}

float Mini::opacity() const {
    const float set = hand_.inside ? 1 : static_cast<float>(std::clamp(options_.mini_opacity, 20, 100)) / 100;
    return appeared_ ? set * ease(since(appeared_, kAppears_ms)) : set;
}

void Mini::paint() {
    if (!window_ || !is_seen() || words_.says.figure.empty()) return;
    KillTimer(window_, kSoon);
    gathers_ = false;
    hand_.light = light_since_ ? light_from_ + (light_to_ - light_from_) * ease(since(light_since_, kLight_ms)) : -1;
    hand_.flare = flared_ ? std::pow(1 - since(flared_, kFlare_ms), 2.f) : 0;
    hand_.turned = turned_at_ ? turned() : std::vector<std::pair<float, float>>();
    const auto draws = [this] { return picture_.draw(sheet_, form_, scale_, *theme_, words_.says, hand_); };
    if (!draws() && !draws()) return;                         // the second time with another device: Windows may have taken away the first
    painted_at_ = GetTickCount64();
    painted_ = true;
    cast();
    put(at_);
}

// The shadow of the outline: made once for a size and a theme.
void Mini::cast() {
    const int air = px(34);
    if (shade_.dots && shade_theme_ == theme_ && shade_air_ == air && shade_.w == sheet_.w + 2 * air && shade_.h == sheet_.h + 2 * air) return;
    if (!shade_.blank(sheet_.w + 2 * air, sheet_.h + 2 * air)) return;
    shade_theme_ = theme_;
    shade_air_ = air;
    for (int y = 0; y < sheet_.h; ++y) memcpy(shade_.dots + static_cast<size_t>(y + air) * static_cast<size_t>(shade_.w) + static_cast<size_t>(air), sheet_.dots + static_cast<size_t>(y) * static_cast<size_t>(sheet_.w), static_cast<size_t>(sheet_.w) * 4);
    const auto dots = [this](draw::Fall f) { return draw::Fall{f.down * scale_, f.soft * scale_, f.rgb, f.a}; };
    const std::vector<unsigned> s = draw::shadows(shade_.dots, shade_.w, shade_.h, {dots(theme_->falls[0]), dots(theme_->falls[1])});
    memcpy(shade_.dots, s.data(), s.size() * 4);
    shade_seen_ = -1;
}

void Mini::put(POINT at, const RECT* only) {
    at_ = at;
    const float o = opacity();
    const int up = appeared_ ? static_cast<int>(px(6) * (1 - ease(since(appeared_, kAppears_ms)))) : 0;
    const POINT window = {at.x, at.y + up}, shade = {at.x - shade_air_, at.y + up - shade_air_};
    if (o != shade_seen_ || shade.x != shade_at_.x || shade.y != shade_at_.y) shade_.show(shade_window_, o, &shade);                         // it is the same, whatever the picture shows
    shade_seen_ = o;
    shade_at_ = shade;
    sheet_.show(window_, o, &window, only);
}

void Mini::step() {
    if (appeared_ && since(appeared_, kAppears_ms) >= 1) appeared_ = 0;
    if (flared_ && since(flared_, kFlare_ms) >= 1) flared_ = 0;
    if (light_since_ && since(light_since_, kLight_ms) >= 1) light_since_ = 0;
    const bool turns = turned_at_ != 0;
    if (turns && since(turned_at_, kTurns_ms) >= 1) turned_at_ = 0;
    if (!appeared_ && !flared_ && !light_since_ && !turned_at_) KillTimer(window_, kMoves);
    if (flared_ || light_since_ || (!appeared_ && !turns)) return paint();
    if (turns && painted_ && is_seen()) {                     // only the rings: the rest of the picture stands
        hand_.turned = turned_at_ ? turned() : std::vector<std::pair<float, float>>();
        if (!picture_.turn(sheet_, words_.says, hand_)) return paint();
        const RECT only = picture_.turned();
        return put(at_, appeared_ ? nullptr : &only);
    }
    put(at_);
}

std::vector<std::pair<float, float>> Mini::turned() const {
    const std::vector<MiniSays::Ring>& to = words_.says.rings;
    std::vector<std::pair<float, float>> r;
    const float t = turned_at_ ? ease(since(turned_at_, kTurns_ms)) : 1;
    for (size_t i = 0; i < to.size(); ++i) {
        const std::pair<float, float> now = {to[i].at, to[i].second}, was = i < ring_from_.size() ? ring_from_[i] : now;
        r.emplace_back(was.first + (now.first - was.first) * t, was.second < 0 || now.second < 0 ? now.second : was.second + (now.second - was.second) * t);
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------- the hand

int Mini::code_at(POINT p) const {
    const SIZE s = dots();
    const float x = static_cast<float>(p.x - at_.x) / scale_, y = static_cast<float>(p.y - at_.y) / scale_;
    if (picture_.at(x, y, hand_.inside) != MiniPicture::None) return HTCLIENT;
    const float left = form_ == MiniForm::Small ? 40.f : 10.f, right = static_cast<float>(s.cx) / scale_ - left;
    if (x > left && x < right && y < kPull) return HTTOP;
    if (x > left && x < right && y > static_cast<float>(s.cy) / scale_ - kPull) return HTBOTTOM;
    return HTCAPTION;
}

std::string Mini::place_at(float x, float y) const {
    switch (form_ == MiniForm::Small ? MiniPicture::Glass : picture_.area(x, y)) {
        case MiniPicture::Requests: return "#activity/requests";
        case MiniPicture::Download: return "#models/downloads";
        case MiniPicture::Wrong: return "#activity/errors";
        case MiniPicture::Today: return "#activity/statistics";
        default: return "#dashboard";
    }
}

void Mini::pointer(POINT p) {
    KillTimer(window_, kLeaves);
    const Spot over = picture_.at(static_cast<float>(p.x - at_.x) / scale_, static_cast<float>(p.y - at_.y) / scale_, true);
    if (hand_.inside && over == hand_.over) return;
    hand_.inside = true;
    hand_.over = over;
    paint();
}

void Mini::leaves() {
    KillTimer(window_, kLeaves);
    if (hand_.focus) return;
    hand_.inside = hand_.down = false;
    hand_.over = MiniPicture::None;
    paint();
}

// The figure of the moment, how full what is, the rings, the requests, the quiet lines; then the keys.
std::vector<Spoken> Mini::spoken() const {
    const MiniSays& s = words_.says;
    std::vector<Spoken> all;
    RECT whole{};
    GetWindowRect(window_, &whole);
    const auto words = [&](std::wstring name) { if (!name.empty()) all.push_back({std::move(name), whole}); };
    const auto with = [](const std::wstring& a, const std::wstring& b, const wchar_t* between) { return a.empty() ? b : b.empty() ? a : a + between + b; };
    words(with(with(s.figure, s.unit, L" "), s.last_figure, L", "));
    words(with(with(s.model, with(s.lossless, s.context, L", "), L", "), s.beside, L", "));
    words(with(s.second, s.second_unit, L" "));
    for (const std::wstring& x : s.say) words(x);
    std::vector<const MiniSays::Bar*> bars;
    for (const MiniSays::Bar& c : s.cards) bars.push_back(&c);
    bars.push_back(&s.ram);
    for (const MiniSays::Bar* const b : bars) {
        if (b->all <= 0) continue;
        std::wstring name = b->name + L" " + b->percent + L", " + b->sum;
        for (const MiniSays::Named& n : b->named) name += L", " + n.word + L" " + n.figure;
        words(std::move(name));
    }
    for (const MiniSays::Ring& r : s.rings)
        if (!r.figure.empty()) words(with(r.word + L" " + r.figure + (r.unit == L"\u00B0" ? L"" : L" ") + r.unit, r.below, L", "));
    for (const MiniSays::Row& r : s.rows) words(with(with(r.who, r.what, L", "), r.kind == MiniSays::Row::Runs && !r.figure.empty() ? r.figure + L" tokens/s" : r.figure, L", "));
    words(s.more);
    for (const auto& line : s.quiet)
        for (const auto& [word, figure] : line) words(with(word, figure, L" "));
    words(s.wrong);
    const auto key = [&](Spot spot, const std::wstring& name, bool switches = false, bool on = false) {
        const D2D1_RECT_F r = picture_.place(spot);
        all.push_back({name, {at_.x + px(r.left), at_.y + px(r.top), at_.x + px(r.right), at_.y + px(r.bottom)}, spot, switches, on, hand_.focus == spot});
    };
    key(MiniPicture::Sun, theme_->dark ? L"Switch to light theme" : L"Switch to dark theme");
    key(MiniPicture::Pin, L"Always on top", true, options_.mini_top);
    key(MiniPicture::Open, L"Open BFuzed");
    key(MiniPicture::Close, L"Close");
    if (!s.key.empty() && form_ != MiniForm::Small) key(MiniPicture::Key, s.key);
    return all;
}

void Mini::press(Spot s) {
    switch (s) {
        case MiniPicture::Sun: switches_theme(); break;
        case MiniPicture::Pin: sets("mini-top", options_.mini_top ? "false" : "true"); break;
        case MiniPicture::Open: opens(""); break;
        case MiniPicture::Close: presses(Act::MiniClose, ""); break;
        case MiniPicture::Key: presses(words_.act, words_.with); break;
        default: break;
    }
}

// The upper or the lower edge follows the pointer in steps: the size whose height is nearest.
void Mini::pull(POINT p) {
    const SIZE now = dots();
    const float high = static_cast<float>(pulled_ == HTTOP ? at_.y + now.cy - p.y : p.y - at_.y) / scale_;
    MiniForm f = form_;
    for (const MiniForm x : {MiniForm::Small, MiniForm::Medium, MiniForm::Large})
        if (std::abs(MiniPicture::size(x, cards_).height - high) < std::abs(MiniPicture::size(f, cards_).height - high) && px(MiniPicture::size(x, cards_).height) <= work_.bottom - work_.top) f = x;
    if (f == form_) return;
    form_ = f;
    const SIZE s = dots();
    if (pulled_ == HTTOP) at_.y += now.cy - s.cy;
    anew();
}

LRESULT CALLBACK Mini::hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
    Mini* const me = reinterpret_cast<Mini*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    return me && me->window_ == h ? me->on(m, w, l) : DefWindowProcW(h, m, w, l);
}

LRESULT Mini::on(UINT m, WPARAM w, LPARAM l) {
    const POINT p = {GET_X_LPARAM(l), GET_Y_LPARAM(l)};
    const auto on_screen = [&] { POINT s = p; ClientToScreen(window_, &s); return s; };
    const auto track = [this](DWORD more) {
        TRACKMOUSEEVENT t{sizeof(t), TME_LEAVE | more, window_, 0};
        TrackMouseEvent(&t);
    };
    switch (m) {
        case WM_NCHITTEST: return code_at(p);
        case WM_SETCURSOR:
            if (pulls(LOWORD(l))) return SetCursor(LoadCursorW(nullptr, IDC_SIZENS)), TRUE;
            break;
        case WM_MOUSEACTIVATE:
            if (options_.mini_top) return MA_NOACTIVATE;
            break;
        case WM_NCMOUSEMOVE:
            pointer(p);
            track(TME_NONCLIENT);
            break;
        case WM_MOUSEMOVE:
            if (pulled_) return pull(on_screen()), 0;
            pointer(on_screen());
            track(0);
            return 0;
        case WM_NCMOUSELEAVE:
        case WM_MOUSELEAVE:
            SetTimer(window_, kLeaves, 400, nullptr);
            return 0;
        case WM_LBUTTONDOWN:
            pressed_ = hand_.over ? static_cast<Spot>(hand_.over) : MiniPicture::None;
            hand_.down = pressed_ != MiniPicture::None;
            SetCapture(window_);
            paint();
            return 0;
        case WM_LBUTTONUP: {
            const bool pulled = std::exchange(pulled_, 0) != 0;                                       // (letting go of the pointer is told to this window at once)
            ReleaseCapture();
            if (pulled) {
                options_.mini_size = name_of(form_);
                settle(rect());
                put(at_);
                remember();
                sets("mini-size", "\"" + options_.mini_size + "\"");
                if (seen) seen(is_seen());
                return 0;
            }
            const Spot s = std::exchange(pressed_, MiniPicture::None);
            hand_.down = false;
            paint();
            if (s != MiniPicture::None && s == hand_.over) press(s);
            return 0;
        }
        case WM_CAPTURECHANGED:
            pulled_ = 0;
            hand_.down = false;
            return 0;
        case WM_NCLBUTTONDOWN:
            if (!pulls(static_cast<int>(w))) break;           // held anywhere else it is moved, by the system
            pulled_ = static_cast<int>(w);
            SetCapture(window_);
            return 0;
        case WM_ENTERSIZEMOVE:
            GetCursorPos(&grab_);
            grab_ = {grab_.x - at_.x, grab_.y - at_.y};
            return 0;
        case WM_MOVING: {
            RECT& r = *reinterpret_cast<RECT*>(l);
            POINT c;
            GetCursorPos(&c);
            const SIZE s = dots();
            POINT to = {c.x - grab_.x, c.y - grab_.y};
            const RECT now = {to.x, to.y, to.x + s.cx, to.y + s.cy}, a = work_at(now);
            if (options_.mini_snap && GetKeyState(VK_CONTROL) >= 0) {                                 // with Ctrl it goes where the hand goes
                const LONG margin = px(kMargin), near_ = px(kCatch);
                const auto snap = [&](LONG& v, LONG length, LONG low, LONG high) {
                    for (const LONG edge : {low + margin, high - margin - length, low, high - length})
                        if (std::abs(v - edge) <= near_) { v = edge; return; }
                };
                snap(to.x, s.cx, a.left, a.right);
                snap(to.y, s.cy, a.top, a.bottom);
            }
            r = {to.x, to.y, to.x + s.cx, to.y + s.cy};
            return TRUE;
        }
        case WM_MOVE: {
            RECT r;
            GetWindowRect(window_, &r);
            if (appeared_ || (r.left == at_.x && r.top == at_.y)) return 0;
            at_ = {r.left, r.top};
            const POINT shade = shade_at_ = {at_.x - shade_air_, at_.y - shade_air_};
            SetWindowPos(shade_window_, nullptr, shade.x, shade.y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER);
            return 0;
        }
        case WM_EXITSIZEMOVE: {
            if (settle(rect())) anew();                       // the other screen may be lower, or higher again
            else put(at_);
            remember();
            return 0;
        }
        case WM_DPICHANGED: {
            const float now = static_cast<float>(LOWORD(w)) / 96;
            const POINT held = {static_cast<LONG>(static_cast<float>(grab_.x) * now / scale_), static_cast<LONG>(static_cast<float>(grab_.y) * now / scale_)};
            scale_ = now;
            if (GetAsyncKeyState(VK_LBUTTON) < 0) {           // it is on its way from one screen to the other: the hand keeps the same spot of it
                POINT c;
                GetCursorPos(&c);
                grab_ = held;
                at_ = {c.x - held.x, c.y - held.y};
            }
            painted_ = false;
            paint();
            return 0;
        }
        case WM_NCLBUTTONDBLCLK: {                            // at the place that belongs to what is under the pointer
            opens(place_at(static_cast<float>(p.x - at_.x) / scale_, static_cast<float>(p.y - at_.y) / scale_));
            return 0;
        }
        case WM_NCRBUTTONDOWN: return 0;
        case WM_NCRBUTTONUP: return menu(p), 0;
        case WM_RBUTTONUP: return menu(on_screen()), 0;
        case WM_CONTEXTMENU: {                                // by the keyboard
            const SIZE s = dots();
            if (p.x == -1 && p.y == -1) menu({at_.x + s.cx / 2, at_.y + s.cy / 2});
            return 0;
        }
        case WM_KEYDOWN:
            if (w == VK_TAB) {
                const int n = words_.says.key.empty() || form_ == MiniForm::Small ? 4 : 5, by = GetKeyState(VK_SHIFT) < 0 ? n - 1 : 1;
                hand_.focus = hand_.focus ? (hand_.focus - 1 + by) % n + 1 : (by == 1 ? 1 : n);
                hand_.inside = true;
                paint();
                reader_.focus(window_, hand_.focus);
            } else if ((w == VK_RETURN || w == VK_SPACE) && hand_.focus) {
                press(static_cast<Spot>(hand_.focus));
            } else if (w == VK_ESCAPE && hand_.focus) {
                hand_.focus = 0;
                leaves();
            } else {
                break;
            }
            return 0;
        case WM_KILLFOCUS:
            hand_.focus = 0;
            SetTimer(window_, kLeaves, 1, nullptr);
            return 0;
        case WM_TIMER:
            if (w == kSoon) paint();
            else if (w == kMoves) step();
            else if (w == kLeaves) leaves();
            return 0;
        case WM_GETOBJECT:
            if (const LRESULT r = reader_.answer(window_, w, l)) return r;
            break;
        case kPressed: return press(static_cast<Spot>(w)), 0;
        case WM_CLOSE:                                        // Alt F4
            presses(Act::MiniClose, "");
            return 0;
        default: break;
    }
    return DefWindowProcW(window_, m, w, l);
}

}  // namespace bfuzed::studio
