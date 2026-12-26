#include "menu.hpp"

#include <uiautomation.h>

#include <algorithm>
#include <cmath>
#include <cwctype>
#include <utility>

namespace bfuzed::studio {
namespace {
constexpr float kFirst = 304, kBehindIt = 296, kRow = 32, kRule = 13, kPad = 7, kSide = 18, kAir = 40;               // air: round the plate, for its shadow
constexpr float kHeadLine = 53.8f, kNext = 18.8f;             // of the head: where its second line stands, and how far each following one
constexpr UINT kInvoke = WM_APP + 60, kFocus = WM_APP + 61;
constexpr UINT_PTR kBehind = 1, kAppears = 2;
constexpr UINT kWait_ms = 180;                                // until the menu behind an entry opens or closes by itself
constexpr const wchar_t* kClass = L"BFuzed.Menu";

float scale_at(POINT p) {
    UINT x = 96, y = 96;
    using Ask = HRESULT(WINAPI*)(HMONITOR, int, UINT*, UINT*);
    static const Ask ask = reinterpret_cast<Ask>(reinterpret_cast<void*>(GetProcAddress(LoadLibraryW(L"shcore.dll"), "GetDpiForMonitor")));
    if (ask) ask(MonitorFromPoint(p, MONITOR_DEFAULTTONEAREST), 0, &x, &y);
    return static_cast<float>(x) / 96;
}

}  // namespace

class MenuProvider;
class MenuWindow {
public:
    Menu& menu;
    std::vector<Item> items;
    HWND window = nullptr;
    int hot = -1;
    float k = 1, high = 0, wide = kFirst;
    bool choices = false;                                     // a menu behind an entry: one of its entries is the one that holds, the ticks stand before the words
    std::vector<std::pair<float, float>> rows;                // the upper edge and the height of each
    std::vector<unsigned> shade;
    draw::Sheet sheet;
    RECT place{};                                             // of the plate, on the screen
    bool grows_up = false;                                    // it hangs at its lower edge
    float seen = 1;
    ULONGLONG began = 0;
    POINT last{};                                             // where the pointer was
    MenuProvider* provider = nullptr;

    MenuWindow(Menu& m, std::vector<Item> i) : menu(m), items(std::move(i)) {}
    ~MenuWindow();

    void measure();
    void open(POINT at, const RECT* keep_free, bool behind);
    void lie(RECT plate);
    void paint();
    void appear();                                            // puts the finished picture on the screen
    void row(int n);
    int at(int x, int y) const;                               // the entry there; -1: none
    bool on_plate(int x, int y) const;
    static bool on_the_way(POINT from, POINT to, const RECT& menu);
    RECT on_screen(int n) const;
    void choose(int n);
    void step(int by);
    SIZE dots() const { return {static_cast<LONG>(std::ceil((wide + 2 * kAir) * k)), static_cast<LONG>(std::ceil((high + 2 * kAir) * k))}; }
};

// ---------------------------------------------------------------------------------------------------------------- for screen readers

// A menu (row -1) or one of its entries. The system keeps these as long as it likes, so they outlive the window and then say that it is gone.
class MenuProvider : public IRawElementProviderSimple, public IRawElementProviderFragment, public IRawElementProviderFragmentRoot, public IInvokeProvider, public IExpandCollapseProvider {
public:
    MenuProvider(MenuWindow* w, int row, MenuProvider* root) : window_(w), root_(root), row_(row) {
        if (root_) root_->AddRef();
    }
    void gone() { window_ = nullptr; }

    ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&refs_)); }
    ULONG STDMETHODCALLTYPE Release() override {
        const LONG n = InterlockedDecrement(&refs_);
        if (n == 0) delete this;
        return static_cast<ULONG>(n);
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        *out = nullptr;
        if (id == __uuidof(IUnknown) || id == __uuidof(IRawElementProviderSimple)) *out = static_cast<IRawElementProviderSimple*>(this);
        else if (id == __uuidof(IRawElementProviderFragment)) *out = static_cast<IRawElementProviderFragment*>(this);
        else if (id == __uuidof(IRawElementProviderFragmentRoot) && row_ < 0) *out = static_cast<IRawElementProviderFragmentRoot*>(this);
        else if (id == __uuidof(IInvokeProvider) && row_ >= 0) *out = static_cast<IInvokeProvider*>(this);
        else if (id == __uuidof(IExpandCollapseProvider) && row_ >= 0) *out = static_cast<IExpandCollapseProvider*>(this);
        else return E_NOINTERFACE;
        AddRef();
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_ProviderOptions(ProviderOptions* o) override {
        *o = static_cast<ProviderOptions>(ProviderOptions_ServerSideProvider | ProviderOptions_UseComThreading);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetPatternProvider(PATTERNID id, IUnknown** out) override {
        *out = nullptr;
        const Item* const i = item();
        if (!i || i->kind == Item::Line) return S_OK;
        if (id == UIA_InvokePatternId && i->more.empty() && i->can()) *out = static_cast<IInvokeProvider*>(this);
        if (id == UIA_ExpandCollapsePatternId && !i->more.empty()) *out = static_cast<IExpandCollapseProvider*>(this);
        if (*out) AddRef();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetPropertyValue(PROPERTYID id, VARIANT* v) override {
        VariantInit(v);
        MenuWindow* const w = window();
        if (!w) return UIA_E_ELEMENTNOTAVAILABLE;
        const Item* const i = item();
        const auto text = [v](const std::wstring& s) { v->vt = VT_BSTR, v->bstrVal = SysAllocString(s.c_str()); };
        const auto yes = [v](bool b) { v->vt = VT_BOOL, v->boolVal = b ? VARIANT_TRUE : VARIANT_FALSE; };
        switch (id) {
            case UIA_ControlTypePropertyId: v->vt = VT_I4, v->lVal = !i ? UIA_MenuControlTypeId : i->kind == Item::Head ? UIA_TextControlTypeId : i->kind == Item::Line ? UIA_SeparatorControlTypeId : UIA_MenuItemControlTypeId; break;
            case UIA_NamePropertyId: {
                const Head& h = w->menu.head_;
                if (!i) text(L"BFuzed");
                else if (i->kind == Item::Head) text(h.title + L". " + h.line + (h.memory.empty() ? L"" : L". " + h.memory) + (h.why.empty() ? L"" : L". " + h.why));
                else text(i->text + (i->right.empty() ? L"" : L", " + i->right) + (i->ticked ? L", selected" : L""));
                break;
            }
            case UIA_IsEnabledPropertyId: yes(!i || !i->off); break;
            case UIA_IsKeyboardFocusablePropertyId: yes(i && i->kind == Item::Entry); break;
            case UIA_HasKeyboardFocusPropertyId: yes(i && w->hot == row_); break;
            case UIA_IsControlElementPropertyId:
            case UIA_IsContentElementPropertyId: yes(!i || i->kind != Item::Line); break;
            default: break;
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_HostRawElementProvider(IRawElementProviderSimple** out) override {
        *out = nullptr;
        return row_ < 0 && window_ ? UiaHostProviderFromHwnd(window_->window, out) : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Navigate(NavigateDirection d, IRawElementProviderFragment** out) override {
        *out = nullptr;
        MenuWindow* const w = window();
        if (!w) return UIA_E_ELEMENTNOTAVAILABLE;
        const int n = static_cast<int>(w->items.size());
        if (row_ < 0) {
            if (d == NavigateDirection_FirstChild && n) *out = entry(0);
            if (d == NavigateDirection_LastChild && n) *out = entry(n - 1);
        } else if (d == NavigateDirection_Parent) {
            root_->AddRef();
            *out = root_;
        } else if (d == NavigateDirection_NextSibling && row_ + 1 < n) {
            *out = entry(row_ + 1);
        } else if (d == NavigateDirection_PreviousSibling && row_ > 0) {
            *out = entry(row_ - 1);
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRuntimeId(SAFEARRAY** out) override {
        *out = nullptr;
        if (row_ < 0) return S_OK;
        int id[] = {UiaAppendRuntimeId, row_ + 1};
        *out = SafeArrayCreateVector(VT_I4, 0, 2);
        for (LONG i = 0; *out && i < 2; ++i) SafeArrayPutElement(*out, &i, &id[i]);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_BoundingRectangle(UiaRect* r) override {
        MenuWindow* const w = window();
        if (!w) return UIA_E_ELEMENTNOTAVAILABLE;
        const RECT p = row_ < 0 ? w->place : w->on_screen(row_);
        *r = {static_cast<double>(p.left), static_cast<double>(p.top), static_cast<double>(p.right - p.left), static_cast<double>(p.bottom - p.top)};
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetEmbeddedFragmentRoots(SAFEARRAY** out) override {
        *out = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE SetFocus() override {
        if (MenuWindow* const w = window(); w && row_ >= 0) PostMessageW(w->window, kFocus, static_cast<WPARAM>(row_), 0);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_FragmentRoot(IRawElementProviderFragmentRoot** out) override {
        MenuProvider* const r = root_ ? root_ : this;
        r->AddRef();
        *out = r;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE ElementProviderFromPoint(double x, double y, IRawElementProviderFragment** out) override {
        *out = nullptr;
        if (!window_) return S_OK;
        POINT p = {static_cast<LONG>(x), static_cast<LONG>(y)};
        ScreenToClient(window_->window, &p);
        const int n = window_->at(p.x, p.y);
        if (n >= 0) *out = entry(n);
        else AddRef(), *out = this;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFocus(IRawElementProviderFragment** out) override {
        *out = window_ && window_->hot >= 0 ? entry(window_->hot) : nullptr;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Invoke() override {
        if (MenuWindow* const w = window()) PostMessageW(w->window, kInvoke, static_cast<WPARAM>(row_), 0);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Expand() override { return Invoke(); }
    HRESULT STDMETHODCALLTYPE Collapse() override {
        if (MenuWindow* const w = window()) PostMessageW(w->window, WM_KEYDOWN, VK_LEFT, 0);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_ExpandCollapseState(ExpandCollapseState* s) override {
        MenuWindow* const w = window();
        *s = w && w->hot == row_ && w->menu.level_of(w) + 1 < w->menu.open_.size() ? ExpandCollapseState_Expanded : ExpandCollapseState_Collapsed;
        return S_OK;
    }

private:
    virtual ~MenuProvider() {
        if (root_) root_->Release();
    }
    MenuWindow* window() const { return root_ ? root_->window_ : window_; }
    const Item* item() const {
        const MenuWindow* const w = window();
        return w && row_ >= 0 && row_ < static_cast<int>(w->items.size()) ? &w->items[static_cast<size_t>(row_)] : nullptr;
    }
    MenuProvider* entry(int n) { return new MenuProvider(nullptr, n, root_ ? root_ : this); }

    LONG refs_ = 1;
    MenuWindow* window_;                                      // of the menu itself; an entry asks its root
    MenuProvider* root_;
    int row_;
};

// ---------------------------------------------------------------------------------------------------------------- one window

MenuWindow::~MenuWindow() {
    if (provider) {
        provider->gone();
        UiaDisconnectProvider(provider);
        provider->Release();
    }
    if (window) {
        SetWindowLongPtrW(window, GWLP_USERDATA, 0);
        DestroyWindow(window);
    }
}

void MenuWindow::measure() {
    rows.clear();
    float y = kPad;
    for (const Item& i : items) {
        float h = i.kind == Item::Line ? kRule : kRow;
        if (i.kind == Item::Head) {
            const Head& d = menu.head_;
            h = kHeadLine + (d.memory.empty() ? 0 : 47.2f) + 10 - kPad;
            if (!d.why.empty()) {
                draw::Sheet s;                                // words can only be measured where they can be drawn
                if (ID2D1RenderTarget* const rt = s.begin(8, 8, 96)) {
                    menu.pen_.on(rt);
                    h += 3 + menu.pen_.measure(d.why, {.size = 13, .room = wide - 2 * kSide, .wraps = true, .step = kNext}).h;
                    menu.pen_.off();
                    s.end();
                }
            }
        }
        rows.emplace_back(y, h);
        y += h;
    }
    high = y + kPad;
}

void MenuWindow::open(POINT where, const RECT* keep_free, bool behind) {
    k = scale_at(where);
    choices = behind;
    wide = behind ? kBehindIt : kFirst;
    measure();
    SIZE body = {static_cast<LONG>(wide * k), static_cast<LONG>(high * k)};
    RECT plate{};
    CalculatePopupWindowPosition(&where, &body, behind ? TPM_LEFTALIGN | TPM_TOPALIGN | TPM_HORIZONTAL | TPM_WORKAREA : TPM_RIGHTALIGN | TPM_BOTTOMALIGN | TPM_VERTICAL | TPM_WORKAREA, const_cast<RECT*>(keep_free), &plate);
    grows_up = !behind && plate.bottom <= where.y + 1;
    DWORD style = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | (behind ? WS_EX_NOACTIVATE : 0);
    window = CreateWindowExW(style, kClass, L"BFuzed", WS_POPUP, plate.left, plate.top, 10, 10, menu.open_.empty() ? nullptr : menu.open_[0]->window, nullptr,
                             menu.inst_, this);
    if (moves_allowed()) {
        seen = 0;
        began = GetTickCount64();
        SetTimer(window, kAppears, 10, nullptr);
    }
    lie(plate);
    ShowWindow(window, SW_SHOWNOACTIVATE);
}

void MenuWindow::lie(RECT plate) {
    place = plate;
    shade.clear();
    paint();
}

void MenuWindow::paint() {
    const SIZE s = dots();
    ID2D1RenderTarget* const rt = sheet.begin(s.cx, s.cy, 96 * k);
    if (!rt) return;
    const Theme& t = *menu.theme_;
    draw::Pen& p = menu.pen_;
    const float dot = std::max(1.f, std::round(k)) / k;
    p.on(rt);
    {
        const draw::Pen::Moved here(p, kAir, kAir);
        const D2D1_ROUNDED_RECT edge = {{dot / 2, dot / 2, wide - dot / 2, high - dot / 2}, 13 - dot / 2, 13 - dot / 2};
        const draw::Stop light[] = {{0, t.sheet[0].rgb}, {std::min(.95f, 64 / high), t.sheet[1].rgb}, {1, t.sheet[2].rgb}};
        rt->FillRoundedRectangle({{0, 0, wide, high}, 13, 13}, p.down(0, high, Fade(light)).Get());
        rt->DrawRoundedRectangle(edge, p.ink(t.sheet_edge), dot);
        rt->DrawLine({13, dot * 1.5f}, {wide - 13, dot * 1.5f}, p.ink(t.sheet_lit.rgb, t.sheet_lit.a), dot);
        for (int i = 0; i < static_cast<int>(items.size()); ++i) row(i);
    }
    p.off();
    if (!sheet.end()) return;
    if (shade.empty()) shade = draw::shadows(sheet.dots, sheet.w, sheet.h, {{t.menu_fall.down * k, t.menu_fall.soft * k, t.menu_fall.rgb, t.menu_fall.a}});
    draw::lay_under(sheet, shade);
    appear();
}

void MenuWindow::appear() {
    const int air = static_cast<int>(kAir * k), way = static_cast<int>(4 * k * (1 - seen));
    const POINT at = {place.left - air, place.top - air + (grows_up ? way : -way)};
    sheet.show(window, seen, &at);
}

void MenuWindow::row(int n) {
    draw::Pen& p = menu.pen_;
    const Theme& t = *menu.theme_;
    const Item& i = items[static_cast<size_t>(n)];
    const auto [y, h] = rows[static_cast<size_t>(n)];
    if (i.kind == Item::Line) {
        const float dot = std::max(1.f, std::round(k)) / k, at = std::floor((y + h / 2) * k) / k + dot / 2;
        p.rt->DrawLine({kPad, at}, {wide - kPad, at}, p.ink(t.row), dot);
        return;
    }
    if (n == hot) p.rt->FillRoundedRectangle({{kPad, y, wide - kPad, y + h}, 8, 8}, p.ink(t.over.rgb, t.over.a));
    if (i.kind == Item::Head) {
        const Head& d = menu.head_;
        draw_mark(p, kSide, 30.8f, 46, d.state == State::Loading || d.state == State::Ready || d.state == State::Working);
        p.write(d.title, 76, 33, {.font = draw::Font::FigureStrong, .size = 16, .rgb = t.text, .room = wide - 76 - kSide, .on_line = true});
        std::wstring second = d.line;                         // "Paused, 29.3 GB VRAM free": when both do not fit the first part alone, and never half a word
        if (const size_t comma = second.rfind(L", "); comma != std::wstring::npos && p.measure(second, {.size = 14}).w > wide - 76 - kSide) second.resize(comma);
        p.write(second, 76, kHeadLine, {.size = 14, .rgb = d.state == State::Failed ? t.bad : t.text, .room = wide - 76 - kSide, .on_line = true});
        float line = kHeadLine;
        if (!d.memory.empty()) {
            draw_memory(p, t, d.card, d.card.total, kSide, 70, wide - 2 * kSide, 12);
            p.write(d.memory, kSide, line = 101, {.size = 13, .rgb = t.text2, .on_line = true});
        }
        if (!d.why.empty()) p.write(d.why, kSide, line + (d.memory.empty() ? 24 : 22), {.size = 13, .rgb = t.text2, .room = wide - 2 * kSide, .wraps = true, .on_line = true, .step = kNext});
        return;
    }
    const float line = y + 21.2f, middle = y + h / 2, left = choices && std::any_of(items.begin(), items.end(), [](const Item& q) { return q.ticked; }) ? 42 : kSide;
    float right = wide - kSide;
    if (i.ticked) {
        const draw::Pen::Moved here(p, left > kSide ? kSide : right - 14, middle - 7, .7f);
        p.stroke(p.path("M3.9 10.6L8 14.7L16.2 5.4", false), p.ink(t.ink_amber), 2.2f);
        if (left <= kSide) right -= 24;
    }
    if (!i.more.empty()) {
        const draw::Pen::Moved here(p, right - 14, middle - 7, .7f);
        p.stroke(p.path("M7.6 5L12.6 10L7.6 15", false), p.ink(t.text2), 2.2f);
        right -= 24;
    }
    if (!i.right.empty()) right -= 12 + p.write(i.right, right, line, {.size = 13, .rgb = t.text3, .side = draw::Words::Right, .on_line = true}).w;
    p.write(i.text, left, line, {.font = i.weight == Item::Plain ? draw::Font::Text : draw::Font::Strong, .size = 15, .rgb = i.weight == Item::Main ? t.ink_amber : t.text, .opacity = i.off ? .45f : 1, .room = right - left, .on_line = true});
}

int MenuWindow::at(int px, int py) const {
    const float x = static_cast<float>(px) / k - kAir, y = static_cast<float>(py) / k - kAir;
    if (x < 0 || x >= wide) return -1;
    for (size_t i = 0; i < rows.size(); ++i)
        if (y >= rows[i].first && y < rows[i].first + rows[i].second) return items[i].kind == Item::Line || (items[i].kind == Item::Head && !items[i].can()) ? -1 : static_cast<int>(i);
    return -1;
}

bool MenuWindow::on_plate(int px, int py) const {
    const float x = static_cast<float>(px) / k - kAir, y = static_cast<float>(py) / k - kAir;
    return x >= 0 && x < wide && y >= 0 && y < high;
}

// Does the pointer go from `from` towards that menu? Then it moves inside the triangle that `from` makes with the nearer side of it.
bool MenuWindow::on_the_way(POINT from, POINT to, const RECT& r) {
    const LONG side = r.left >= from.x ? r.left : r.right, dx = side - from.x;
    if (dx == 0 || (to.x - from.x) * (dx > 0 ? 1 : -1) <= 0) return false;
    const double part = static_cast<double>(to.x - from.x) / dx;
    return to.y >= from.y + (r.top - from.y) * part - 2 && to.y <= from.y + (r.bottom - from.y) * part + 2;
}

RECT MenuWindow::on_screen(int n) const {
    const auto [y, h] = rows[static_cast<size_t>(n)];
    return {place.left, place.top + static_cast<LONG>(y * k), place.right, place.top + static_cast<LONG>((y + h) * k)};
}

void MenuWindow::choose(int n) {
    if (n == hot) return;
    hot = n;
    paint();
    if (n >= 0 && UiaClientsAreListening()) {
        if (!provider) provider = new MenuProvider(this, -1, nullptr);
        MenuProvider* const e = new MenuProvider(nullptr, n, provider);
        UiaRaiseAutomationEvent(e, UIA_AutomationFocusChangedEventId);
        e->Release();
    }
}

void MenuWindow::step(int by) {
    const int count = static_cast<int>(items.size());
    for (int i = 0, n = hot < 0 ? (by > 0 ? -1 : 0) : hot; i < count; ++i) {
        n = (n + by + count) % count;
        const Item& x = items[static_cast<size_t>(n)];
        if (x.kind == Item::Entry && !x.off) return choose(n);
    }
}

// ---------------------------------------------------------------------------------------------------------------- the menu

Menu::Menu(HINSTANCE inst) : inst_(inst) {}
Menu::~Menu() { close(); }

size_t Menu::level_of(const MenuWindow* w) const {
    size_t n = 0;
    while (n < open_.size() && open_[n].get() != w) ++n;
    return n;
}

void Menu::open(std::vector<Item> items, Head head, const Theme& theme, POINT at, const RECT* keep_free) {
    close();
    static const ATOM known = [this] {
        WNDCLASSEXW c{};
        c.cbSize = sizeof(c);
        c.lpfnWndProc = hear;
        c.hInstance = inst_;
        c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        c.lpszClassName = kClass;
        return RegisterClassExW(&c);
    }();
    if (!known || !draw::kit().open()) return;
    theme_ = &theme;
    head_ = std::move(head);
    auto w = std::make_unique<MenuWindow>(*this, std::move(items));
    w->open(at, keep_free, false);
    open_.push_back(std::move(w));
    SetForegroundWindow(open_[0]->window);                    // allowed: the user has just used our icon. Without it the menu would not hear that something else came to the front
    if (UiaClientsAreListening()) NotifyWinEvent(EVENT_SYSTEM_MENUPOPUPSTART, open_[0]->window, OBJID_CLIENT, CHILDID_SELF);
}

void Menu::refresh(std::vector<Item> items, Head head) {
    if (open_.empty()) return;
    MenuWindow& w = *open_[0];
    const auto same = [](const auto& self, const std::vector<Item>& a, const std::vector<Item>& b) -> bool {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [&](const Item& x, const Item& y) { return x.kind == y.kind && x.act == y.act && x.with == y.with && x.text == y.text && x.off == y.off && x.ticked == y.ticked && self(self, x.more, y.more); });
    };
    head_ = std::move(head);
    const float before = w.high;
    if (!same(same, w.items, items)) {                        // other things can be done now
        close(1);
        w.items = std::move(items);
        w.hot = -1;
    }
    w.measure();
    if (w.high == before) return w.paint();
    RECT r = w.place;
    const LONG h = static_cast<LONG>(w.high * w.k);
    if (w.grows_up) r.top = r.bottom - h;
    else r.bottom = r.top + h;
    w.lie(r);
}

void Menu::close(size_t from) {
    if (open_.size() <= from) return;
    while (open_.size() > from) {
        const std::unique_ptr<MenuWindow> last = std::move(open_.back());                            // its window tells us that it goes while it goes
        open_.pop_back();
    }
    if (!open_.empty()) return;
    pen_.let_go();
    if (closed) closed();
}

void Menu::open_behind(size_t level, bool by_key) {
    if (level >= open_.size()) return;
    MenuWindow& w = *open_[level];
    if (w.hot < 0 || w.items[static_cast<size_t>(w.hot)].more.empty()) return;
    close(level + 1);
    const RECT r = w.on_screen(w.hot);
    auto next = std::make_unique<MenuWindow>(*this, w.items[static_cast<size_t>(w.hot)].more);
    const int apart = static_cast<int>(6 * w.k);
    const RECT beside = {r.left - apart, r.top, r.right + apart, r.bottom};
    next->open({beside.right, r.top - static_cast<LONG>(kPad * w.k)}, &beside, true);
    open_.push_back(std::move(next));
    if (by_key) open_.back()->step(1);
}

void Menu::take(size_t level, int row, bool by_key) {
    const Item& i = open_[level]->items[static_cast<size_t>(row)];
    if (i.kind == Item::Line || i.off) return;
    if (!i.more.empty()) {
        open_[level]->choose(row);
        return open_behind(level, by_key);
    }
    if (!i.can()) return;
    const Item it = i;                                        // it goes with its window
    close();
    if (chosen) chosen(it);
}

void Menu::key(WPARAM k) {
    if (open_.empty()) return;
    const size_t level = open_.size() - 1;
    MenuWindow& w = *open_.back();
    switch (k) {
        case VK_DOWN: return w.step(1);
        case VK_UP: return w.step(-1);
        case VK_HOME: w.hot = -1; return w.step(1);
        case VK_END: w.hot = 0; return w.step(-1);
        case VK_RIGHT: return open_behind(level, true);
        case VK_LEFT: return level ? close(level) : void();
        case VK_ESCAPE: return close(level);
        case VK_RETURN:
        case VK_SPACE: return w.hot >= 0 ? take(level, w.hot, true) : void();
        default: return;
    }
}

void Menu::letter(wchar_t c) {
    if (open_.empty() || c <= L' ') return;
    MenuWindow& w = *open_.back();
    const int n = static_cast<int>(w.items.size());
    for (int i = 1; i <= n; ++i) {
        const int at = (std::max(w.hot, 0) + i) % n;
        const Item& x = w.items[static_cast<size_t>(at)];
        if (x.kind == Item::Entry && !x.off && !x.text.empty() && towlower(x.text[0]) == towlower(c)) return w.choose(at);
    }
}

LRESULT CALLBACK Menu::hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams));
    MenuWindow* const me = reinterpret_cast<MenuWindow*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!me) return DefWindowProcW(h, m, w, l);
    Menu& menu = me->menu;
    const size_t level = menu.level_of(me);
    if (level >= menu.open_.size()) return DefWindowProcW(h, m, w, l);                                // it is still being opened
    switch (m) {
        case WM_GETOBJECT:
            if (static_cast<long>(l) != static_cast<long>(UiaRootObjectId)) break;
            if (!me->provider) me->provider = new MenuProvider(me, -1, nullptr);
            return UiaReturnRawElementProvider(h, w, l, me->provider);
        case WM_MOUSEMOVE: {
            POINT p = {GET_X_LPARAM(l), GET_Y_LPARAM(l)};
            const int n = me->at(p.x, p.y);
            ClientToScreen(h, &p);
            const POINT from = std::exchange(me->last, p);
            if (n < 0 || n == me->hot) return 0;
            if (level + 1 < menu.open_.size() && me->on_the_way(from, p, menu.open_[level + 1]->place)) {        // it crosses other entries on its way into the menu behind this one
                SetTimer(h, kBehind, kWait_ms, nullptr);
                return 0;
            }
            me->choose(n);
            SetTimer(h, kBehind, kWait_ms, nullptr);
            return 0;
        }
        case WM_TIMER:
            if (w == kBehind) {
                KillTimer(h, kBehind);
                POINT p = me->last;
                ScreenToClient(h, &p);
                if (const int n = me->at(p.x, p.y); n >= 0) me->choose(n);                             // where the pointer rests now
                if (me->hot >= 0 && !me->items[static_cast<size_t>(me->hot)].more.empty()) menu.open_behind(level, false);
                else menu.close(level + 1);
            } else if (w == kAppears) {
                const float part = std::min(1.f, static_cast<float>(GetTickCount64() - me->began) / 120);
                me->seen = 1 - (1 - part) * (1 - part);
                me->appear();
                if (me->seen >= 1) KillTimer(h, kAppears);
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP: {
            const int n = me->at(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            if (n >= 0) menu.take(level, n, false);
            else if (!me->on_plate(GET_X_LPARAM(l), GET_Y_LPARAM(l))) menu.close();                   // in the shadow: that is beside it
            return 0;
        }
        case WM_MOUSEACTIVATE: return level ? MA_NOACTIVATE : MA_ACTIVATE;
        case WM_KEYDOWN: menu.key(w); return 0;
        case WM_SYSKEYDOWN:
            if (w == VK_MENU || w == VK_F4) return menu.close(), 0;
            break;
        case WM_CHAR: menu.letter(static_cast<wchar_t>(w)); return 0;
        case WM_ACTIVATE:
            if (LOWORD(w) == WA_INACTIVE && level == 0) PostMessageW(h, WM_CLOSE, 0, 0);
            return 0;
        case WM_CLOSE: menu.close(); return 0;
        case kInvoke: menu.take(level, static_cast<int>(w), true); return 0;
        case kFocus: me->choose(static_cast<int>(w)); return 0;
        default: break;
    }
    return DefWindowProcW(h, m, w, l);
}

}  // namespace bfuzed::studio
