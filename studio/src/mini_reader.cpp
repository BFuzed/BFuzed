#include "mini_reader.hpp"

#include <uiautomation.h>

#include <utility>

namespace bfuzed::studio {
// The window (number -1) or one of the things in it. The system keeps these as long as it likes, so they outlive the window and then say that it is gone.
class MiniProvider : public IRawElementProviderSimple, public IRawElementProviderFragment, public IRawElementProviderFragmentRoot, public IInvokeProvider, public IToggleProvider {
public:
    MiniProvider(MiniReader* r, HWND window, int number, MiniProvider* root) : reader_(r), window_(window), root_(root), number_(number) {
        if (root_) root_->AddRef();
    }
    void gone() { reader_ = nullptr; }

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
        else if (id == __uuidof(IRawElementProviderFragmentRoot) && number_ < 0) *out = static_cast<IRawElementProviderFragmentRoot*>(this);
        else if (id == __uuidof(IInvokeProvider) && number_ >= 0) *out = static_cast<IInvokeProvider*>(this);
        else if (id == __uuidof(IToggleProvider) && number_ >= 0) *out = static_cast<IToggleProvider*>(this);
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
        const Spoken s = thing();
        if (!s.key) return S_OK;
        if (id == UIA_TogglePatternId && s.switches) *out = static_cast<IToggleProvider*>(this);
        if (id == UIA_InvokePatternId && !s.switches) *out = static_cast<IInvokeProvider*>(this);
        if (*out) AddRef();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetPropertyValue(PROPERTYID id, VARIANT* v) override {
        VariantInit(v);
        if (!reader()) return UIA_E_ELEMENTNOTAVAILABLE;
        const Spoken s = thing();
        const auto yes = [v](bool b) { v->vt = VT_BOOL, v->boolVal = b ? VARIANT_TRUE : VARIANT_FALSE; };
        switch (id) {
            case UIA_ControlTypePropertyId: v->vt = VT_I4, v->lVal = number_ < 0 ? UIA_PaneControlTypeId : s.key ? UIA_ButtonControlTypeId : UIA_TextControlTypeId; break;
            case UIA_NamePropertyId:
                if (number_ >= 0) v->vt = VT_BSTR, v->bstrVal = SysAllocString(s.name.c_str());         // (the window's own name is its title: the most important in one sentence)
                break;
            case UIA_IsKeyboardFocusablePropertyId: yes(s.key != 0); break;
            case UIA_HasKeyboardFocusPropertyId: yes(s.focus); break;
            case UIA_IsControlElementPropertyId:
            case UIA_IsContentElementPropertyId: yes(true); break;
            default: break;
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_HostRawElementProvider(IRawElementProviderSimple** out) override {
        *out = nullptr;
        return number_ < 0 && reader_ ? UiaHostProviderFromHwnd(window_, out) : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Navigate(NavigateDirection d, IRawElementProviderFragment** out) override {
        *out = nullptr;
        if (!reader()) return UIA_E_ELEMENTNOTAVAILABLE;
        const int n = static_cast<int>(reader()->says().size());
        if (number_ < 0) {
            if (d == NavigateDirection_FirstChild && n) *out = other(0);
            if (d == NavigateDirection_LastChild && n) *out = other(n - 1);
        } else if (d == NavigateDirection_Parent) {
            root_->AddRef();
            *out = root_;
        } else if (d == NavigateDirection_NextSibling && number_ + 1 < n) {
            *out = other(number_ + 1);
        } else if (d == NavigateDirection_PreviousSibling && number_ > 0) {
            *out = other(number_ - 1);
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRuntimeId(SAFEARRAY** out) override {
        *out = nullptr;
        if (number_ < 0) return S_OK;
        int id[] = {UiaAppendRuntimeId, number_ + 1};
        *out = SafeArrayCreateVector(VT_I4, 0, 2);
        for (LONG i = 0; *out && i < 2; ++i) SafeArrayPutElement(*out, &i, &id[i]);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_BoundingRectangle(UiaRect* r) override {
        if (!reader()) return UIA_E_ELEMENTNOTAVAILABLE;
        RECT p = thing().place;
        if (number_ < 0) GetWindowRect(window_, &p);
        *r = {static_cast<double>(p.left), static_cast<double>(p.top), static_cast<double>(p.right - p.left), static_cast<double>(p.bottom - p.top)};
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetEmbeddedFragmentRoots(SAFEARRAY** out) override {
        *out = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE SetFocus() override { return S_OK; }
    HRESULT STDMETHODCALLTYPE get_FragmentRoot(IRawElementProviderFragmentRoot** out) override {
        MiniProvider* const r = root_ ? root_ : this;
        r->AddRef();
        *out = r;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE ElementProviderFromPoint(double x, double y, IRawElementProviderFragment** out) override {
        *out = nullptr;
        if (!reader_) return S_OK;
        const POINT p = {static_cast<LONG>(x), static_cast<LONG>(y)};
        const std::vector<Spoken> all = reader_->says();
        for (size_t i = all.size(); i-- > 0;)                 // the keys come last, and lie above the rest
            if (PtInRect(&all[i].place, p)) return *out = other(static_cast<int>(i)), S_OK;
        AddRef();
        *out = this;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFocus(IRawElementProviderFragment** out) override {
        *out = nullptr;
        if (!reader_) return S_OK;
        const std::vector<Spoken> all = reader_->says();
        for (size_t i = 0; i < all.size(); ++i)
            if (all[i].focus) return *out = other(static_cast<int>(i)), S_OK;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Invoke() override {
        if (MiniReader* const r = reader())
            if (const int key = thing().key) r->presses(key);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Toggle() override { return Invoke(); }
    HRESULT STDMETHODCALLTYPE get_ToggleState(ToggleState* s) override {
        *s = thing().on ? ToggleState_On : ToggleState_Off;
        return S_OK;
    }

private:
    virtual ~MiniProvider() {
        if (root_) root_->Release();
    }
    MiniReader* reader() const { return root_ ? root_->reader_ : reader_; }
    Spoken thing() const {
        MiniReader* const r = reader();
        if (!r || number_ < 0) return {};
        std::vector<Spoken> all = r->says();
        return static_cast<size_t>(number_) < all.size() ? std::move(all[static_cast<size_t>(number_)]) : Spoken{};
    }
    MiniProvider* other(int n) { return new MiniProvider(nullptr, window_, n, root_ ? root_ : this); }

    LONG refs_ = 1;
    MiniReader* reader_;                                      // of the window itself; a thing in it asks its root
    HWND window_;
    MiniProvider* root_;
    int number_;
};

MiniProvider* MiniReader::root(HWND window) {
    if (!provider_) provider_ = new MiniProvider(this, window, -1, nullptr);
    return provider_;
}

LRESULT MiniReader::answer(HWND window, WPARAM w, LPARAM l) { return static_cast<long>(l) == static_cast<long>(UiaRootObjectId) ? UiaReturnRawElementProvider(window, w, l, root(window)) : 0; }

void MiniReader::focus(HWND window, int key) {
    if (!UiaClientsAreListening()) return;
    const std::vector<Spoken> all = says();
    for (size_t i = 0; i < all.size(); ++i) {
        if (all[i].key != key) continue;
        MiniProvider* const e = new MiniProvider(nullptr, window, static_cast<int>(i), root(window));
        UiaRaiseAutomationEvent(e, UIA_AutomationFocusChangedEventId);
        e->Release();
    }
}

void MiniReader::gone() {
    if (!provider_) return;
    provider_->gone();
    UiaDisconnectProvider(provider_);
    provider_->Release();
    provider_ = nullptr;
}

}  // namespace bfuzed::studio
