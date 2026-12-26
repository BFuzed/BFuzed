#include "view.hpp"

#include <objbase.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <wrl.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "WebView2EnvironmentOptions.h"
#include "names.hpp"
#include "product.hpp"

using Microsoft::WRL::Callback;

namespace bfuzed::studio {
namespace {
constexpr HRESULT kOldOneStillEnds = static_cast<HRESULT>(0x8007139F);                               // a web view with other switches holds the same folder

// The page learns that it stands in this program before anything of it is drawn.
std::wstring first_script() {
    return L"(()=>{const s=()=>!!document.documentElement&&(document.documentElement.dataset.studio='" + widen(kProductVersion) + L"',true);if(!s())new MutationObserver((_,o)=>{if(s())o.disconnect()}).observe(document,{childList:true})})();"
           L"addEventListener('hashchange',()=>chrome.webview.postMessage({do:'went',to:location.hash}));"
           L"new PerformanceObserver((l,o)=>{if(l.getEntries().some(e=>e.name==='first-contentful-paint')){o.disconnect();setTimeout(()=>chrome.webview.postMessage({do:'painted'}),1500)}}).observe({type:'paint',buffered:true})";
}

std::wstring taken(LPWSTR s) {                                // a text that the web view gives away
    std::wstring w = s ? s : L"";
    CoTaskMemFree(s);
    return w;
}

}  // namespace

void open_outside(const std::wstring& uri) {
    if (uri.rfind(L"https://", 0) == 0 || uri.rfind(L"http://", 0) == 0) ShellExecuteW(nullptr, L"open", uri.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

bool View::ours(const std::wstring& uri) const { return !address_.empty() && uri.rfind(address_, 0) == 0; }

void View::look(const Look& l) {
    look_ = l;
    apply_look();
}

void View::apply_look() {
    if (!controller_) return;
    ComPtr<ICoreWebView2Controller2> c2;
    if (SUCCEEDED(controller_.As(&c2))) c2->put_DefaultBackgroundColor({255, static_cast<BYTE>(look_.ground >> 16), static_cast<BYTE>(look_.ground >> 8), static_cast<BYTE>(look_.ground)});
    ComPtr<ICoreWebView2_13> v;
    ComPtr<ICoreWebView2Profile> profile;
    if (SUCCEEDED(view_.As(&v)) && SUCCEEDED(v->get_Profile(&profile))) profile->put_PreferredColorScheme(look_.dark ? COREWEBVIEW2_PREFERRED_COLOR_SCHEME_DARK : COREWEBVIEW2_PREFERRED_COLOR_SCHEME_LIGHT);
    controller_->put_ZoomFactor(look_.zoom);
}

void View::open(const std::string& address, const std::string& cookie, const std::string& place, const std::wstring& folder) {
    const std::wstring to = widen(address);
    place_ = place;
    cookie_ = cookie;
    folder_ = folder;
    const bool same = to == address_;
    address_ = to;
    if (is_open()) {
        if (!same && view_) fetch();
        return;
    }
    ++life_;
    tries_ = 0;
    make();
}

void View::make() {
    opening_ = true;
    if (environment_) return set_up();
    auto o = Microsoft::WRL::Make<CoreWebView2EnvironmentOptions>();
    o->put_AdditionalBrowserArguments(L"--disable-gpu");
    o->put_TargetCompatibleBrowserVersion(L"109.0.1518.140");                                        // the oldest that knows what is used here; whatever is newer is asked for piece by piece
    o->put_EnableTrackingPrevention(FALSE);                   // only our own pages are ever shown
    o->put_ScrollBarStyle(COREWEBVIEW2_SCROLLBAR_STYLE_DEFAULT);
    const HRESULT hr = CreateCoreWebView2EnvironmentWithOptions(nullptr, folder_.c_str(), o.Get(), Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>([this, life = life_](HRESULT got, ICoreWebView2Environment* e) -> HRESULT {
        if (life != life_) return S_OK;
        if (FAILED(got) || !e) {
            opening_ = false;
            if (trouble) trouble(got == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND) ? Trouble::NoRuntime : Trouble::NotMade);
            return S_OK;
        }
        environment_ = e;
        set_up();
        return S_OK;
    }).Get());
    if (FAILED(hr)) {
        opening_ = false;
        if (trouble) trouble(hr == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND) || hr == HRESULT_FROM_WIN32(ERROR_PRODUCT_UNINSTALLED) ? Trouble::NoRuntime : Trouble::NotMade);
    }
}

void View::set_up() {
    const auto done = Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>([this, life = life_](HRESULT hr, ICoreWebView2Controller* c) -> HRESULT {
        if (life != life_) {
            if (c) c->Close();
            return S_OK;
        }
        if (SUCCEEDED(hr) && c) {
            made(c);
            return S_OK;
        }
        environment_.Reset();
        if (hr == kOldOneStillEnds && ++tries_ < 25) {        // closed a moment ago with other switches: its programs need a moment to end
            SetTimer(parent_, reinterpret_cast<UINT_PTR>(this), 200, [](HWND w, UINT, UINT_PTR me, DWORD) {
                KillTimer(w, me);
                auto* const v = reinterpret_cast<View*>(me);
                if (v->opening_ && !v->controller_) v->make();
            });
            return S_OK;
        }
        opening_ = false;
        if (trouble) trouble(Trouble::NotMade);
        return S_OK;
    });
    // the ground colour is given along where the web view can take it, so not even the first moment is white
    ComPtr<ICoreWebView2Environment10> e;
    ComPtr<ICoreWebView2ControllerOptions> o;
    ComPtr<ICoreWebView2ControllerOptions3> o3;
    if (SUCCEEDED(environment_.As(&e)) && SUCCEEDED(e->CreateCoreWebView2ControllerOptions(&o)) && SUCCEEDED(o.As(&o3))) {
        o3->put_DefaultBackgroundColor({255, static_cast<BYTE>(look_.ground >> 16), static_cast<BYTE>(look_.ground >> 8), static_cast<BYTE>(look_.ground)});
        if (SUCCEEDED(e->CreateCoreWebView2ControllerWithOptions(parent_, o.Get(), done.Get()))) return;
    }
    environment_->CreateCoreWebView2Controller(parent_, done.Get());
}

void View::made(ICoreWebView2Controller* c) {
    controller_ = c;
    controller_->get_CoreWebView2(&view_);
    opening_ = false;

    ComPtr<ICoreWebView2Settings> s;
    view_->get_Settings(&s);
    s->put_IsStatusBarEnabled(FALSE);
    s->put_IsZoomControlEnabled(FALSE);
    s->put_IsBuiltInErrorPageEnabled(FALSE);
    s->put_AreDefaultScriptDialogsEnabled(FALSE);
    s->put_AreHostObjectsAllowed(FALSE);
    s->put_AreDevToolsEnabled(FALSE);
    ComPtr<ICoreWebView2Settings3> s3;
    if (SUCCEEDED(s.As(&s3))) s3->put_AreBrowserAcceleratorKeysEnabled(FALSE);
    ComPtr<ICoreWebView2Settings4> s4;
    if (SUCCEEDED(s.As(&s4))) s4->put_IsGeneralAutofillEnabled(FALSE), s4->put_IsPasswordAutosaveEnabled(FALSE);
    ComPtr<ICoreWebView2Settings5> s5;
    if (SUCCEEDED(s.As(&s5))) s5->put_IsPinchZoomEnabled(FALSE);
    ComPtr<ICoreWebView2Settings6> s6;
    if (SUCCEEDED(s.As(&s6))) s6->put_IsSwipeNavigationEnabled(FALSE);
    ComPtr<ICoreWebView2Settings8> s8;
    if (SUCCEEDED(s.As(&s8))) s8->put_IsReputationCheckingRequired(FALSE);                             // nothing but our own server is asked, and nobody is told its address
    ComPtr<ICoreWebView2Settings9> s9;
    if (SUCCEEDED(s.As(&s9))) s9->put_IsNonClientRegionSupportEnabled(TRUE);                          // app-region: drag, the header is the title bar

    view_->AddScriptToExecuteOnDocumentCreated(first_script().c_str(), nullptr);

    view_->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>([this](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* a) -> HRESULT {
        LPWSTR u = nullptr;
        a->get_Uri(&u);
        const std::wstring uri = taken(u);
        if (ours(uri)) return S_OK;
        a->put_Cancel(TRUE);
        open_outside(uri);
        return S_OK;
    }).Get(), nullptr);
    view_->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>([](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* a) -> HRESULT {
        LPWSTR u = nullptr;
        a->get_Uri(&u);
        a->put_Handled(TRUE);
        open_outside(taken(u));
        return S_OK;
    }).Get(), nullptr);
    view_->add_NavigationCompleted(Callback<ICoreWebView2NavigationCompletedEventHandler>([this](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* a) -> HRESULT {
        BOOL good = FALSE;
        COREWEBVIEW2_WEB_ERROR_STATUS why{};
        a->get_IsSuccess(&good);
        a->get_WebErrorStatus(&why);
        if (!good && why != COREWEBVIEW2_WEB_ERROR_STATUS_OPERATION_CANCELED && no_answer) no_answer();
        return S_OK;
    }).Get(), nullptr);

    view_->add_WebMessageReceived(Callback<ICoreWebView2WebMessageReceivedEventHandler>([this](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* a) -> HRESULT {
        LPWSTR from = nullptr, text = nullptr;
        a->get_Source(&from);
        if (!ours(taken(from)) || FAILED(a->get_WebMessageAsJson(&text))) return S_OK;
        Json j;
        std::string err;
        if (!grammar::JsonReader::parse(narrow(taken(text)), j, err)) return S_OK;
        std::vector<std::wstring> files;                      // what was dropped comes with its real path
        ComPtr<ICoreWebView2WebMessageReceivedEventArgs2> a2;
        ComPtr<ICoreWebView2ObjectCollectionView> all;
        UINT32 n = 0;
        if (SUCCEEDED(a->QueryInterface(IID_PPV_ARGS(&a2))) && SUCCEEDED(a2->get_AdditionalObjects(&all)) && all) all->get_Count(&n);
        for (UINT32 i = 0; i < n; ++i) {
            ComPtr<IUnknown> one;
            ComPtr<ICoreWebView2File> file;
            LPWSTR path = nullptr;
            if (SUCCEEDED(all->GetValueAtIndex(i, &one)) && one && SUCCEEDED(one.As(&file)) && SUCCEEDED(file->get_Path(&path))) files.push_back(taken(path));
        }
        const std::string what = text_at(&j, "do");
        if (what == "went") {
            place_ = text_at(&j, "to");
            if (went) went(place_);
            return S_OK;
        }
        if (what == "painted") {                              // the page says it when its first picture is whole; should it never, a while after the first thing in it was drawn
            if (!std::exchange(shown_, true) && shown) shown();
            return S_OK;
        }
        if (said) said(j, files);
        return S_OK;
    }).Get(), nullptr);

    // a menu only where one can write or has marked something, and in it only what belongs there
    ComPtr<ICoreWebView2_11> v11;
    if (SUCCEEDED(view_.As(&v11)))
        v11->add_ContextMenuRequested(Callback<ICoreWebView2ContextMenuRequestedEventHandler>([](ICoreWebView2*, ICoreWebView2ContextMenuRequestedEventArgs* a) -> HRESULT {
            ComPtr<ICoreWebView2ContextMenuTarget> t;
            ComPtr<ICoreWebView2ContextMenuItemCollection> items;
            BOOL writes = FALSE, marked = FALSE;
            a->get_ContextMenuTarget(&t);
            t->get_IsEditable(&writes);
            t->get_HasSelection(&marked);
            a->get_MenuItems(&items);
            if (!writes && !marked) return a->put_Handled(TRUE);
            UINT32 n = 0;
            items->get_Count(&n);
            for (UINT32 i = n; i-- > 0;) {
                ComPtr<ICoreWebView2ContextMenuItem> x;
                LPWSTR name = nullptr;
                items->GetValueAtIndex(i, &x);
                x->get_Name(&name);
                const std::wstring w = taken(name);
                if (w != L"cut" && w != L"copy" && w != L"paste" && w != L"undo" && w != L"redo" && w != L"selectAll") items->RemoveValueAtIndex(i);
            }
            return S_OK;
        }).Get(), nullptr);

    // camera, place, notifications, reading the clipboard: nothing of that is ever wanted, and nobody is asked. (Putting something into the clipboard after a click needs no permission.)
    view_->add_PermissionRequested(Callback<ICoreWebView2PermissionRequestedEventHandler>([](ICoreWebView2*, ICoreWebView2PermissionRequestedEventArgs* a) -> HRESULT { return a->put_State(COREWEBVIEW2_PERMISSION_STATE_DENY); }).Get(), nullptr);

    // a file that the page saves (a log, a backup): where to, in the dialog of Windows
    ComPtr<ICoreWebView2_4> v4;
    if (SUCCEEDED(view_.As(&v4)))
        v4->add_DownloadStarting(Callback<ICoreWebView2DownloadStartingEventHandler>([this](ICoreWebView2*, ICoreWebView2DownloadStartingEventArgs* a) -> HRESULT {
            LPWSTR p = nullptr;
            a->get_ResultFilePath(&p);
            const std::wstring proposed = taken(p), name = proposed.substr(proposed.find_last_of(L'\\') + 1);
            a->put_Handled(TRUE);                             // no bar of a browser
            ComPtr<IFileSaveDialog> d;
            ComPtr<IShellItem> item;
            LPWSTR to = nullptr;
            if (FAILED(CoCreateInstance(CLSID_FileSaveDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&d)))) return S_OK;
            d->SetFileName(name.c_str());
            if (const size_t dot = name.rfind(L'.'); dot != std::wstring::npos) d->SetDefaultExtension(name.c_str() + dot + 1);
            if (FAILED(d->Show(parent_)) || FAILED(d->GetResult(&item)) || FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &to))) return a->put_Cancel(TRUE);
            a->put_ResultFilePath(taken(to).c_str());
            return S_OK;
        }).Get(), nullptr);

    view_->add_ProcessFailed(Callback<ICoreWebView2ProcessFailedEventHandler>([this](ICoreWebView2*, ICoreWebView2ProcessFailedEventArgs* a) -> HRESULT {
        COREWEBVIEW2_PROCESS_FAILED_KIND k{};
        a->get_ProcessFailedKind(&k);
        if (k != COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED && k != COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED && k != COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE) return S_OK;    // the others mend themselves
        const ULONGLONG now = GetTickCount64();
        crashes_ = now - crashed_at_ < 60000 ? crashes_ + 1 : 1;
        crashed_at_ = now;
        PostMessageW(parent_, WM_APP + 30, crashes_ > 3, 0);  // not from inside of what is failing
        return S_OK;
    }).Get(), nullptr);

    controller_->add_AcceleratorKeyPressed(Callback<ICoreWebView2AcceleratorKeyPressedEventHandler>([this](ICoreWebView2Controller*, ICoreWebView2AcceleratorKeyPressedEventArgs* a) -> HRESULT {
        COREWEBVIEW2_KEY_EVENT_KIND kind{};
        UINT key = 0;
        a->get_KeyEventKind(&kind);
        a->get_VirtualKey(&key);
        if (kind != COREWEBVIEW2_KEY_EVENT_KIND_KEY_DOWN && kind != COREWEBVIEW2_KEY_EVENT_KIND_SYSTEM_KEY_DOWN) return S_OK;
        const bool ctrl = GetKeyState(VK_CONTROL) < 0, alt = GetKeyState(VK_MENU) < 0, shift = GetKeyState(VK_SHIFT) < 0;
        bool mine = true;
        if (alt && !ctrl && key == VK_F4) PostMessageW(parent_, WM_CLOSE, 0, 0);
        else if (alt && !ctrl && key == VK_SPACE) PostMessageW(parent_, WM_SYSCOMMAND, SC_KEYMENU, L' ');
        else if (key == VK_F5 && !alt && !shift) view_->Reload();                                     // who changes a file of the interface wants to see it
        else if (ctrl && !alt && (key == VK_OEM_PLUS || key == VK_ADD)) zoom(look_.zoom + .1);
        else if (ctrl && !alt && (key == VK_OEM_MINUS || key == VK_SUBTRACT)) zoom(look_.zoom - .1);
        else if (ctrl && !alt && !shift && (key == '0' || key == VK_NUMPAD0)) zoom(1);
        else mine = false;
        if (mine) a->put_Handled(TRUE);
        return S_OK;
    }).Get(), nullptr);

    apply_look();
    controller_->put_Bounds(rect_);
    controller_->put_IsVisible(visible_);
    if (ready) ready();
    fetch();
}

void View::fetch() {
    shown_ = false;
    ComPtr<ICoreWebView2_2> v;
    ComPtr<ICoreWebView2CookieManager> jar;
    ComPtr<ICoreWebView2Cookie> c;
    const size_t eq = cookie_.find('=');
    if (eq != std::string::npos && SUCCEEDED(view_.As(&v)) && SUCCEEDED(v->get_CookieManager(&jar)) && SUCCEEDED(jar->CreateCookie(widen(cookie_.substr(0, eq)).c_str(), widen(cookie_.substr(eq + 1)).c_str(), L"127.0.0.1", L"/", &c))) {
        c->put_IsHttpOnly(TRUE);                              // it says that it is us; the page itself need not know it
        c->put_SameSite(COREWEBVIEW2_COOKIE_SAME_SITE_KIND_STRICT);
        jar->AddOrUpdateCookie(c.Get());
    }
    view_->Navigate((address_ + widen(place_)).c_str());
}

void View::zoom(double z) {
    look_.zoom = std::clamp(std::round(z * 10) / 10, .8, 1.6);
    controller_->put_ZoomFactor(look_.zoom);
    if (zoomed) zoomed(look_.zoom);
}

void View::close() {
    ++life_;
    KillTimer(parent_, reinterpret_cast<UINT_PTR>(this));
    if (controller_) controller_->Close();
    view_.Reset();
    controller_.Reset();
    environment_.Reset();
    opening_ = shown_ = false;
}

void View::visible(bool yes) {
    visible_ = yes;
    if (!controller_) return;
    controller_->put_IsVisible(yes);
    ComPtr<ICoreWebView2_3> v;
    if (!yes && SUCCEEDED(view_.As(&v))) v->TrySuspend(Callback<ICoreWebView2TrySuspendCompletedHandler>([](HRESULT, BOOL) -> HRESULT { return S_OK; }).Get());
}

void View::lie(const RECT& r) {
    rect_ = r;
    if (controller_) controller_->put_Bounds(r);
}

void View::go(const std::string& place) {
    if (place.empty() || place[0] != '#') return;
    place_ = place;
    if (view_ && shown_) tell("{\"go\":" + Json::quote(place) + "}");
    else if (view_) fetch();
}

void View::tell(const std::string& json) {
    if (view_) view_->PostWebMessageAsJson(widen(json).c_str());
}

}  // namespace bfuzed::studio
