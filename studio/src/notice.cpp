#include "notice.hpp"

#include <roapi.h>
#include <windows.data.xml.dom.h>
#include <windows.ui.notifications.h>
#include <wrl.h>
#include <wrl/event.h>
#include <wrl/wrappers/corewrappers.h>

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "names.hpp"
#include "tray.hpp"
#include "util/folders.hpp"

using namespace ABI::Windows::Data::Xml::Dom;
using namespace ABI::Windows::Foundation;
using namespace ABI::Windows::UI::Notifications;
using Microsoft::WRL::Callback;
using Microsoft::WRL::Wrappers::HStringReference;

namespace bfuzed::studio {
namespace {
// The picture of the program as a file, because the entry can only name one. Its name says what is in it: Windows remembers a picture by its path.
std::wstring picture() {
    // an .ico file is a list of pictures with their places; the resources hold the same list with their numbers
    const HMODULE me = GetModuleHandleW(nullptr);
    const HRSRC g = FindResourceW(me, MAKEINTRESOURCEW(1), RT_GROUP_ICON);
    if (!g) return L"";
    const auto* const list = static_cast<const unsigned char*>(LockResource(LoadResource(me, g)));
    const int n = list[4] | list[5] << 8;
    std::string file(reinterpret_cast<const char*>(list), 6);
    file.resize(6 + static_cast<size_t>(n) * 16);
    for (int i = 0; i < n; ++i) {
        const unsigned char* const from = list + 6 + i * 14;
        const HRSRC r = FindResourceW(me, MAKEINTRESOURCEW(from[12] | from[13] << 8), RT_ICON);
        if (!r) return L"";
        const DWORD size = SizeofResource(me, r), at = static_cast<DWORD>(file.size());
        memcpy(file.data() + 6 + i * 16, from, 12);
        memcpy(file.data() + 6 + i * 16 + 8, &size, 4);
        memcpy(file.data() + 6 + i * 16 + 12, &at, 4);
        file.append(static_cast<const char*>(LockResource(LoadResource(me, r))), size);
    }
    unsigned sum = 2166136261u;
    for (const char c : file) sum = (sum ^ static_cast<unsigned char>(c)) * 16777619u;
    wchar_t name[32];
    swprintf_s(name, L"studio-%08x.ico", sum);
    const std::wstring folder = widen(folders::user_data("cache")) + L"\\", path = folder + name;
    if (GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES) return path;
    CreateDirectoryW(folder.c_str(), nullptr);
    WIN32_FIND_DATAW old;
    if (const HANDLE all = FindFirstFileW((folder + L"studio*.ico").c_str(), &old); all != INVALID_HANDLE_VALUE) {
        do DeleteFileW((folder + old.cFileName).c_str());
        while (FindNextFileW(all, &old));
        FindClose(all);
    }
    Handle f(CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr));
    DWORD done = 0;
    return f && WriteFile(f.get(), file.data(), static_cast<DWORD>(file.size()), &done, nullptr) && done == file.size() ? path : L"";
}

bool introduce() {
    HKEY k = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, (std::wstring(L"Software\\Classes\\AppUserModelId\\") + kAppId).c_str(), 0, nullptr, REG_OPTION_VOLATILE, KEY_WRITE, nullptr, &k, nullptr) != ERROR_SUCCESS) return false;
    const auto set = [k](const wchar_t* name, const std::wstring& v) { RegSetValueExW(k, name, 0, REG_EXPAND_SZ, reinterpret_cast<const BYTE*>(v.c_str()), static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t))); };
    set(L"DisplayName", kProgramName);
    if (const std::wstring p = picture(); !p.empty()) set(L"IconUri", p);
    RegCloseKey(k);
    return true;
}

std::wstring escaped(const std::string& s) {
    std::string r;
    for (const char c : s) {
        if (c == '&') r += "&amp;";
        else if (c == '<') r += "&lt;";
        else if (c == '>') r += "&gt;";
        else if (c == '"') r += "&quot;";
        else if (static_cast<unsigned char>(c) >= 0x20) r += c;
    }
    return widen(r);
}

}  // namespace

bool Notices::toast(const std::string& title, const std::string& text, const std::vector<std::string>& keys, bool silent, unsigned number) {
    ComPtr<IToastNotificationManagerStatics> all;
    if (FAILED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_UI_Notifications_ToastNotificationManager).Get(), IID_PPV_ARGS(&all)))) return false;
    ComPtr<IToastNotifier> notifier;
    if (!notifier_) {
        if (!introduce() || FAILED(all->CreateToastNotifierWithId(HStringReference(kAppId).Get(), &notifier))) return false;
        notifier.As(&notifier_);
    } else {
        notifier_.As(&notifier);
    }
    std::wstring xml = L"<toast activationType=\"foreground\" launch=\"-1\"><visual><binding template=\"ToastGeneric\"><text>" + escaped(title) + L"</text>";
    if (!text.empty()) xml += L"<text>" + escaped(text) + L"</text>";
    xml += L"</binding></visual><actions>";
    for (size_t i = 0; i < std::min<size_t>(keys.size(), 3); ++i) xml += L"<action activationType=\"foreground\" arguments=\"" + std::to_wstring(i) + L"\" content=\"" + escaped(keys[i]) + L"\"/>";
    xml += std::wstring(L"</actions>") + (silent ? L"<audio silent=\"true\"/>" : L"") + L"</toast>";
    ComPtr<IInspectable> made;
    ComPtr<IXmlDocument> doc;
    ComPtr<IXmlDocumentIO> io;
    if (FAILED(RoActivateInstance(HStringReference(RuntimeClass_Windows_Data_Xml_Dom_XmlDocument).Get(), &made)) || FAILED(made.As(&doc)) || FAILED(doc.As(&io)) || FAILED(io->LoadXml(HStringReference(xml.c_str(), static_cast<unsigned>(xml.size())).Get()))) return false;
    ComPtr<IToastNotificationFactory> make;
    ComPtr<IToastNotification> note;
    if (FAILED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_UI_Notifications_ToastNotification).Get(), IID_PPV_ARGS(&make))) || FAILED(make->CreateToastNotification(doc.Get(), &note))) return false;
    // the system calls from a thread of its own: what was pressed goes to the window as a message
    EventRegistrationToken token;
    note->add_Activated(Callback<ITypedEventHandler<ToastNotification*, IInspectable*>>([window = window_, number](IToastNotification*, IInspectable* a) -> HRESULT {
        ComPtr<IToastActivatedEventArgs> e;
        HSTRING words = nullptr;
        int key = -1;
        if (a && SUCCEEDED(a->QueryInterface(IID_PPV_ARGS(&e))) && SUCCEEDED(e->get_Arguments(&words))) {
            if (const wchar_t* const w = WindowsGetStringRawBuffer(words, nullptr); w && *w) key = _wtoi(w);
            WindowsDeleteString(words);
        }
        AllowSetForegroundWindow(GetCurrentProcessId());
        PostMessageW(window, kPressed, number, key);
        return S_OK;
    }).Get(), &token);
    if (FAILED(notifier->Show(note.Get()))) return false;
    note.As(&shown_[number].note);
    return true;
}

void Notices::show(const std::string& id, const std::string& title, const std::string& text, const std::vector<std::string>& keys, bool silent, Pressed pressed) {
    take_back(id);
    const unsigned number = ++count_;
    shown_[number] = {id, std::move(pressed), nullptr};
    while (shown_.size() > 10) shown_.erase(shown_.begin());
    if (!refused_ && toast(title, text, keys, silent, number)) return;
    refused_ = true;
    balloon_ = number;
    tray_.balloon(widen(title), widen(text), silent);
}

void Notices::take_back(const std::string& id) {
    ComPtr<IToastNotifier> notifier;
    if (notifier_) notifier_.As(&notifier);
    for (auto it = shown_.begin(); it != shown_.end();) {
        if (it->second.id != id) {
            ++it;
            continue;
        }
        ComPtr<IToastNotification> note;
        if (notifier && it->second.note && SUCCEEDED(it->second.note.As(&note))) notifier->Hide(note.Get());
        it = shown_.erase(it);
    }
}

void Notices::clear() {
    shown_.clear();
    if (!notifier_) return;
    notifier_.Reset();
    ComPtr<IToastNotificationManagerStatics2> two;
    ComPtr<IToastNotificationHistory> past;
    if (SUCCEEDED(RoGetActivationFactory(HStringReference(RuntimeClass_Windows_UI_Notifications_ToastNotificationManager).Get(), IID_PPV_ARGS(&two))) && SUCCEEDED(two->get_History(&past))) past->ClearWithId(HStringReference(kAppId).Get());
}

void Notices::on_later(WPARAM what, LPARAM key) {
    const auto it = shown_.find(static_cast<unsigned>(what));
    if (it == shown_.end()) return;
    const Pressed pressed = std::move(it->second.pressed);
    shown_.erase(it);
    if (pressed) pressed(static_cast<int>(key));
}

void Notices::on_balloon() { on_later(balloon_, -1); }

}  // namespace bfuzed::studio
