#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/firewall.hpp"

#include <windows.h>
#include <netfw.h>
#include <netlistmgr.h>
#include <objbase.h>
#include <oleauto.h>
#include <shellapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdio>
#include <cwchar>

#include "platform/network.hpp"
#include "product.hpp"

#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "shell32.lib")

namespace bfuzed {
namespace {
using Microsoft::WRL::ComPtr;

struct Com {
    const HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    ~Com() { if (SUCCEEDED(hr)) CoUninitialize(); }
};

class Text {                                                  // a text as COM wants it, and as it gives it
public:
    Text() = default;
    explicit Text(const std::wstring& s) : s_(SysAllocString(s.c_str())) {}
    ~Text() { SysFreeString(s_); }
    Text(const Text&) = delete;
    Text& operator=(const Text&) = delete;
    BSTR get() const { return s_; }
    BSTR* fill() { SysFreeString(s_); s_ = nullptr; return &s_; }
    std::wstring wide() const { return s_ ? std::wstring(s_, SysStringLen(s_)) : std::wstring(); }

private:
    BSTR s_ = nullptr;
};

std::string narrow(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(std::max(n, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(std::max(n, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::wstring own_program() {
    std::wstring w(32768, L'\0');
    w.resize(GetModuleFileNameW(nullptr, w.data(), static_cast<DWORD>(w.size())));
    return w;
}

// The kind of the network by which others are likely to come. Networks inside this computer (WSL, VMware) count as public ones for Windows and say nothing. 0: not told.
int likely_network() {
    const std::vector<NetAddress> addresses = net_addresses();
    if (addresses.empty() || !addresses.front().likely) return 0;
    GUID adapter{};
    if (FAILED(CLSIDFromString(wide(addresses.front().adapter).c_str(), &adapter))) return 0;
    ComPtr<INetworkListManager> networks;
    ComPtr<IEnumNetworkConnections> list;
    if (FAILED(CoCreateInstance(__uuidof(NetworkListManager), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&networks))) || FAILED(networks->GetNetworkConnections(&list))) return 0;
    for (;;) {
        ComPtr<INetworkConnection> one;
        ComPtr<INetwork> network;
        GUID id{};
        NLM_NETWORK_CATEGORY kind = NLM_NETWORK_CATEGORY_PUBLIC;
        if (list->Next(1, &one, nullptr) != S_OK || !one) return 0;
        if (FAILED(one->GetAdapterId(&id)) || !IsEqualGUID(id, adapter)) continue;
        if (FAILED(one->GetNetwork(&network)) || FAILED(network->GetCategory(&kind))) return 0;
        return kind == NLM_NETWORK_CATEGORY_DOMAIN_AUTHENTICATED ? kDomainNet : kind == NLM_NETWORK_CATEGORY_PRIVATE ? kPrivateNet : kPublicNet;
    }
}

// The firewall of another maker, if one has taken the place of Windows' own.
std::string other_product() {
    ComPtr<INetFwProducts> products;
    long count = 0;
    if (FAILED(CoCreateInstance(__uuidof(NetFwProducts), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&products))) || FAILED(products->get_Count(&count))) return {};
    for (long i = 0; i < count; ++i) {
        ComPtr<INetFwProduct> one;
        VARIANT kinds;
        VariantInit(&kinds);
        if (FAILED(products->Item(i, &one)) || FAILED(one->get_RuleCategories(&kinds))) continue;
        bool filters = false;
        if ((kinds.vt & VT_ARRAY) && kinds.parray) {
            long from = 0, to = -1;
            SafeArrayGetLBound(kinds.parray, 1, &from), SafeArrayGetUBound(kinds.parray, 1, &to);
            for (long k = from; k <= to; ++k) {
                VARIANT v;
                VariantInit(&v);
                if (kinds.vt == (VT_ARRAY | VT_VARIANT)) SafeArrayGetElement(kinds.parray, &k, &v);
                else v.vt = VT_I4, SafeArrayGetElement(kinds.parray, &k, &v.lVal);
                filters |= (v.vt == VT_I4 || v.vt == VT_INT) && v.lVal == NET_FW_RULE_CATEGORY_FIREWALL;
                VariantClear(&v);
            }
        }
        VariantClear(&kinds);
        Text name;
        if (filters && SUCCEEDED(one->get_DisplayName(name.fill()))) return narrow(name.wide());
    }
    return {};
}

class WindowsRules : public FirewallRules {
public:
    explicit WindowsRules(INetFwPolicy2* policy) { if (policy) policy->get_Rules(&rules_); }

    bool list(std::vector<FirewallRule>& to) override {
        to.clear(), seen_.clear();
        ComPtr<IUnknown> unknown;
        ComPtr<IEnumVARIANT> each;
        if (!rules_ || FAILED(rules_->get__NewEnum(&unknown)) || FAILED(unknown.As(&each))) return false;
        for (;;) {
            VARIANT v;
            VariantInit(&v);
            ULONG got = 0;
            if (each->Next(1, &v, &got) != S_OK || got == 0) return true;
            ComPtr<INetFwRule> rule;
            NET_FW_RULE_DIRECTION way = NET_FW_RULE_DIR_OUT;
            if (v.vt == VT_DISPATCH && v.pdispVal && SUCCEEDED(v.pdispVal->QueryInterface(IID_PPV_ARGS(&rule))) && SUCCEEDED(rule->get_Direction(&way)) && way == NET_FW_RULE_DIR_IN) {
                to.push_back(read(rule));
                seen_.push_back(rule);
            }
            VariantClear(&v);
        }
    }

    // A rule can only be removed by its name, and others may have the same one: so it gets a name that nobody has.
    bool remove(size_t which) override {
        if (which >= seen_.size()) return false;
        const Text name(wide(kProductName) + L" goes " + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(which));
        return done(seen_[which]->put_Name(name.get())) && done(rules_->Remove(name.get()));
    }
    bool add(const FirewallRule& r) override {
        ComPtr<INetFwRule> rule;
        return done(make(r, rule)) && done(rules_->Add(rule.Get()));
    }
    HRESULT why = S_OK;                                       // the last thing that did not work

    static HRESULT make(const FirewallRule& r, ComPtr<INetFwRule>& rule) {                                    // it stands nowhere yet
        HRESULT hr = CoCreateInstance(__uuidof(NetFwRule), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&rule));
        const auto then = [&hr](HRESULT next) { if (SUCCEEDED(hr)) hr = next; };
        if (FAILED(hr)) return hr;
        then(rule->put_Name(Text(wide(r.name)).get()));
        then(rule->put_Grouping(Text(wide(r.group)).get()));
        then(rule->put_Description(Text(L"Lets other devices reach the BFuzed server on this computer. Made by BFuzed when its user asked for it.").get()));
        then(rule->put_ApplicationName(Text(wide(r.program)).get()));
        then(rule->put_Protocol(r.protocol));                 // (the ports have to come after it)
        then(rule->put_LocalPorts(Text(wide(r.ports)).get()));
        then(rule->put_RemoteAddresses(Text(wide(r.remotes)).get()));
        then(rule->put_Direction(NET_FW_RULE_DIR_IN));
        then(rule->put_Profiles(r.profiles));
        then(rule->put_Action(r.allows ? NET_FW_ACTION_ALLOW : NET_FW_ACTION_BLOCK));
        then(rule->put_Enabled(r.on ? VARIANT_TRUE : VARIANT_FALSE));
        return hr;
    }

    static FirewallRule read(const ComPtr<INetFwRule>& rule) {
        FirewallRule r;
        Text t;
        const auto text = [&](HRESULT hr) { return SUCCEEDED(hr) ? narrow(t.wide()) : std::string(); };
        VARIANT_BOOL on = VARIANT_FALSE;
        long protocol = 0, profiles = 0;
        NET_FW_ACTION action = NET_FW_ACTION_BLOCK;
        r.on = SUCCEEDED(rule->get_Enabled(&on)) && on != VARIANT_FALSE;
        rule->get_Protocol(&protocol), rule->get_Profiles(&profiles), rule->get_Action(&action);
        r.protocol = static_cast<int>(protocol), r.profiles = static_cast<int>(profiles), r.allows = action == NET_FW_ACTION_ALLOW;
        r.name = text(rule->get_Name(t.fill()));
        r.group = text(rule->get_Grouping(t.fill()));
        r.service = text(rule->get_ServiceName(t.fill()));
        r.ports = text(rule->get_LocalPorts(t.fill()));
        r.remotes = text(rule->get_RemoteAddresses(t.fill()));
        r.program = text(rule->get_ApplicationName(t.fill()));
        if (r.program.find('%') != std::string::npos) {
            std::wstring full(32768, L'\0');
            const DWORD n = ExpandEnvironmentStringsW(t.wide().c_str(), full.data(), static_cast<DWORD>(full.size()));
            full.resize(n ? n - 1 : 0);
            r.program = narrow(full);
        }
        const std::string adapters = text(rule->get_InterfaceTypes(t.fill())), locals = text(rule->get_LocalAddresses(t.fill()));
        // Rules for apps of the store name no program, and this interface does not say which app they mean; only that they belong to one user tells them from rules for everybody.
        std::string app;
        if (ComPtr<INetFwRule3> store; SUCCEEDED(rule.As(&store))) app = text(store->get_LocalAppPackageId(t.fill())) + (r.program.empty() ? text(store->get_LocalUserOwner(t.fill())) : "");
        r.special = !app.empty() || (!adapters.empty() && _stricmp(adapters.c_str(), "All") != 0) || (!locals.empty() && locals != "*");
        return r;
    }

private:
    bool done(HRESULT hr) { return why = hr, SUCCEEDED(hr); }
    ComPtr<INetFwRules> rules_;
    std::vector<ComPtr<INetFwRule>> seen_;
};

bool read_setup(FirewallSetup& s) {
    ComPtr<INetFwPolicy2> policy;
    if (FAILED(CoCreateInstance(__uuidof(NetFwPolicy2), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&policy)))) return false;
    const auto profile = [&](NET_FW_PROFILE_TYPE2 which) {
        FirewallSetup::Profile p;
        VARIANT_BOOL yes = VARIANT_TRUE;
        NET_FW_ACTION otherwise = NET_FW_ACTION_BLOCK;
        if (SUCCEEDED(policy->get_FirewallEnabled(which, &yes))) p.on = yes != VARIANT_FALSE;
        if (SUCCEEDED(policy->get_BlockAllInboundTraffic(which, &yes))) p.blocks_all = yes != VARIANT_FALSE;
        if (SUCCEEDED(policy->get_DefaultInboundAction(which, &otherwise))) p.lets_in = otherwise == NET_FW_ACTION_ALLOW;
        return p;
    };
    s.domain = profile(NET_FW_PROFILE2_DOMAIN), s.home = profile(NET_FW_PROFILE2_PRIVATE), s.open = profile(NET_FW_PROFILE2_PUBLIC);
    long now = 0;
    s.profiles = likely_network();
    if (!s.profiles && SUCCEEDED(policy->get_CurrentProfileTypes(&now))) s.profiles = static_cast<int>(now);
    NET_FW_MODIFY_STATE state = NET_FW_MODIFY_STATE_OK;
    if (SUCCEEDED(policy->get_LocalPolicyModifyState(&state))) s.rules_count = state != NET_FW_MODIFY_STATE_GP_OVERRIDE;
    s.other_product = other_product();
    return WindowsRules(policy.Get()).list(s.rules);
}

bool is_administrator() {                                     // with the rights in force, not only with the account
    HANDLE token = nullptr;
    TOKEN_ELEVATION e{};
    DWORD n = 0;
    const bool yes = OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token) && GetTokenInformation(token, TokenElevation, &e, sizeof(e), &n) && e.TokenIsElevated;
    if (token) CloseHandle(token);
    return yes;
}

// This program once more, as administrator, for this one job. Windows asks the user.
FirewallChange as_administrator(bool allow, std::string& err) {
    const Com com;
    const std::wstring program = own_program();
    SHELLEXECUTEINFOW x{};
    x.cbSize = sizeof(x);
    x.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI;
    x.lpVerb = L"runas";
    x.lpFile = program.c_str();
    x.lpParameters = allow ? L"--firewall allow" : L"--firewall remove";
    x.nShow = SW_HIDE;
    if (!ShellExecuteExW(&x)) {
        const DWORD e = GetLastError();
        if (e == ERROR_CANCELLED) return FirewallChange::Cancelled;
        err = "Windows did not ask for the administrator (error " + std::to_string(e) + ").";
        return FirewallChange::Failed;
    }
    DWORD code = 1;
    if (x.hProcess) {
        WaitForSingleObject(x.hProcess, 60000);
        GetExitCodeProcess(x.hProcess, &code);
        CloseHandle(x.hProcess);
    }
    if (code == 0) return FirewallChange::Done;
    err = "The firewall was not changed.";
    return FirewallChange::Failed;
}

}  // namespace

std::string firewall_of_the_system::program() { return narrow(own_program()); }

std::optional<Firewall> firewall_of_the_system::look(int port) {
    const Com com;
    FirewallSetup s;
    if (!read_setup(s)) return std::nullopt;
    return verdict(s, program(), port);
}

FirewallChange firewall_of_the_system::change(bool allow, std::string& err) {
    if (!is_administrator()) return as_administrator(allow, err);
    const Com com;
    ComPtr<INetFwPolicy2> policy;
    const HRESULT hr = CoCreateInstance(__uuidof(NetFwPolicy2), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&policy));
    WindowsRules rules(policy.Get());
    if (SUCCEEDED(hr) && change_rules(rules, program(), allow, likely_network(), [](const std::string& file) { return GetFileAttributesW(wide(file).c_str()) != INVALID_FILE_ATTRIBUTES; })) return FirewallChange::Done;
    const HRESULT why = FAILED(hr) ? hr : rules.why;
    char number[32];
    std::snprintf(number, sizeof(number), "0x%08lX", static_cast<unsigned long>(why));
    err = why == E_ACCESSDENIED ? "The firewall was not changed: Windows does not allow it." : std::string("The firewall was not changed (Windows error ") + number + ").";
    return FirewallChange::Failed;
}

bool firewall_of_the_system::would_take(const FirewallRule& rule) {
    const Com com;
    ComPtr<INetFwRule> made;
    if (FAILED(WindowsRules::make(rule, made))) return false;
    const FirewallRule back = WindowsRules::read(made);
    return back.name == rule.name && back.group == rule.group && back.program == rule.program && back.protocol == rule.protocol && back.profiles == rule.profiles && back.allows == rule.allows && back.on == rule.on;
}

// ---------------------------------------------------------------------------------------------------------------------

struct FirewallWatch::Impl {
    std::function<void()> changed;
    HKEY key = nullptr;
    HANDLE event = nullptr, wait = nullptr;
    void ask() const { RegNotifyChangeKeyValue(key, TRUE, REG_NOTIFY_CHANGE_NAME | REG_NOTIFY_CHANGE_LAST_SET | REG_NOTIFY_THREAD_AGNOSTIC, event, TRUE); }
};

FirewallWatch::FirewallWatch(std::function<void()> changed) : p_(std::make_unique<Impl>()) {
    p_->changed = std::move(changed);
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\SharedAccess\\Parameters\\FirewallPolicy", 0, KEY_NOTIFY, &p_->key) != ERROR_SUCCESS) return;
    p_->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    p_->ask();
    RegisterWaitForSingleObject(&p_->wait, p_->event, [](PVOID me, BOOLEAN) {
        static_cast<Impl*>(me)->ask();
        static_cast<Impl*>(me)->changed();
    }, p_.get(), INFINITE, WT_EXECUTEDEFAULT);
}

FirewallWatch::~FirewallWatch() {
    if (p_->wait) UnregisterWaitEx(p_->wait, INVALID_HANDLE_VALUE);                                           // waits for one that is under way
    if (p_->key) RegCloseKey(p_->key);
    if (p_->event) CloseHandle(p_->event);
}

}  // namespace bfuzed
#endif
