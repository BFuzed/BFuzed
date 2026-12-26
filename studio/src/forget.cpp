#include "startup.hpp"

#include "win.hpp"

#include <vector>

#include "names.hpp"

namespace bfuzed::studio {
namespace {
constexpr const wchar_t* kIcons = L"Control Panel\\NotifyIconSettings";

std::wstring own_file() {
    std::wstring s(1024, L'\0');
    s.resize(GetModuleFileNameW(nullptr, s.data(), static_cast<DWORD>(s.size())));
    return s;
}

// Explorer keeps for each icon that ever stood beside the clock whether it lies behind the arrow, under a number, with the path of its program.
void forget_icons() {
    HKEY all = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, kIcons, 0, KEY_READ | KEY_WRITE, &all) != ERROR_SUCCESS) return;
    const std::wstring me = own_file();
    std::vector<std::wstring> ours;
    wchar_t name[256];
    for (DWORD i = 0, n = 256; RegEnumKeyExW(all, i, name, &n, nullptr, nullptr, nullptr, nullptr) == ERROR_SUCCESS; ++i, n = 256) {
        wchar_t path[1024] = L"";
        DWORD size = sizeof(path);
        if (RegGetValueW(all, name, L"ExecutablePath", RRF_RT_REG_SZ, nullptr, path, &size) == ERROR_SUCCESS && CompareStringOrdinal(path, -1, me.c_str(), -1, TRUE) == CSTR_EQUAL) ours.push_back(name);
    }
    for (const std::wstring& n : ours) RegDeleteTreeW(all, n.c_str());
    RegCloseKey(all);
}

}  // namespace

void forget_all() {
    set_startup(false);
    if (startup_now().is == Startup::Is::Off) RegDeleteKeyValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run", kProgramName);
    RegDeleteTreeW(HKEY_CURRENT_USER, (std::wstring(L"Software\\Classes\\AppUserModelId\\") + kAppId).c_str());
    RegDeleteTreeW(HKEY_CURRENT_USER, (std::wstring(L"Software\\Microsoft\\Windows\\CurrentVersion\\Notifications\\Settings\\") + kAppId).c_str());
    forget_icons();
}

}  // namespace bfuzed::studio
