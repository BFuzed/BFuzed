#include "startup.hpp"

#include "win.hpp"

#include <shellapi.h>

#include "names.hpp"

namespace bfuzed::studio {
namespace {
constexpr const wchar_t* kRun = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";
constexpr const wchar_t* kApproved = L"Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run";

std::wstring own_file() {
    std::wstring s(1024, L'\0');
    s.resize(GetModuleFileNameW(nullptr, s.data(), static_cast<DWORD>(s.size())));
    return s;
}

// The program in the entry; empty: there is none.
std::wstring entry() {
    wchar_t line[2048] = L"";
    DWORD n = sizeof(line);
    if (RegGetValueW(HKEY_CURRENT_USER, kRun, kProgramName, RRF_RT_REG_SZ, nullptr, line, &n) != ERROR_SUCCESS) return L"";
    const std::wstring s = line;
    if (!s.empty() && s[0] == L'"') return s.substr(1, s.find(L'"', 1) - 1);
    return s.substr(0, s.find(L" --"));
}

bool same_file(const std::wstring& a, const std::wstring& b) { return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL; }

// The task manager notes beside the entry what the user decided there: the first byte is odd when it is turned off.
bool blocked() {
    unsigned char v[64] = {};
    DWORD n = sizeof(v);
    return RegGetValueW(HKEY_CURRENT_USER, kApproved, kProgramName, RRF_RT_REG_BINARY, nullptr, v, &n) == ERROR_SUCCESS && n > 0 && (v[0] & 1);
}

bool write(const std::wstring& file) {
    HKEY k = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, kRun, 0, nullptr, 0, KEY_SET_VALUE, nullptr, &k, nullptr) != ERROR_SUCCESS) return false;
    const std::wstring line = L"\"" + file + L"\" --startup";
    const bool good = RegSetValueExW(k, kProgramName, 0, REG_SZ, reinterpret_cast<const BYTE*>(line.c_str()), static_cast<DWORD>((line.size() + 1) * sizeof(wchar_t))) == ERROR_SUCCESS;
    RegCloseKey(k);
    return good;
}

}  // namespace

Startup startup_now() {
    const std::wstring e = entry();
    if (e.empty()) return {};
    if (!same_file(e, own_file())) return GetFileAttributesW(e.c_str()) == INVALID_FILE_ATTRIBUTES ? Startup{} : Startup{Startup::Is::Other, narrow(e)};
    return {blocked() ? Startup::Is::Blocked : Startup::Is::On, {}};
}

bool set_startup(bool on) {
    if (on) return write(own_file());
    const Startup now = startup_now();
    if (now.is == Startup::Is::Other || entry().empty()) return true;                                // the entry of another copy is not ours to take away
    return RegDeleteKeyValueW(HKEY_CURRENT_USER, kRun, kProgramName) == ERROR_SUCCESS;
}

bool mend_startup() {
    const std::wstring e = entry();
    return !e.empty() && !same_file(e, own_file()) && GetFileAttributesW(e.c_str()) == INVALID_FILE_ATTRIBUTES && write(own_file());
}

void open_startup_settings() { ShellExecuteW(nullptr, L"open", L"ms-settings:startupapps", nullptr, nullptr, SW_SHOWNORMAL); }

}  // namespace bfuzed::studio
