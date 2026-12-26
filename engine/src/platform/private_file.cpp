#include "platform/private_file.hpp"

#include <filesystem>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#pragma comment(lib, "advapi32.lib")
#else
#include <sys/stat.h>
#endif

namespace bfuzed {
#ifdef _WIN32

namespace {
std::wstring own_number() {                                   // of the account that runs this program: "S-1-5-21-..."
    std::wstring number;
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return number;
    alignas(TOKEN_USER) char buffer[256];
    DWORD n = 0;
    LPWSTR text = nullptr;
    if (GetTokenInformation(token, TokenUser, buffer, sizeof(buffer), &n) && ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(buffer)->User.Sid, &text)) number = text, LocalFree(text);
    CloseHandle(token);
    return number;
}

}  // namespace

bool keep_private(const std::string& path) {
    const std::wstring me = own_number();
    // everything for the system, the administrators and this account; reading, writing and deleting for whoever sits here (INTERACTIVE); nothing of what the folder would hand down
    const std::wstring rights = L"D:P(A;;FA;;;SY)(A;;FA;;;BA)" + (me.empty() ? L"" : L"(A;;FA;;;" + me + L")") + L"(A;;0x1301bf;;;IU)";
    PSECURITY_DESCRIPTOR d = nullptr;
    PACL list = nullptr;
    BOOL there = FALSE, usual = FALSE;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(rights.c_str(), SDDL_REVISION_1, &d, nullptr)) return false;
    std::wstring file = std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())).wstring();
    const bool ok = GetSecurityDescriptorDacl(d, &there, &list, &usual) && there &&
                    SetNamedSecurityInfoW(file.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, nullptr, nullptr, list, nullptr) == ERROR_SUCCESS;
    LocalFree(d);
    return ok;
}

#else

bool keep_private(const std::string& path) { return ::chmod(path.c_str(), 0600) == 0; }

#endif

}  // namespace bfuzed
