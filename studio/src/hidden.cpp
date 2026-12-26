#include "hidden.hpp"

#include <algorithm>

namespace bfuzed::studio {
namespace {
// One word as the parser of the other program reads it back.
std::wstring quoted(const std::wstring& w) {
    if (!w.empty() && w.find_first_of(L" \t\"") == std::wstring::npos) return w;
    std::wstring q = L"\"";
    size_t slashes = 0;
    for (const wchar_t c : w) {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'"') q.append(slashes * 2 + 1, L'\\');
        else q.append(slashes, L'\\');
        q += c;
        slashes = 0;
    }
    q.append(slashes * 2, L'\\');
    return q + L"\"";
}

}  // namespace

std::string text_of_error(DWORD error) {
    wchar_t* words = nullptr;
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, error, 0, reinterpret_cast<wchar_t*>(&words), 0, nullptr);
    std::string s = n ? narrow(std::wstring_view(words, n)) : "error " + std::to_string(error);
    LocalFree(words);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

Handle start_hidden(const std::wstring& program, const std::vector<std::wstring>& words, HANDLE in, HANDLE out, HANDLE err, DWORD& pid, DWORD& error) {
    std::vector<HANDLE> handed = {in, out, err};              // each of them once
    std::sort(handed.begin(), handed.end());
    handed.erase(std::unique(handed.begin(), handed.end()), handed.end());
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> room(size);
    auto* const list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room.data());
    InitializeProcThreadAttributeList(list, 1, 0, &size);
    UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed.data(), handed.size() * sizeof(HANDLE), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in;
    si.StartupInfo.hStdOutput = out;
    si.StartupInfo.hStdError = err;
    si.lpAttributeList = list;
    std::wstring line = quoted(program);
    for (const std::wstring& w : words) line += L" " + quoted(w);
    PROCESS_INFORMATION pi{};
    const BOOL made = CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, program.substr(0, program.find_last_of(L'\\')).c_str(), &si.StartupInfo, &pi);
    error = made ? 0 : GetLastError();
    DeleteProcThreadAttributeList(list);
    if (!made) return Handle();
    CloseHandle(pi.hThread);
    pid = pi.dwProcessId;
    return Handle(pi.hProcess);
}

}  // namespace bfuzed::studio
