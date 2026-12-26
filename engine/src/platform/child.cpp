#include "platform/child.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <cstring>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
std::string quoted(const std::string& word) {
    if (!word.empty() && word.find_first_of(" \t\"") == std::string::npos) return word;
    std::string q = "\"";
    size_t slashes = 0;
    for (const char c : word) {
        if (c == '\\') { ++slashes; continue; }
        if (c == '"') q.append(slashes * 2 + 1, '\\'), q += '"';
        else q.append(slashes, '\\'), q += c;
        slashes = 0;
    }
    q.append(slashes * 2, '\\');
    return q + "\"";
}

#ifdef _WIN32
std::wstring wide(const std::string& s) {
    std::wstring w(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
    return w;
}

HANDLE g_other = nullptr;
// Ctrl+C is for the other program, which hears it as well. When the window closes or the user signs out, the system ends this process as soon as this returns: not before the other one is through.
BOOL WINAPI leave_it_to_the_other(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) WaitForSingleObject(g_other, INFINITE);
    return TRUE;
}
#endif

}  // namespace

std::string command_line(const std::string& program, const std::vector<std::string>& words) {
    std::string line = quoted(program);
    for (const std::string& w : words) line += " " + quoted(w);
    return line;
}

#ifdef _WIN32
int run_in_terminal(const std::string& program, const std::vector<std::string>& words, std::string& err) {
    std::wstring line = wide(command_line(program, words));
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    HANDLE job = CreateJobObjectW(nullptr, nullptr);          // when this process is ended from outside, the other one goes with it
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job) SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> room(size);
    si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room.data());
    InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &size);
    if (job) UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &job, sizeof(job), nullptr, nullptr);      // from its first moment
    const BOOL made = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &si.StartupInfo, &pi);
    const DWORD why = GetLastError();
    DeleteProcThreadAttributeList(si.lpAttributeList);
    if (!made) {
        err = why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND ? "there is no '" + program + "'" : "Windows did not start '" + program + "' (error " + std::to_string(why) + ")";
        if (job) CloseHandle(job);
        return -1;
    }
    g_other = pi.hProcess;
    SetConsoleCtrlHandler(leave_it_to_the_other, TRUE);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    return static_cast<int>(code);
}
#else
int run_in_terminal(const std::string& program, const std::vector<std::string>& words, std::string& err) {
    std::vector<std::string> all = {program};
    all.insert(all.end(), words.begin(), words.end());
    std::vector<char*> argv;
    for (std::string& w : all) argv.push_back(w.data());
    argv.push_back(nullptr);
    ::execv(program.c_str(), argv.data());
    err = "'" + program + "' was not started (" + std::strerror(errno) + ")";
    return -1;
}
#endif

}  // namespace bfuzed
