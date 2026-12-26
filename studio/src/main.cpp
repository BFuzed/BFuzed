// BFuzed Studio.exe: reads the words it was started with, shows the Studio that runs already for this folder, or begins.
#include "win.hpp"

#include <roapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>

#include <cstdlib>
#include <string>

#include "app.hpp"
#include "names.hpp"
#include "places.hpp"
#include "says.hpp"
#include "startup.hpp"
#include "util/folders.hpp"

namespace bfuzed::studio {
namespace {
// A sentence before there is the main window. The answer: the number of the key that was pressed.
int say(const std::string& title, const std::string& text, const std::vector<std::string>& keys, const std::string& theme = "") {
    return ask(title, text, keys, theme == "light" || (theme == "system" && !windows_is_dark()) ? kLight : kDark);
}

// Explorer starts a program out of an archive by taking out this one file into the folder for temporary files: nothing it needs is there.
bool taken_out_alone() {
    const std::wstring here = widen(folders::root());
    wchar_t temporary[MAX_PATH + 1] = {}, whole[MAX_PATH + 1] = {};
    GetTempPathW(MAX_PATH, temporary);
    GetLongPathNameW(temporary, whole, MAX_PATH);
    const size_t n = wcslen(whole);
    return n && here.size() > n && CompareStringOrdinal(here.c_str(), static_cast<int>(n), whole, static_cast<int>(n), TRUE) == CSTR_EQUAL && GetFileAttributesW((here + L"\\bfuzed.exe").c_str()) == INVALID_FILE_ATTRIBUTES;
}

// There is one Studio for each folder. False: none runs, or the user has ended one that did not answer.
bool show_running(const Started& how) {
    const HWND w = FindWindowW(kHostClass, widen(folders::home()).c_str());
    if (!w) return false;
    if (how.show == Started::Tray) return true;
    DWORD pid = 0;
    GetWindowThreadProcessId(w, &pid);
    AllowSetForegroundWindow(pid);
    COPYDATASTRUCT d{static_cast<ULONG_PTR>(how.show == Started::Mini ? 2 : 1), static_cast<DWORD>(how.at.size()), const_cast<char*>(how.at.data())};
    DWORD_PTR heard = 0;
    if (SendMessageTimeoutW(w, WM_COPYDATA, 0, reinterpret_cast<LPARAM>(&d), SMTO_ABORTIFHUNG, 15000, &heard)) return true;
    if (say("BFuzed Studio runs already, but it does not answer.", "It can be ended and started again. Requests that run now go on meanwhile.", {"Start it again", "Close"}, Places(folders::user_data("cache/windows.json")).theme) != 0) return true;
    if (const Handle p(OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid)); p) {
        TerminateProcess(p.get(), 1);
        WaitForSingleObject(p.get(), 5000);
    }
    return false;
}

struct Words {
    Started how;
    std::string home;
    bool forget = false;
};
Words words_of_the_command_line() {
    Words r;
    int n = 0;
    wchar_t** const all = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 1; all && i < n; ++i) {
        const std::wstring w = all[i];
        const auto next = [&] { return i + 1 < n ? std::wstring(all[++i]) : std::wstring(); };
        if (w == L"--tray") r.how.show = Started::Tray;
        else if (w == L"--mini") r.how.show = Started::Mini;
        else if (w == L"--startup") r.how.with_windows = true, r.how.show = Started::Tray;
        else if (w == L"--at") r.how.at = narrow(next());
        else if (w == L"--after") r.how.after = wcstoul(next().c_str(), nullptr, 10);
        else if (w == L"--home") r.home = narrow(next());
        else if (w == L"--forget") r.forget = true;
    }
    LocalFree(all);
    if (!r.home.empty()) r.how.server_words.insert(r.how.server_words.begin(), {L"--home", widen(r.home)});
    return r;
}

int run(HINSTANCE inst) {
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);   // what is loaded later comes from Windows, too
    Words words = words_of_the_command_line();
    if (words.how.server.empty() && taken_out_alone()) return say("Extract the whole folder first.", "BFuzed Studio needs the files beside it.", {"Close"}), 1;
    if (words.forget) return forget_all(), 0;
    std::string err;
    if (!folders::choose_home(words.home, err)) return say("BFuzed Studio cannot start here.", err, {"Close"}), 1;
    if (FAILED(RoInitialize(RO_INIT_SINGLETHREADED))) return 1;
    SetCurrentProcessExplicitAppUserModelID(kAppId);
    words.how.alone = Handle(CreateMutexW(nullptr, FALSE, L"Local\\BFuzed.Studio.Starts"));           // two at the same moment: one after the other, so that the second finds the first
    if (words.how.alone) WaitForSingleObject(words.how.alone.get(), 10000);
    if (!words.how.after && show_running(words.how)) return 0;
    App app(inst, std::move(words.how));
    return app.run();
}

}  // namespace
}  // namespace bfuzed::studio

int WINAPI wWinMain(_In_ HINSTANCE inst, _In_opt_ HINSTANCE, _In_ PWSTR, _In_ int) { return bfuzed::studio::run(inst); }
