#ifdef _WIN32
#include "platform/os.hpp"
#include <cstdlib>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#else
#include <cstdlib>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "platform/browser.hpp"

namespace bfuzed {
#ifdef _WIN32

bool open_in_browser(const std::string& address) {
    const std::wstring wide(address.begin(), address.end());  // (an address of ours: ASCII)
    return reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", wide.c_str(), nullptr, nullptr, SW_SHOWNORMAL)) > 32;
}

std::string way_in(int) { return {}; }
bool no_screen() { return std::getenv("SSH_CONNECTION") != nullptr; }

bool own_console() {
    DWORD ids[2];
    return GetConsoleProcessList(ids, 2) == 1;
}

#else

namespace {
bool is_set(const char* name) {
    const char* const s = std::getenv(name);
    return s && *s;
}
bool has_screen() { return is_set("DISPLAY") || is_set("WAYLAND_DISPLAY"); }

}  // namespace

std::string way_in(int port) {
    if (has_screen() || !is_set("SSH_CONNECTION")) return {};
    char name[256] = {};
    ::gethostname(name, sizeof(name) - 1);
    const char* const user = std::getenv("USER");
    const std::string p = std::to_string(port);
    return "ssh -L " + p + ":localhost:" + p + " " + (user ? std::string(user) + "@" : std::string()) + name;
}

bool open_in_browser(const std::string& address) {
    if (!has_screen()) return false;
    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    for (const int fd : {0, 1, 2}) posix_spawn_file_actions_addopen(&files, fd, "/dev/null", O_RDWR, 0);
    std::string program = "xdg-open", url = address;
    char* const argv[] = {program.data(), url.data(), nullptr};
    pid_t pid = 0;
    const int e = ::posix_spawnp(&pid, "xdg-open", &files, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&files);
    if (e != 0) return false;
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {}
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool no_screen() { return !has_screen(); }
bool own_console() { return false; }

#endif

}  // namespace bfuzed
