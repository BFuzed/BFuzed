#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "serve/follow_server.hpp"

#include <chrono>
#include <cstdlib>
#include <thread>

#include "cache/load_progress.hpp"
#include "serve/shutdown_signal.hpp"

namespace bfuzed {
namespace {
void let_go() {
    request_shutdown();
    load_progress::give_up();
}

#ifdef _WIN32
bool next_letter(char& c) {
    DWORD n = 0;
    return ReadFile(GetStdHandle(STD_INPUT_HANDLE), &c, 1, &n, nullptr) && n == 1;
}
bool has_server() { return GetFileType(GetStdHandle(STD_INPUT_HANDLE)) == FILE_TYPE_PIPE; }

void wait_for_the_end() {
    char text[64] = {};
    const DWORD n = GetEnvironmentVariableA("BFUZED_LET_GO", text, sizeof(text));
    char* rest = nullptr;
    HANDLE both[2] = {};
    if (n > 0 && n < sizeof(text)) both[0] = reinterpret_cast<HANDLE>(std::strtoull(text, &rest, 10));
    if (rest && *rest == ',') both[1] = reinterpret_cast<HANDLE>(std::strtoull(rest + 1, nullptr, 10));
    if (both[0] && both[1]) {
        WaitForMultipleObjects(2, both, FALSE, INFINITE);
        return;
    }
    // A server that hands over no handles holds the other end of the standard input instead. (Looked at now and then: a read that waits would keep every library waiting that looks at the handle.)
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    while (PeekNamedPipe(in, nullptr, 0, nullptr, nullptr, nullptr) || GetLastError() != ERROR_BROKEN_PIPE) std::this_thread::sleep_for(std::chrono::milliseconds(100));
}
#else
bool next_letter(char& c) {
    ssize_t n = 0;
    do { n = ::read(0, &c, 1); } while (n < 0 && errno == EINTR);
    return n == 1;
}
bool has_server() {
    struct stat s{};
    return ::fstat(0, &s) == 0 && S_ISFIFO(s.st_mode);
}

void wait_for_the_end() {
    pollfd p{0, 0, 0};                                        // the end of a pipe is always told
    while (::poll(&p, 1, -1) < 0 && errno == EINTR) {}
}
#endif

}  // namespace

std::string follow_server() {
    std::string key;
    if (!has_server()) return key;
    for (char c = 0; next_letter(c) && c != '\n';)
        if (c != '\r') key += c;
    std::thread([] {
        wait_for_the_end();
        let_go();
    }).detach();
    return key;
}

}  // namespace bfuzed
