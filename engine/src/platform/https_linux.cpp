// https by the system's own libcurl (platform/https.hpp), looked for when something is fetched for the first time: the program runs without it, and nothing of it is needed to build this. Its numbers below are
// part of its binary interface and have not changed since it is called libcurl.so.4.
#ifndef _WIN32
#include "platform/https_system.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <mutex>
#include <string>

namespace bfuzed::https {
namespace {
using Curl = void;                                            // CURL, CURLM
struct Message {                                              // CURLMsg
    int kind;                                                 // 1: a transfer has ended
    Curl* easy;
    union {
        void* whatever;
        int result;
    } data;
};

enum Option {
    kWriteData = 10001, kUrl = 10002, kRange = 10007, kErrorBuffer = 10010, kPostFields = 10015, kUserAgent = 10018, kHttpHeader = 10023, kHeaderData = 10029, kNoProxy = 10177, kWriteFunction = 20011, kHeaderFunction = 20079,
    kSslVersion = 32, kPost = 47, kFollowLocation = 52, kPostFieldSize = 60, kHttpVersion = 84, kBufferSize = 98, kNoSignal = 99, kProxyAuth = 111, kConnectTimeoutMs = 156, kProtocols = 181, kTcpKeepAlive = 213, kPathAsIs = 234,
    kSuppressConnectHeaders = 265
};
constexpr long kHttp11 = 2, kTls12 = 6, kPlainHttp = 1, kHttps = 2, kAnyLogin = ~(1L << 4);
constexpr int kResponseCode = 0x200002, kProxyCode = 0x200016;

struct Library {
    void* lib = nullptr;
    template <class F>
    F* find(const char* name) const { return lib ? reinterpret_cast<F*>(dlsym(lib, name)) : nullptr; }

    int (*global_init)(long) = nullptr;
    Curl* (*easy_init)() = nullptr;
    void (*easy_cleanup)(Curl*) = nullptr;
    void (*easy_reset)(Curl*) = nullptr;
    int (*easy_setopt)(Curl*, int, ...) = nullptr;
    int (*easy_getinfo)(Curl*, int, ...) = nullptr;
    const char* (*easy_strerror)(int) = nullptr;
    void* (*slist_append)(void*, const char*) = nullptr;
    void (*slist_free_all)(void*) = nullptr;
    Curl* (*multi_init)() = nullptr;
    int (*multi_cleanup)(Curl*) = nullptr;
    int (*multi_add)(Curl*, Curl*) = nullptr;
    int (*multi_remove)(Curl*, Curl*) = nullptr;
    int (*multi_perform)(Curl*, int*) = nullptr;
    int (*multi_poll)(Curl*, void*, unsigned, int, int*) = nullptr;       // since 7.66; before that:
    int (*multi_wait)(Curl*, void*, unsigned, int, int*) = nullptr;
    int (*multi_wakeup)(Curl*) = nullptr;                                 // since 7.68; without it cancel() is seen at the next look
    Message* (*multi_info_read)(Curl*, int*) = nullptr;

    Library() {
        for (const char* name : {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl-nss.so.4"})
            if ((lib = dlopen(name, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
        global_init = find<int(long)>("curl_global_init");
        easy_init = find<Curl*()>("curl_easy_init");
        easy_cleanup = find<void(Curl*)>("curl_easy_cleanup");
        easy_reset = find<void(Curl*)>("curl_easy_reset");
        easy_setopt = find<int(Curl*, int, ...)>("curl_easy_setopt");
        easy_getinfo = find<int(Curl*, int, ...)>("curl_easy_getinfo");
        easy_strerror = find<const char*(int)>("curl_easy_strerror");
        slist_append = find<void*(void*, const char*)>("curl_slist_append");
        slist_free_all = find<void(void*)>("curl_slist_free_all");
        multi_init = find<Curl*()>("curl_multi_init");
        multi_cleanup = find<int(Curl*)>("curl_multi_cleanup");
        multi_add = find<int(Curl*, Curl*)>("curl_multi_add_handle");
        multi_remove = find<int(Curl*, Curl*)>("curl_multi_remove_handle");
        multi_perform = find<int(Curl*, int*)>("curl_multi_perform");
        multi_poll = find<int(Curl*, void*, unsigned, int, int*)>("curl_multi_poll");
        multi_wait = find<int(Curl*, void*, unsigned, int, int*)>("curl_multi_wait");
        multi_wakeup = find<int(Curl*)>("curl_multi_wakeup");
        multi_info_read = find<Message*(Curl*, int*)>("curl_multi_info_read");
        usable = global_init && easy_init && easy_cleanup && easy_reset && easy_setopt && easy_getinfo && easy_strerror && slist_append && slist_free_all && multi_init && multi_cleanup && multi_add && multi_remove &&
                 multi_perform && (multi_poll || multi_wait) && multi_info_read && global_init(3) == 0;
    }
    bool usable = false;
};
const Library& curl() {
    static const Library one;                                 // stays loaded: it starts things that cannot be ended cleanly
    return one;
}

// How the system installs it.
std::string how_to_install() {
    std::ifstream f("/etc/os-release");
    std::string family;
    for (std::string line; std::getline(f, line);)
        if (line.rfind("ID=", 0) == 0 || line.rfind("ID_LIKE=", 0) == 0) family += " " + line.substr(line.find('=') + 1);
    const auto is = [&](const char* name) { return family.find(name) != std::string::npos; };
    if (is("debian") || is("ubuntu")) return "sudo apt install libcurl4";
    if (is("fedora") || is("rhel") || is("centos")) return "sudo dnf install libcurl";
    if (is("arch")) return "sudo pacman -S curl";
    if (is("suse")) return "sudo zypper install libcurl4";
    if (is("alpine")) return "apk add libcurl";
    return "the package that brings libcurl.so.4";
}

Trouble trouble_of(int code, long proxy_code) {
    if (proxy_code >= 400) return Trouble::Proxy;
    switch (code) {
        case 0: return Trouble::None;
        case 5:                                               // the proxy has a name that nobody knows,
        case 97: return Trouble::Proxy;                       // or it did not get through
        case 6: return Trouble::Resolve;
        case 7: return Trouble::Connect;
        case 28: return Trouble::Timeout;
        case 58:
        case 60:
        case 77:
        case 83:
        case 90:
        case 91: return Trouble::Certificate;
        case 8:
        case 16:
        case 18:
        case 35:                                              // the line broke while the two sides were still agreeing on the keys
        case 52:
        case 55:
        case 56: return Trouble::Broken;
        default: return Trouble::Other;
    }
}

}  // namespace

struct System {
    std::string agent;
    Limits limits;
};

namespace {
class CurlLine : public Line {
public:
    explicit CurlLine(std::shared_ptr<System> s) : system_(std::move(s)), multi_(curl().multi_init()), easy_(curl().easy_init()) {}
    ~CurlLine() override {
        if (easy_) curl().easy_cleanup(easy_);
        if (multi_) curl().multi_cleanup(multi_);
    }
    void cancel() override {
        cancelled_ = true;
        if (multi_ && curl().multi_wakeup) curl().multi_wakeup(multi_);
    }
    void allow() override { cancelled_ = false; }
    Trouble ask(const Exchange& x, std::string& detail) override;

private:
    using Clock = std::chrono::steady_clock;
    struct Now {                                              // the request under way, for the two callbacks
        CurlLine& line;
        const Exchange& x;
        int status = 0;
        std::vector<std::string> lines;
        bool whole = false;                                   // the head has come to its end
        bool told = false, wanted = true;                     // it was handed on; the rest is wanted
        Clock::time_point heard{};
        bool head() {
            if (told) return wanted;
            told = true;
            return wanted = x.head(status, lines);
        }
    };
    static size_t header(char* p, size_t size, size_t n, void* to);
    static size_t body(char* p, size_t size, size_t n, void* to);

    std::shared_ptr<System> system_;
    Curl* multi_;                                             // keeps the connection open between two requests
    Curl* easy_;
    std::atomic<bool> cancelled_{false};
};

size_t CurlLine::header(char* p, size_t size, size_t n, void* to) {
    Now& now = *static_cast<Now*>(to);
    now.heard = Clock::now();
    std::string line(p, size * n);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.rfind("HTTP/", 0) == 0) {                        // the head of the next answer: that of a proxy or "100 Continue" may come before the right one
        now.lines.clear();
        now.whole = false;
        const size_t space = line.find(' ');
        now.status = space == std::string::npos ? 0 : std::atoi(line.c_str() + space + 1);
    } else if (line.empty()) {
        now.whole = true;
    } else {
        now.lines.push_back(std::move(line));
    }
    return size * n;
}

size_t CurlLine::body(char* p, size_t size, size_t n, void* to) {
    Now& now = *static_cast<Now*>(to);
    if (now.line.cancelled_ || !now.head() || !now.x.body(reinterpret_cast<const uint8_t*>(p), size * n)) {
        now.wanted = false;
        return 0;                                             // ends the transfer
    }
    now.heard = Clock::now();
    return size * n;
}

Trouble CurlLine::ask(const Exchange& x, std::string& detail) {
    if (!multi_ || !easy_) {
        detail = "libcurl gave no handle";
        return Trouble::Other;
    }
    if (cancelled_) return Trouble::Cancelled;
    const Library& c = curl();
    const Limits& limits = system_->limits;
    Now now{*this, x, 0, {}, false, false, true, Clock::now()};
    const std::string range = x.to > x.from ? std::to_string(x.from) + "-" + std::to_string(x.to - 1) : "";
    char words[256] = {};
    c.easy_reset(easy_);                                      // the connection stays
    c.easy_setopt(easy_, kUrl, x.address.c_str());
    c.easy_setopt(easy_, kPathAsIs, 1L);                      // the address goes out as it came: a signed one does not survive being written in another way
    c.easy_setopt(easy_, kUserAgent, system_->agent.c_str());
    if (!range.empty()) c.easy_setopt(easy_, kRange, range.c_str());
    c.easy_setopt(easy_, kFollowLocation, 0L);
    c.easy_setopt(easy_, kProtocols, x.url.secure ? kHttps : kPlainHttp);
    if (!x.url.secure) c.easy_setopt(easy_, kNoProxy, "*");   // a server on this computer (Host::plain): no proxy leads there
    c.easy_setopt(easy_, kSslVersion, kTls12);                // or newer; certificate and name are checked, that is its rule and nothing here changes it
    c.easy_setopt(easy_, kHttpVersion, kHttp11);              // each connection is one of its own: that is what makes several of them faster than one
    c.easy_setopt(easy_, kProxyAuth, kAnyLogin);
    c.easy_setopt(easy_, kSuppressConnectHeaders, 1L);
    c.easy_setopt(easy_, kNoSignal, 1L);
    c.easy_setopt(easy_, kTcpKeepAlive, 1L);
    c.easy_setopt(easy_, kBufferSize, 256L * 1024);
    c.easy_setopt(easy_, kConnectTimeoutMs, static_cast<long>(limits.connect_ms));
    c.easy_setopt(easy_, kErrorBuffer, words);
    c.easy_setopt(easy_, kHeaderFunction, &CurlLine::header);
    c.easy_setopt(easy_, kHeaderData, &now);
    c.easy_setopt(easy_, kWriteFunction, &CurlLine::body);
    c.easy_setopt(easy_, kWriteData, &now);
    struct Lines {
        const Library& c;
        void* first = nullptr;
        ~Lines() { c.slist_free_all(first); }
        void add(const char* line) {
            if (void* const more = c.slist_append(first, line)) first = more;
        }
    } lines{c};
    if (x.load) {
        for (const std::string& line : x.load->lines) lines.add(line.c_str());
        lines.add("Accept:"), lines.add("Expect:");           // libcurl would send these by itself: the first says nothing, with the second it would wait for a word of the server before the body
        c.easy_setopt(easy_, kPost, 1L);
        c.easy_setopt(easy_, kPostFields, x.load->body.data());
        c.easy_setopt(easy_, kPostFieldSize, static_cast<long>(x.load->body.size()));
        c.easy_setopt(easy_, kHttpHeader, lines.first);
    }
    if (c.multi_add(multi_, easy_) != 0) {
        detail = "libcurl did not take the request";
        return Trouble::Other;
    }
    int running = 1, result = -1;
    Trouble t = Trouble::None;
    while (running && t == Trouble::None) {
        if (c.multi_perform(multi_, &running) != 0) t = Trouble::Other;
        else if (cancelled_) t = Trouble::Cancelled;
        else if (!running || !now.wanted) break;
        else if (Clock::now() - now.heard > std::chrono::milliseconds(now.status ? limits.silence_ms : limits.connect_ms + limits.silence_ms)) t = Trouble::Timeout;
        else if (c.multi_poll) c.multi_poll(multi_, nullptr, 0, c.multi_wakeup ? 500 : 100, nullptr);
        else c.multi_wait(multi_, nullptr, 0, 100, nullptr);
    }
    for (int left = 0; const Message* m = c.multi_info_read(multi_, &left);)
        if (m->kind == 1 && m->easy == easy_) result = m->data.result;
    long proxy_code = 0;
    c.easy_getinfo(easy_, kProxyCode, &proxy_code);
    c.multi_remove(multi_, easy_);                            // one that has not ended loses its connection
    if (t == Trouble::Timeout) detail = "no word from the server for " + std::to_string(limits.silence_ms / 1000) + " s";
    if (t == Trouble::Other) detail = "libcurl could not go on";
    if (t != Trouble::None) return t;
    if (!now.wanted) return cancelled_ ? Trouble::Cancelled : Trouble::None;                    // whoever takes it has had enough
    if (result != 0) {
        t = result < 0 ? Trouble::Other : trouble_of(result, proxy_code);
        detail = std::string(words[0] ? words : result < 0 ? "libcurl gave no answer" : c.easy_strerror(result)) + " (libcurl " + std::to_string(result) + ")";
        if (now.status) now.head();                           // what is known of the answer
        return t;
    }
    if (!now.whole) {
        detail = "the connection ended in the middle of the answer";
        return Trouble::Broken;
    }
    now.head();                                               // an answer without a body
    return Trouble::None;
}

}  // namespace

bool available(Answer& why) {
    if (curl().usable) return true;
    why.trouble = Trouble::NoLibrary;
    why.detail = how_to_install();
    return false;
}

std::shared_ptr<System> open_system(const std::string& agent, const Limits& limits, Answer& why) {
    return available(why) ? std::make_shared<System>(System{agent, limits}) : nullptr;
}

std::unique_ptr<Line> open_line(const std::shared_ptr<System>& s) { return std::make_unique<CurlLine>(s); }

}  // namespace bfuzed::https
#endif  // !_WIN32
