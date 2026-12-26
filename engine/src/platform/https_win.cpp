// https by WinHTTP (platform/https.hpp). The requests are asynchronous inside: the thread that asks waits on a condition of its own, so cancel() wakes it at once and only that thread ever touches a handle.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>

#include "platform/https_system.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>

#ifdef _MSC_VER
#pragma comment(lib, "winhttp.lib")
#endif
#ifndef WINHTTP_OPTION_DISABLE_GLOBAL_POOLING
#define WINHTTP_OPTION_DISABLE_GLOBAL_POOLING 195             // since Windows 11
#endif

namespace bfuzed::https {
struct System {
    HINTERNET session = nullptr;
    Limits limits;
    ~System() {
        if (session) WinHttpCloseHandle(session);
    }
};

namespace {
std::wstring wide(const std::string& ascii) { return std::wstring(ascii.begin(), ascii.end()); }

std::string narrow(const wchar_t* s, size_t n) {
    std::string r;
    r.reserve(n);
    for (size_t i = 0; i < n; ++i) r += s[i] < 0x80 ? static_cast<char>(s[i]) : '?';
    return r;
}

std::string words(DWORD code) {                               // of the system for an error
    wchar_t text[400];
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_FROM_HMODULE | FORMAT_MESSAGE_IGNORE_INSERTS, GetModuleHandleW(L"winhttp.dll"), code,
                                   MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US), text, 400, nullptr);
    std::string s = narrow(text, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '.' || s.back() == ' ')) s.pop_back();
    return (s.empty() ? "" : s + " ") + "(WinHTTP " + std::to_string(code) + ")";
}

Trouble trouble_of(DWORD code) {
    switch (code) {
        case ERROR_WINHTTP_NAME_NOT_RESOLVED: return Trouble::Resolve;
        case ERROR_WINHTTP_CANNOT_CONNECT: return Trouble::Connect;
        case ERROR_WINHTTP_TIMEOUT: return Trouble::Timeout;
        case ERROR_WINHTTP_OPERATION_CANCELLED: return Trouble::Cancelled;
        case ERROR_WINHTTP_CONNECTION_ERROR:
        case ERROR_WINHTTP_INVALID_SERVER_RESPONSE:
        case ERROR_WINHTTP_SECURE_CHANNEL_ERROR: return Trouble::Broken;                        // the line broke while the two sides were still agreeing on the keys
        case ERROR_WINHTTP_SECURE_FAILURE:
        case ERROR_WINHTTP_SECURE_CERT_DATE_INVALID:
        case ERROR_WINHTTP_SECURE_CERT_CN_INVALID:
        case ERROR_WINHTTP_SECURE_INVALID_CA:
        case ERROR_WINHTTP_SECURE_INVALID_CERT:
        case ERROR_WINHTTP_SECURE_CERT_REVOKED:
        case ERROR_WINHTTP_SECURE_CERT_WRONG_USAGE:
        case ERROR_WINHTTP_SECURE_CERT_REV_FAILED:
        case ERROR_WINHTTP_CLIENT_AUTH_CERT_NEEDED: return Trouble::Certificate;
        case ERROR_WINHTTP_LOGIN_FAILURE: return Trouble::Proxy;
        default: return Trouble::Other;
    }
}

std::string certificate_words(DWORD flags) {
    if (flags & WINHTTP_CALLBACK_STATUS_FLAG_CERT_DATE_INVALID) return "the certificate is not valid at the date of this computer";
    if (flags & WINHTTP_CALLBACK_STATUS_FLAG_CERT_CN_INVALID) return "the certificate belongs to another host";
    if (flags & WINHTTP_CALLBACK_STATUS_FLAG_INVALID_CA) return "nobody whom this computer trusts has signed the certificate";
    if (flags & WINHTTP_CALLBACK_STATUS_FLAG_CERT_REVOKED) return "the certificate has been revoked";
    return "the certificate is not valid";
}

constexpr DWORD kMostRead = 256u << 10, kLeastRead = 4u << 10;

// What a request tells while it runs. It lives until WinHTTP has let go of the request (HANDLE_CLOSING), however the thread that asked left it.
struct Op {
    std::mutex mu;
    std::condition_variable cv;
    enum Event { Nothing, Sent, Head, Read, Failed } event = Nothing;
    DWORD error = 0, bytes = 0, certificate = 0;
    std::vector<uint8_t> buffer = std::vector<uint8_t>(kMostRead);
    std::shared_ptr<const Load> load;                         // what is sent
};

void CALLBACK told(HINTERNET, DWORD_PTR context, DWORD status, LPVOID info, DWORD length) {
    auto* const held = reinterpret_cast<std::shared_ptr<Op>*>(context);
    if (!held) return;
    if (status == WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING) {
        delete held;                                          // the last word about this request
        return;
    }
    Op& op = **held;
    {
        const std::lock_guard<std::mutex> lock(op.mu);
        switch (status) {
            case WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE: op.event = Op::Sent; break;
            case WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE: op.event = Op::Head; break;
            case WINHTTP_CALLBACK_STATUS_READ_COMPLETE:
                op.event = Op::Read;
                op.bytes = length;
                break;
            case WINHTTP_CALLBACK_STATUS_SECURE_FAILURE: op.certificate = info ? *static_cast<const DWORD*>(info) : 0; return;
            case WINHTTP_CALLBACK_STATUS_REQUEST_ERROR:
                op.event = Op::Failed;
                op.error = static_cast<const WINHTTP_ASYNC_RESULT*>(info)->dwError;
                break;
            default: return;
        }
    }
    op.cv.notify_all();
}

class WinLine : public Line {
public:
    explicit WinLine(std::shared_ptr<System> s) : system_(std::move(s)) {}
    ~WinLine() override {
        if (connect_) WinHttpCloseHandle(connect_);
    }
    void cancel() override {
        std::shared_ptr<Op> op;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            cancelled_ = true;
            op = op_;
        }
        if (!op) return;
        { const std::lock_guard<std::mutex> lock(op->mu); }   // whoever is about to wait has seen it
        op->cv.notify_all();
    }
    void allow() override {
        const std::lock_guard<std::mutex> lock(mu_);
        cancelled_ = false;
    }
    Trouble ask(const Exchange& x, std::string& detail) override;

private:
    bool cancelled() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return cancelled_;
    }
    Trouble wait(Op& op, Op::Event for_what, int ms, std::string& detail) const;

    std::shared_ptr<System> system_;
    HINTERNET connect_ = nullptr;                             // the server that was asked last
    std::string host_;
    int port_ = 0;
    mutable std::mutex mu_;
    bool cancelled_ = false;
    std::shared_ptr<Op> op_;                                  // the request under way
    DWORD read_ = 32u << 10;                                  // bytes asked for at once
};

Trouble WinLine::wait(Op& op, Op::Event for_what, int ms, std::string& detail) const {
    std::unique_lock<std::mutex> lock(op.mu);
    const bool came = op.cv.wait_for(lock, std::chrono::milliseconds(ms), [&] { return op.event != Op::Nothing || cancelled(); });
    const Op::Event event = op.event;
    op.event = Op::Nothing;
    if (event == for_what) return Trouble::None;
    if (event == Op::Failed) {
        const Trouble t = trouble_of(op.error);
        detail = t == Trouble::Certificate ? certificate_words(op.certificate) : words(op.error);
        return t;
    }
    if (cancelled()) return Trouble::Cancelled;
    if (came) return Trouble::Other;
    detail = "no word from the server for " + std::to_string(ms / 1000) + " s";
    return Trouble::Timeout;
}

Trouble WinLine::ask(const Exchange& x, std::string& detail) {
    const auto failed = [&] {
        const DWORD code = GetLastError();
        detail = words(code);
        return trouble_of(code);
    };
    if (!connect_ || host_ != x.url.host || port_ != x.url.port) {
        if (connect_) WinHttpCloseHandle(connect_);
        host_ = x.url.host, port_ = x.url.port;
        const std::string name = host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]";
        connect_ = WinHttpConnect(system_->session, wide(name).c_str(), static_cast<INTERNET_PORT>(port_), 0);
        if (!connect_) return failed();
    }
    // the address goes out as it came: a signed one does not survive being written in another way
    const DWORD flags = (x.url.secure ? WINHTTP_FLAG_SECURE : 0) | WINHTTP_FLAG_ESCAPE_DISABLE | WINHTTP_FLAG_ESCAPE_DISABLE_QUERY;
    const HINTERNET request = WinHttpOpenRequest(connect_, x.load ? L"POST" : L"GET", wide(x.url.path).c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!request) return failed();
    struct Closer {
        HINTERNET h;
        ~Closer() { WinHttpCloseHandle(h); }                  // ends whatever is under way
    } const closer{request};

    const auto op = std::make_shared<Op>();
    op->load = x.load;
    auto* const held = new std::shared_ptr<Op>(op);
    DWORD_PTR context = reinterpret_cast<DWORD_PTR>(held);
    if (!WinHttpSetOption(request, WINHTTP_OPTION_CONTEXT_VALUE, &context, sizeof(context))) {
        delete held;
        return failed();
    }
    DWORD off = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_REDIRECTS;
    WinHttpSetOption(request, WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof(off));
    if (!x.url.secure) {                                      // a server on this computer (Host::plain): no proxy leads there
        WINHTTP_PROXY_INFO none{WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr};
        WinHttpSetOption(request, WINHTTP_OPTION_PROXY, &none, sizeof(none));
    }
    // how long is waited is counted here (wait); the system's own limits are only wider
    const Limits& limits = system_->limits;
    WinHttpSetTimeouts(request, limits.connect_ms, limits.connect_ms, limits.silence_ms * 2, limits.silence_ms * 2);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (cancelled_) return Trouble::Cancelled;
        op_ = op;
    }
    struct Leaver {
        WinLine& line;
        ~Leaver() {
            const std::lock_guard<std::mutex> lock(line.mu_);
            line.op_.reset();
        }
    } const leaver{*this};

    std::wstring lines_too;
    if (x.to > x.from) lines_too = L"Range: bytes=" + std::to_wstring(x.from) + L"-" + std::to_wstring(x.to - 1) + L"\r\n";
    if (x.load)
        for (const std::string& line : x.load->lines) lines_too += wide(line) + L"\r\n";
    char* const load = x.load && !x.load->body.empty() ? const_cast<char*>(x.load->body.data()) : nullptr;                      // (it is only read)
    const DWORD load_bytes = load ? static_cast<DWORD>(x.load->body.size()) : 0;
    DWORD status = 0;
    for (int round = 0;; ++round) {
        if (!WinHttpSendRequest(request, lines_too.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : lines_too.c_str(), lines_too.empty() ? 0 : static_cast<DWORD>(lines_too.size()), load, load_bytes, load_bytes, context)) return failed();
        Trouble t = wait(*op, Op::Sent, limits.connect_ms * 2 + limits.silence_ms, detail);
        if (t == Trouble::None && !WinHttpReceiveResponse(request, nullptr)) return failed();
        if (t == Trouble::None) t = wait(*op, Op::Head, limits.silence_ms, detail);
        if (t != Trouble::None) return t;
        DWORD size = sizeof(status);
        if (!WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX)) return failed();
        if (status != 407 || round > 0) break;
        // a proxy that wants to know who is there: the user's own login of Windows, if it takes that
        DWORD supported = 0, preferred = 0, target = 0;
        if (!WinHttpQueryAuthSchemes(request, &supported, &preferred, &target) || target != WINHTTP_AUTH_TARGET_PROXY) break;
        const DWORD scheme = supported & WINHTTP_AUTH_SCHEME_NEGOTIATE ? WINHTTP_AUTH_SCHEME_NEGOTIATE : supported & WINHTTP_AUTH_SCHEME_NTLM ? WINHTTP_AUTH_SCHEME_NTLM : 0;
        if (!scheme || !WinHttpSetCredentials(request, WINHTTP_AUTH_TARGET_PROXY, scheme, nullptr, nullptr, nullptr)) break;
        lines_too.clear();                                    // they stay with the request
    }
    if (status == 407) {
        detail = "HTTP 407: the proxy wants a login";
        return Trouble::Proxy;
    }
    DWORD key = 0, key_size = sizeof(key);                    // an error before there was a secure connection is not that of the server: a proxy does not lead there
    if (status >= 400 && x.url.secure && (!WinHttpQueryOption(request, WINHTTP_OPTION_SECURITY_KEY_BITNESS, &key, &key_size) || !key)) {
        detail = "HTTP " + std::to_string(status) + " from the proxy";
        return Trouble::Proxy;
    }

    DWORD size = 0;
    WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &size, WINHTTP_NO_HEADER_INDEX);
    std::wstring raw(size / sizeof(wchar_t), L'\0');
    if (size && !WinHttpQueryHeaders(request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw.data(), &size, WINHTTP_NO_HEADER_INDEX)) return failed();
    std::vector<std::string> lines;
    for (size_t at = 0; at < raw.size();) {
        size_t end = raw.find(L"\r\n", at);
        if (end == std::wstring::npos) end = raw.size();
        if (end > at) lines.push_back(narrow(raw.data() + at, end - at));
        at = end + 2;
    }
    if (!x.head(static_cast<int>(status), lines)) return Trouble::None;

    // A read ends when all it asked for is there, not when something is: so on a slow line little is asked for at once (what has come is seen, and little is lost when it breaks), on a fast one much.
    for (;;) {
        const auto began = std::chrono::steady_clock::now();
        if (!WinHttpReadData(request, op->buffer.data(), read_, nullptr)) return failed();
        const Trouble t = wait(*op, Op::Read, limits.silence_ms, detail);
        if (t != Trouble::None) return t;
        if (op->bytes == 0) return Trouble::None;
        const auto took = std::chrono::steady_clock::now() - began;
        if (took < std::chrono::milliseconds(30)) read_ = std::min(read_ * 2, kMostRead);
        else if (took > std::chrono::milliseconds(120)) read_ = std::max(read_ / 2, kLeastRead);
        if (!x.body(op->buffer.data(), op->bytes)) return Trouble::None;
    }
}

}  // namespace

bool available(Answer&) { return true; }

std::shared_ptr<System> open_system(const std::string& agent, const Limits& limits, Answer& why) {
    auto s = std::make_shared<System>();
    s->limits = limits;
    s->session = WinHttpOpen(wide(agent).c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, WINHTTP_FLAG_ASYNC);
    if (!s->session) {
        why.trouble = Trouble::Other;
        why.detail = words(GetLastError());
        return nullptr;
    }
    DWORD tls = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    if (!WinHttpSetOption(s->session, WINHTTP_OPTION_SECURE_PROTOCOLS, &tls, sizeof(tls))) {   // a Windows that does not know the newer one
        tls = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
        WinHttpSetOption(s->session, WINHTTP_OPTION_SECURE_PROTOCOLS, &tls, sizeof(tls));
    }
    BOOL yes = TRUE;                                          // IPv4 is tried soon when IPv6 does not answer
    WinHttpSetOption(s->session, WINHTTP_OPTION_IPV6_FAST_FALLBACK, &yes, sizeof(yes));
    WinHttpSetOption(s->session, WINHTTP_OPTION_DISABLE_GLOBAL_POOLING, &yes, sizeof(yes));    // its connections end with it, instead of staying open for whoever comes next in this program
    if (WinHttpSetStatusCallback(s->session, told, WINHTTP_CALLBACK_FLAG_ALL_COMPLETIONS | WINHTTP_CALLBACK_FLAG_HANDLES | WINHTTP_CALLBACK_FLAG_SECURE_FAILURE, 0) == WINHTTP_INVALID_STATUS_CALLBACK) {
        why.trouble = Trouble::Other;
        why.detail = words(GetLastError());
        return nullptr;
    }
    return s;
}

std::unique_ptr<Line> open_line(const std::shared_ptr<System>& s) { return std::make_unique<WinLine>(s); }

}  // namespace bfuzed::https
#endif  // _WIN32
