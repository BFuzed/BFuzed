#include "platform/awake.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "product.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include "platform/os.hpp"
#include <powersetting.h>
#include <powrprof.h>
#pragma comment(lib, "powrprof.lib")
#else
#include <cerrno>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
#ifdef _WIN32

// ---------------------------------------------------------------------------------------------------------------- Windows

// One reason to stay awake.
class Hold {
public:
    ~Hold() { let_go(); }
    bool on() const { return request_ != nullptr; }
    bool take(const std::string& why) {
        if (on()) return true;
        std::wstring text(why.begin(), why.end());            // plain letters
        REASON_CONTEXT c{};
        c.Version = POWER_REQUEST_CONTEXT_VERSION;
        c.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
        c.Reason.SimpleReasonString = text.data();
        const HANDLE h = PowerCreateRequest(&c);
        if (h == INVALID_HANDLE_VALUE) return false;
        if (!PowerSetRequest(h, PowerRequestSystemRequired)) { CloseHandle(h); return false; }
        // On computers that only dim down ("modern standby") programs are stopped when the screen goes dark; this keeps this one running. Older ones know it as a second word for the same.
        PowerSetRequest(h, PowerRequestExecutionRequired);
        request_ = h;
        return true;
    }
    void let_go() {
        if (request_) CloseHandle(request_);                  // ends what was asked for with it
        request_ = nullptr;
    }

private:
    HANDLE request_ = nullptr;
};

const char* no_way() { return "Windows did not accept the request to stay awake."; }

std::optional<bool> read_battery() {
    SYSTEM_POWER_STATUS s{};
    constexpr BYTE kNoBattery = 128, kUnknown = 255;
    if (!GetSystemPowerStatus(&s) || s.BatteryFlag == kUnknown || (s.BatteryFlag & kNoBattery)) return std::nullopt;
    return s.ACLineStatus == 0;
}

bool there_is_a_way() { return true; }

// Tells when the plug is pulled or put in again. Only there while it is wanted.
class PlugWatch {
public:
    static constexpr bool kTold = true;                       // by the system, at once
    ~PlugWatch() { stop(); }
    void start(std::function<void()> f) {
        if (watch_) return;
        if (!ear_) ear_ = new Ear;
        {
            const std::lock_guard<std::mutex> lock(ear_->mu);
            ear_->f = std::move(f);
        }
        DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS to{&PlugWatch::heard, ear_};
        HPOWERNOTIFY h = nullptr;
        if (PowerSettingRegisterNotification(&GUID_ACDC_POWER_SOURCE, DEVICE_NOTIFY_CALLBACK, &to, &h) == ERROR_SUCCESS) watch_ = h;
    }
    void stop() {
        if (!watch_) return;
        PowerSettingUnregisterNotification(watch_);
        watch_ = nullptr;
        const std::lock_guard<std::mutex> lock(ear_->mu);
        ear_->f = nullptr;
    }

private:
    struct Ear {                                              // is never given back: a call of the system may still be on its way when the watch has ended
        std::mutex mu;
        std::function<void()> f;
    };
    static ULONG CALLBACK heard(PVOID ear, ULONG, PVOID) {
        Ear& e = *static_cast<Ear*>(ear);
        const std::lock_guard<std::mutex> lock(e.mu);
        if (e.f) e.f();
        return 0;
    }
    HPOWERNOTIFY watch_ = nullptr;
    Ear* ear_ = nullptr;
};

#else

// ---------------------------------------------------------------------------------------------------------------- Linux

// As much of D-Bus as one call needs (dbus.freedesktop.org/doc/dbus-specification.html): a connection to a bus, a method with texts and numbers, and its answer. For processors that have the low byte first.
class Bus {
public:
    ~Bus() { close(); }
    void close() { if (fd_ >= 0) ::close(fd_); fd_ = -1; }

    // `where`: as the environment has it, "unix:path=/run/user/1000/bus;..."
    bool open(const std::string& where) {
        for (size_t at = 0; at < where.size();) {
            const size_t end = std::min(where.find(';', at), where.size());
            if (open_one(where.substr(at, end - at))) return true;
            at = end + 1;
        }
        return false;
    }

    struct Arg {
        Arg(const char* text) : is_text(true), s(text) {}
        Arg(const std::string& text) : is_text(true), s(text) {}
        Arg(uint32_t number) : n(number) {}
        bool is_text = false;
        std::string s;
        uint32_t n = 0;
    };
    struct Answer {
        bool ok = false;
        uint32_t number = 0;                                  // the first value, when it is one
        int file = -1;                                        // a file that came along; the caller's
    };
    Answer call(const char* service, const char* path, const char* interface, const char* method, const std::vector<Arg>& args) {
        std::string body, signature;
        for (const Arg& a : args) {
            signature += a.is_text ? 's' : 'u';
            if (a.is_text) text(body, a.s);
            else number(body, a.n);
        }
        std::string m;
        m += 'l';                                             // low byte first
        m += '\1';                                            // a call,
        m += '\2';                                            // which starts no service that is not there
        m += '\1';
        number(m, static_cast<uint32_t>(body.size()));
        number(m, ++serial_);
        std::string fields;
        field(fields, 1, 'o', path);
        field(fields, 2, 's', interface);
        field(fields, 3, 's', method);
        field(fields, 6, 's', service);
        if (!signature.empty()) field(fields, 8, 'g', signature);
        number(m, static_cast<uint32_t>(fields.size()));
        m += fields;
        align(m, 8);
        m += body;
        Answer a;
        if (!send_all(m)) return a;
        for (int others = 0; others < 100; ++others) {        // signals may come in between
            char kind = 0;
            uint32_t to = 0;
            if (!read_message(kind, to, a)) return a;
            if (to != serial_ || (kind != 2 && kind != 3)) continue;
            a.ok = kind == 2;
            return a;
        }
        return a;
    }

private:
    static void align(std::string& s, size_t n) { while (s.size() % n) s += '\0'; }
    static void number(std::string& s, uint32_t v) {
        align(s, 4);
        s.append(reinterpret_cast<const char*>(&v), 4);
    }
    static void text(std::string& s, const std::string& t) {
        number(s, static_cast<uint32_t>(t.size()));
        s += t;
        s += '\0';
    }
    static void field(std::string& s, char code, char type, const std::string& t) {              // begins 16 bytes behind the message's start, so its own beginning counts as aligned
        align(s, 8);
        s += code;
        s += '\1', s += type, s += '\0';
        if (type == 'g') s += static_cast<char>(t.size()), s += t, s += '\0';
        else text(s, t);
    }

    bool open_one(const std::string& a) {
        if (a.rfind("unix:", 0) != 0) return false;
        const auto value = [&a](const char* name) {
            const std::string key = std::string(name) + "=";
            for (size_t at = 5; at < a.size();) {
                const size_t end = std::min(a.find(',', at), a.size());
                if (a.compare(at, key.size(), key) == 0) {
                    std::string v;
                    for (size_t i = at + key.size(); i < end; ++i)
                        if (a[i] == '%' && i + 2 < end) v += static_cast<char>(std::strtol(a.substr(i + 1, 2).c_str(), nullptr, 16)), i += 2;
                        else v += a[i];
                    return v;
                }
                at = end + 1;
            }
            return std::string();
        };
        const std::string path = value("path"), hidden = value("abstract");
        const std::string name = !path.empty() ? path : hidden.empty() ? std::string() : std::string(1, '\0') + hidden;
        sockaddr_un to{};
        to.sun_family = AF_UNIX;
        if (name.empty() || name.size() >= sizeof(to.sun_path)) return false;
        std::memcpy(to.sun_path, name.data(), name.size());
        close();
        fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0) return false;
        const timeval wait{1, 0};                             // a bus that hangs is as good as none
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
        setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &wait, sizeof(wait));
        const socklen_t size = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + name.size() + (path.empty() ? 0 : 1));
        std::string id, answer;
        for (const char c : std::to_string(::geteuid())) id += '3', id += c;                    // the digits of the user's number in hexadecimal
        const auto say = [&](const std::string& line, const char* wants) { return send_all(line) && read_line(answer) && answer.rfind(wants, 0) == 0; };
        if (::connect(fd_, reinterpret_cast<const sockaddr*>(&to), size) != 0 || !say(std::string(1, '\0') + "AUTH EXTERNAL " + id + "\r\n", "OK")) { close(); return false; }
        say("NEGOTIATE_UNIX_FD\r\n", "AGREE");
        if (!send_all("BEGIN\r\n") || !call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", {}).ok) { close(); return false; }
        return true;
    }

    bool send_all(const std::string& s) {
        for (size_t at = 0; at < s.size();) {
            const ssize_t n = ::send(fd_, s.data() + at, s.size() - at, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            at += static_cast<size_t>(n);
        }
        return true;
    }
    bool read_line(std::string& line) {
        line.clear();
        for (char c = 0; line.size() < 1000;) {
            const ssize_t n = ::recv(fd_, &c, 1, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n != 1) return false;
            if (c == '\n') return true;
            if (c != '\r') line += c;
        }
        return false;
    }
    // Exactly so many bytes; a file that comes along is kept.
    bool read_bytes(std::string& to, size_t size, int& file) {
        to.resize(size);
        for (size_t at = 0; at < size;) {
            iovec part{to.data() + at, size - at};
            alignas(cmsghdr) char room[CMSG_SPACE(sizeof(int) * 4)];
            msghdr m{};
            m.msg_iov = &part, m.msg_iovlen = 1, m.msg_control = room, m.msg_controllen = sizeof(room);
            const ssize_t n = ::recvmsg(fd_, &m, MSG_CMSG_CLOEXEC);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
                if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
                for (size_t i = 0; CMSG_LEN((i + 1) * sizeof(int)) <= c->cmsg_len; ++i) {
                    int fd = -1;
                    std::memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
                    if (file < 0) file = fd;
                    else ::close(fd);
                }
            }
            at += static_cast<size_t>(n);
        }
        return true;
    }
    static uint32_t number_at(const std::string& s, size_t at) {
        uint32_t v = 0;
        if (at + 4 <= s.size()) std::memcpy(&v, s.data() + at, 4);
        return v;
    }
    bool read_message(char& kind, uint32_t& answers, Answer& a) {
        std::string head, rest;
        if (!read_bytes(head, 16, a.file) || head[0] != 'l') return false;
        const size_t body = number_at(head, 4), fields = number_at(head, 12), padded = (fields + 7) / 8 * 8;
        if (body > (1u << 20) || fields > (1u << 20) || !read_bytes(rest, padded + body, a.file)) return false;
        kind = head[1];
        answers = 0;
        for (size_t at = 0; at + 4 <= fields;) {              // {code, one type, value}: of interest is number 5, the call that this answers
            at = (at + 7) / 8 * 8;
            if (at + 4 > fields) break;
            const char code = rest[at], type = rest[at + 2];
            at += 4;
            if (type == 'u') {
                if (code == 5) answers = number_at(rest, at);
                at += 4;
            } else if (type == 'g') {
                at += 2 + static_cast<unsigned char>(rest[at]);
            } else {
                at += 4 + number_at(rest, at) + 1;
            }
        }
        a.number = body >= 4 ? number_at(rest, padded) : 0;
        return true;
    }

    int fd_ = -1;
    uint32_t serial_ = 0;
};

std::string bus_address(const char* variable, const std::string& otherwise) {
    const char* a = std::getenv(variable);
    return a && *a ? a : otherwise;
}

class Hold {
public:
    ~Hold() { let_go(); }
    bool on() const { return lock_ >= 0 || desktop_; }
    bool take(const std::string& why) {
        if (on()) return true;
        // The desktop decides about its own sleep and does not always listen to logind (GNOME); its word lasts as long as this connection. "Suspend" only: the screen may go dark.
        const char* run = std::getenv("XDG_RUNTIME_DIR");
        const std::string slug = product_slug();
        if (session_.open(bus_address("DBUS_SESSION_BUS_ADDRESS", run ? std::string("unix:path=") + run + "/bus" : std::string()))) {
            constexpr uint32_t kSuspend = 4;
            desktop_ = session_.call("org.gnome.SessionManager", "/org/gnome/SessionManager", "org.gnome.SessionManager", "Inhibit", {slug, uint32_t{0}, why, kSuspend}).ok ||
                       session_.call("org.freedesktop.PowerManagement", "/org/freedesktop/PowerManagement/Inhibit", "org.freedesktop.PowerManagement.Inhibit", "Inhibit", {slug, why}).ok;
            if (!desktop_) session_.close();
        }
        // logind: every other computer. Without a desktop of our own nobody presses "sleep" in a menu, but another one's login screen may send the computer to sleep by the clock: then that is held off, too,
        // where the system allows it.
        Bus system;
        if (system.open(bus_address("DBUS_SYSTEM_BUS_ADDRESS", "unix:path=/run/dbus/system_bus_socket"))) {
            for (const char* what : {"sleep:idle", "idle"}) {
                if (desktop_ && std::strcmp(what, "idle") != 0) continue;
                const Bus::Answer a = system.call("org.freedesktop.login1", "/org/freedesktop/login1", "org.freedesktop.login1.Manager", "Inhibit", {what, kProductName, why, "block"});
                if (a.ok) lock_ = a.file;
                else if (a.file >= 0) ::close(a.file);
                if (lock_ >= 0) break;
            }
        }
        return on();
    }
    void let_go() {
        if (lock_ >= 0) ::close(lock_);
        lock_ = -1;
        desktop_ = false;
        session_.close();
    }

private:
    int lock_ = -1;                                           // held as long as this is open
    bool desktop_ = false;
    Bus session_;
};

const char* no_way() { return "This system has no way to keep the computer awake: neither logind (systemd) nor a desktop session answers."; }

std::string line_of(const std::filesystem::path& file) {
    std::ifstream f(file);
    std::string s;
    std::getline(f, s);
    return s;
}

std::optional<bool> read_battery() {
    std::error_code ec;
    bool battery = false, discharging = false, mains = false, plugged = false;
    for (const auto& e : std::filesystem::directory_iterator("/sys/class/power_supply", ec)) {
        const std::string type = line_of(e.path() / "type");
        if (type == "Battery" && line_of(e.path() / "scope") != "Device") {                     // (that would be the battery of a mouse)
            battery = true;
            discharging |= line_of(e.path() / "status") == "Discharging";
        } else if (type == "Mains" || type == "USB") {
            mains |= type == "Mains";
            plugged |= line_of(e.path() / "online") == "1";
        }
    }
    if (!battery) return std::nullopt;
    return mains || plugged ? !plugged : discharging;
}

// Whether it is worth trying; the first try tells the truth.
bool there_is_a_way() { return ::access("/run/systemd/seats", F_OK) == 0 || ::access("/run/systemd/inhibit", F_OK) == 0 || std::getenv("DBUS_SESSION_BUS_ADDRESS"); }

// The system tells it only over a library of its own; so it is looked at twice a minute, and only while there is work.
class PlugWatch {
public:
    static constexpr bool kTold = false;
    void start(const std::function<void()>&) {}
    void stop() {}
};

#endif

std::optional<bool> on_battery() {
    return read_battery();
}

using Clock = std::chrono::steady_clock;

}  // namespace

struct Awake::Impl {
    std::function<void()> changed;
    std::chrono::duration<double> linger{120.0};

    mutable std::mutex mu;
    AwakeRules rules;
    bool downloads = false, replies = false;                  // the work there is
    bool lingers = false;                                     // the last reply has ended a moment ago,
    Clock::time_point until;                                  // and it counts as work until then
    AwakeState now;

    // One thread does all of it, because the system may let it wait (a bus that hangs must not hold up a request). It is there while there is work, asleep, and ends with it.
    std::thread worker;
    bool runs = false, ends = false, news = false;
    std::condition_variable wake;
    Hold for_downloads, for_replies;                          // only the worker touches these two
    bool holds_downloads = false, holds_replies = false;      // and tells here what they are
    PlugWatch plug;                                           // the worker's as well

    bool allowed() const { return rules.on_battery || !now.battery.value_or(false); }
    bool wants_downloads() const { return rules.downloads && downloads && allowed(); }
    bool wants_replies() const { return rules.replies && (replies || lingers) && allowed(); }
    bool work() const { return (rules.downloads && downloads) || (rules.replies && (replies || lingers)); }
    const char* why() const {
        const bool d = rules.downloads && downloads, r = rules.replies && (replies || lingers);
        return d && r ? "downloading and replying" : d ? "downloading" : r ? "replying" : "";
    }

    void told() {                                             // something is another way now; mu is held
        if (ends) return;
        if (!runs) {
            if (!work()) return;
            if (worker.joinable()) worker.join();             // it has ended already
            runs = true;
            worker = std::thread([this] { run(); });
        } else if (wants_downloads() != holds_downloads || wants_replies() != holds_replies || now.why != why()) {
            news = true;                                      // else it is early enough when it wakes by itself: a request after the other costs nothing here
            wake.notify_all();
        }
    }

    void run() {
        std::unique_lock<std::mutex> lock(mu);
        while (!ends) {
            lock.unlock();
            const std::optional<bool> battery = on_battery();
            lock.lock();
            now.battery = battery;
            news = false;
            if (lingers && Clock::now() >= until) lingers = false;
            const bool d = wants_downloads(), r = wants_replies(), watch = battery.has_value() && !rules.on_battery && work();
            const std::string reason = why();
            lock.unlock();
            bool ok = true;
            if (!d) for_downloads.let_go();
            else ok = for_downloads.take(std::string(kProductName) + " is downloading a model.");
            if (!r) for_replies.let_go();
            else ok = for_replies.take(std::string(kProductName) + " is answering a request.") && ok;
            if (watch) plug.start([this] { const std::lock_guard<std::mutex> l(mu); news = true; wake.notify_all(); });
            else plug.stop();
            lock.lock();
            holds_downloads = d, holds_replies = r;           // as far as the system went along: it is not asked again at every step
            AwakeState s = now;
            s.why = reason;
            s.holding = for_downloads.on() || for_replies.on();
            if (d || r) s.possible = ok, s.why_not = ok ? "" : no_way();
            if (!(s == shown)) {
                now = shown = s;
                lock.unlock();
                if (changed) changed();
                lock.lock();
                continue;                                     // meanwhile there may be something new
            }
            if (ends || news) continue;
            if (!work()) break;
            Clock::time_point next = lingers ? until : Clock::now() + std::chrono::duration_cast<Clock::duration>(linger);
            if (watch && !PlugWatch::kTold) next = std::min(next, Clock::now() + std::chrono::seconds(30));
            wake.wait_until(lock, next);
        }
        lock.unlock();
        for_downloads.let_go();
        for_replies.let_go();
        plug.stop();
        lock.lock();
        holds_downloads = holds_replies = false;
        runs = false;
    }
    AwakeState shown;                                         // what `changed` was called for last
};

Awake::Awake(std::function<void()> changed, double linger) : p_(std::make_unique<Impl>()) {
    p_->changed = std::move(changed);
    p_->linger = std::chrono::duration<double>(linger);
    p_->now.battery = on_battery();
    if (!there_is_a_way()) p_->now.possible = false, p_->now.why_not = no_way();
    p_->shown = p_->now;
}

Awake::~Awake() {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p_->ends = true;
        p_->wake.notify_all();
    }
    if (p_->worker.joinable()) p_->worker.join();
}

void Awake::set_rules(const AwakeRules& rules) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->rules = rules;
    p_->told();
}

void Awake::downloads(bool active) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->downloads = active;
    p_->told();
}

void Awake::replies(bool active) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (p_->replies == active) return;
    p_->replies = active;
    p_->lingers = !active && p_->linger.count() > 0.0;
    p_->until = Clock::now() + std::chrono::duration_cast<Clock::duration>(p_->linger);
    p_->told();
}

AwakeState Awake::state() const {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->runs) return p_->now;
    }
    const std::optional<bool> battery = on_battery();         // nobody looks after it now
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (!p_->runs) p_->now.battery = p_->shown.battery = battery;
    return p_->now;
}

std::string to_json(const AwakeState& s) {
    const auto text = [](const std::string& t) { return t.empty() ? std::string("null") : "\"" + t + "\""; };
    return std::string("{\"holding\":") + (s.holding ? "true" : "false") + ",\"why\":" + text(s.why) + ",\"battery\":" + (s.battery ? (*s.battery ? "true" : "false") : "null") + ",\"possible\":" + (s.possible ? "true" : "false") +
           ",\"why_not\":" + text(s.why_not) + "}";
}

}  // namespace bfuzed
