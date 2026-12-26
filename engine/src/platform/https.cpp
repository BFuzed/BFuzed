// Addresses, redirects and heads of https (platform/https.hpp): the same on every system.
#include "platform/https_system.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <thread>

#include "product.hpp"

namespace bfuzed::https {
namespace {
constexpr int kMostRedirects = 8;
constexpr size_t kMostSent = 1'200'000, kMostAnswer = 16 << 10;
constexpr auto kTidy = std::chrono::milliseconds(250);        // so long somebody who leaves waits for what he leaves to be cleared away. Most of the time it is a few of them

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
std::string lower(std::string_view s) {
    std::string r(s);
    for (char& c : r) c = lower(c);
    return r;
}
bool digit(char c) { return c >= '0' && c <= '9'; }
std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}
bool number(std::string_view s, uint64_t& v) {
    s = trim(s);
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return !s.empty() && r.ec == std::errc() && r.ptr == s.data() + s.size();
}
std::string unquoted(std::string_view s) {                    // W/"abc" -> abc
    s = trim(s);
    if (s.substr(0, 2) == "W/") s.remove_prefix(2);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
    return std::string(s);
}

// https; http only to this computer itself, and only where the list of hosts says so.
bool secure_enough(const Url& u, const Host& rule) { return u.secure || (rule.plain && (u.host.rfind("127.", 0) == 0 || u.host == "::1")); }

// "Wed, 21 Oct 2015 07:28:00 GMT" as seconds since 1970; -1 when it is not that.
double http_date(std::string_view s) {
    s = trim(s);
    if (s.size() < 29 || s[3] != ',' || s[7] != ' ' || s[11] != ' ' || s[16] != ' ' || s[19] != ':' || s[22] != ':') return -1.0;
    uint64_t day = 0, year = 0, h = 0, m = 0, sec = 0;
    if (!number(s.substr(5, 2), day) || !number(s.substr(12, 4), year) || !number(s.substr(17, 2), h) || !number(s.substr(20, 2), m) || !number(s.substr(23, 2), sec)) return -1.0;
    constexpr std::string_view names = "JanFebMarAprMayJunJulAugSepOctNovDec";
    const size_t at = names.find(s.substr(8, 3));
    if (at == std::string_view::npos || at % 3) return -1.0;
    using namespace std::chrono;
    const year_month_day d{std::chrono::year(static_cast<int>(year)), std::chrono::month(static_cast<unsigned>(at / 3 + 1)), std::chrono::day(static_cast<unsigned>(day))};
    if (!d.ok()) return -1.0;
    return static_cast<double>(sys_days(d).time_since_epoch().count()) * 86400.0 + static_cast<double>(h * 3600 + m * 60 + sec);
}

// The head of one answer. What only the hub's own answer says (the SHA-256, the version) stays when the redirect has led elsewhere.
void read_head(int status, const std::vector<std::string>& lines, Answer& a) {
    a.status = status;
    a.location.clear(), a.etag.clear();
    a.length = a.from = a.total = 0;
    a.retry_after = -1.0;
    std::string message, date, retry, limit;
    for (const std::string& line : lines) {
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string name = lower(trim(std::string_view(line).substr(0, colon)));
        const std::string_view value = trim(std::string_view(line).substr(colon + 1));
        if (name == "location") a.location = value;
        else if (name == "content-length") number(value, a.length);
        else if (name == "etag") a.etag = unquoted(value);
        else if (name == "x-linked-etag") a.linked_etag = lower(unquoted(value));
        else if (name == "x-linked-size") number(value, a.linked_size);
        else if (name == "x-repo-commit") a.commit = value;
        else if (name == "x-error-message") message = value;
        else if (name == "retry-after") retry = value;
        else if (name == "ratelimit") limit = value;
        else if (name == "date") date = value;
        else if (name == "content-range" && lower(value.substr(0, 6)) == "bytes ") {           // bytes 0-99/1234, bytes 0-99/*, bytes */1234
            const std::string_view v = value.substr(6);
            const size_t dash = v.find('-'), slash = v.find('/');
            if (slash != std::string_view::npos) number(v.substr(slash + 1), a.total);
            if (dash != std::string_view::npos && slash != std::string_view::npos && dash < slash) number(v.substr(0, dash), a.from);
        }
    }
    uint64_t seconds = 0;
    if (number(retry, seconds)) {
        a.retry_after = static_cast<double>(seconds);
    } else if (const double then = http_date(retry); then >= 0.0) {                            // by the server's own clock: that of this computer may be wrong
        const double sent = http_date(date);
        const double now = sent >= 0.0 ? sent : std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        a.retry_after = std::max(0.0, then - now);
    } else if (status == 429) {                                                                // RateLimit: "resolvers";r=0;t=186
        const size_t t = limit.find(";t=");
        if (t != std::string::npos && number(std::string_view(limit).substr(t + 3, limit.find_first_of(";,", t + 3) - t - 3), seconds)) a.retry_after = static_cast<double>(seconds);
    }
    if (status >= 400) a.detail = "HTTP " + std::to_string(status) + (message.empty() ? "" : ": " + message.substr(0, 200));
}

bool redirect(int status) { return status == 301 || status == 302 || status == 303 || status == 307 || status == 308; }

bool below(const std::string& host, const std::string& domain) {
    return host == domain || (host.size() > domain.size() && host.compare(host.size() - domain.size(), domain.size(), domain) == 0 && host[host.size() - domain.size() - 1] == '.');
}

}  // namespace

Sources sources() {
    Sources s;
    return s;
}

bool split_url(std::string_view text, Url& u) {
    u = {};
    for (const char c : text)
        if (static_cast<unsigned char>(c) <= 0x20 || static_cast<unsigned char>(c) >= 0x7F || c == '\\' || c == '"' || c == '<' || c == '>') return false;
    const size_t colon = text.find("://");
    if (colon == std::string_view::npos) return false;
    const std::string scheme = lower(text.substr(0, colon));
    if (scheme != "https" && scheme != "http") return false;
    u.secure = scheme == "https";
    u.port = u.secure ? 443 : 80;
    std::string_view rest = text.substr(colon + 3);
    rest = rest.substr(0, rest.find('#'));
    const size_t end = rest.find_first_of("/?");
    std::string_view host = rest.substr(0, end);
    if (end == std::string_view::npos) u.path = "/";
    else u.path = (rest[end] == '?' ? "/" : "") + std::string(rest.substr(end));
    if (host.empty() || host.find('@') != std::string_view::npos) return false;                // a name or a password in an address: never
    std::string_view port;
    if (host.front() == '[') {
        const size_t close = host.find(']');
        if (close == std::string_view::npos) return false;
        if (close + 1 < host.size()) {
            if (host[close + 1] != ':') return false;
            port = host.substr(close + 2);
            if (port.empty()) return false;
        }
        u.host = lower(host.substr(1, close - 1));
        if (u.host.find(':') == std::string::npos || u.host.find_first_not_of("0123456789abcdef:.") != std::string::npos) return false;
    } else {
        const size_t c = host.find(':');
        if (c != std::string_view::npos) {
            port = host.substr(c + 1);
            if (port.empty()) return false;
            host = host.substr(0, c);
        }
        u.host = lower(host);
        if (!u.host.empty() && u.host.back() == '.') u.host.pop_back();
        if (u.host.empty() || u.host.front() == '.' || u.host.find("..") != std::string::npos || u.host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-_") != std::string::npos) return false;
    }
    if (!port.empty()) {
        uint64_t n = 0;
        if (!number(port, n) || n == 0 || n > 65535) return false;
        u.port = static_cast<int>(n);
    }
    return true;
}

std::string join_url(const std::string& base, const std::string& location) {
    Url b;
    if (location.empty() || !split_url(base, b)) return "";
    std::string r;
    if (location.find("://") != std::string::npos && location.find("://") < location.find_first_of("/?#")) {
        r = location;
    } else {
        const std::string scheme = b.secure ? "https://" : "http://";
        if (location.rfind("//", 0) == 0) {
            r = scheme + location.substr(2);
        } else {
            const bool v6 = b.host.find(':') != std::string::npos;
            const std::string root = scheme + (v6 ? "[" + b.host + "]" : b.host) + (b.port == (b.secure ? 443 : 80) ? "" : ":" + std::to_string(b.port));
            const std::string path = b.path.substr(0, b.path.find('?'));
            if (location[0] == '/') r = root + location;
            else if (location[0] == '?') r = root + path + location;
            else r = root + path.substr(0, path.rfind('/') + 1) + location;
        }
    }
    Url check;
    return split_url(r, check) ? r : "";
}

std::string encode_path(std::string_view path) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string r;
    for (const char c : path) {
        const auto b = static_cast<unsigned char>(c);
        if (digit(c) || (lower(c) >= 'a' && lower(c) <= 'z') || c == '-' || c == '.' || c == '_' || c == '~' || c == '/') r += c;
        else r += '%', r += hex[b >> 4], r += hex[b & 15];
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------

const Host* Session::Impl::first(const std::string& host) const {
    for (const Host& h : hosts)
        if (h.name == host) return &h;
    return nullptr;
}

Session::Session(std::string agent, std::vector<Host> hosts, Limits limits) : p_(std::make_unique<Impl>()) {
    p_->agent = std::move(agent);
    p_->hosts = std::move(hosts);
    p_->limits = limits;
    p_->system = open_system(p_->agent, limits, p_->why);
}
Session::~Session() = default;

bool Session::ready(Answer& why) const {
    why = p_->why;
    return p_->system != nullptr;
}

bool may_ask(const std::vector<Host>& hosts, const std::string& url) {
    Url u;
    return split_url(url, u) && std::any_of(hosts.begin(), hosts.end(), [&](const Host& h) { return h.name == u.host && secure_enough(u, h); });
}

struct Connection::Impl {
    Session::Impl& session;
    std::unique_ptr<Line> line;
};

Connection::Connection(Session& s) : p_(new Impl{s.impl(), nullptr}) {
    if (p_->session.system) p_->line = open_line(p_->session.system);
}
Connection::~Connection() = default;
void Connection::cancel() {
    if (p_->line) p_->line->cancel();
}
void Connection::allow() {
    if (p_->line) p_->line->allow();
}

Answer Connection::get(const Request& r, const Sink& sink) {
    Answer a;
    if (!p_->line) return p_->session.why;
    const uint64_t most = r.most ? r.most : r.to > r.from ? r.to - r.from : std::numeric_limits<uint64_t>::max();
    const Host* rule = nullptr;
    std::string address = r.url;
    for (int hop = 0;; ++hop) {
        Url u;
        const auto refuse = [&](const std::string& what) {
            a.trouble = Trouble::Address;
            a.detail = what;
            return a;
        };
        if (!split_url(address, u)) return refuse("not an address: '" + address.substr(0, 200) + "'");
        if (hop == 0) {
            Url origin = u;
            if (!r.led_from.empty() && !split_url(r.led_from, origin)) return refuse("not an address: '" + r.led_from.substr(0, 200) + "'");
            rule = p_->session.first(origin.host);
        }
        if (!rule) return refuse("not one of the hosts that may be asked: '" + u.host + "'");
        if (!secure_enough(u, *rule)) return refuse("not https: '" + u.host + "'");
        if (u.host != rule->name && std::none_of(rule->leads_to.begin(), rule->leads_to.end(), [&](const std::string& d) { return below(u.host, d); }))
            return refuse(rule->name + " led to '" + u.host + "', where it may not lead");
        if (hop > kMostRedirects) return refuse("too many redirects, the last one to '" + u.host + "'");

        a.url = address;
        a.status = 0;
        a.length = 0;
        uint64_t taken = 0;
        bool leads = false, body = false;
        Trouble stopped = Trouble::None;
        Exchange x{u, address, r.from, r.to, {}, {}};
        x.head = [&](int status, const std::vector<std::string>& lines) {
            read_head(status, lines, a);
            leads = redirect(a.status) && !a.location.empty();
            if (leads && r.follow && sink.lead && !sink.lead(a)) stopped = Trouble::Refused;
            if (leads || (a.status != 200 && a.status != 206)) return false;
            if (sink.begin && !sink.begin(a)) {
                stopped = Trouble::Refused;
                return false;
            }
            if (a.length > most) {
                stopped = Trouble::TooMuch;
                a.detail = std::to_string(a.length) + " bytes were announced, " + std::to_string(most) + " are expected";
                return false;
            }
            return body = true;
        };
        x.body = [&](const uint8_t* data, size_t n) {
            if (n > most - taken) {
                stopped = Trouble::TooMuch;
                a.detail = "more bytes came than the " + std::to_string(most) + " that are expected";
                return false;
            }
            taken += n;
            if (sink.take(data, n)) return true;
            stopped = Trouble::Refused;
            return false;
        };
        std::string detail;
        const Trouble t = p_->line->ask(x, detail);
        a.trouble = stopped != Trouble::None ? stopped : t;
        if (stopped == Trouble::None && t != Trouble::None) a.detail = detail;
        if (a.trouble != Trouble::None) return a;
        if (body && a.length && taken < a.length) {           // a server that closes early looks like the end of the body to some
            a.trouble = Trouble::Broken;
            a.detail = "the connection ended after " + std::to_string(taken) + " of " + std::to_string(a.length) + " bytes";
            return a;
        }
        if (!leads || !r.follow) return a;
        const std::string next = join_url(address, a.location);
        if (next.empty()) return refuse("a redirect to what is no address: '" + a.location.substr(0, 200) + "'");
        address = next;
    }
}

Answer get_text(Connection& c, const std::string& url, uint64_t most, std::string& body) {
    body.clear();
    Request r;
    r.url = url;
    r.most = most;
    Sink sink;
    sink.take = [&](const uint8_t* data, size_t n) {
        body.append(reinterpret_cast<const char*>(data), n);
        return true;
    };
    Answer a = c.get(r, sink);
    if (!a.ok()) body.clear();
    return a;
}

// ---------------------------------------------------------------------------------------------------------------------

Receiver receiver() {
    Receiver r;
    return r;
}

namespace {
// A body on its way. It runs on a thread of its own, because looking for a proxy or for the name of a host can hold up a thread for longer than anybody wants to wait; whoever waits can leave at any moment, and
// what is left over ends by itself. Whatever can end quickly has ended before post() returns: the libraries clear up when the program ends, and nobody else may be at work in them then.
struct Sending {
    std::string address;
    Url url;
    std::shared_ptr<const Load> load;
    Limits limits;

    std::mutex mu;                                            // everything below
    std::condition_variable news;
    bool over = false, left = false;                          // it has ended; nobody waits for it any more
    std::shared_ptr<Line> line;
    Answer answer;
    std::string text;

    void leave() {
        std::shared_ptr<Line> open;
        {
            const std::lock_guard<std::mutex> lock(mu);
            left = true;
            open = line;
        }
        news.notify_all();
        if (open) open->cancel();
    }
    void run() {
        Answer a;
        std::string said;
        ask(a, said);                                         // everything of it is closed when this returns
        {
            const std::lock_guard<std::mutex> lock(mu);
            answer = std::move(a), text = std::move(said);
            over = true;
        }
        news.notify_all();
    }

private:
    void ask(Answer& a, std::string& said) {
        const std::shared_ptr<System> system = open_system(kProductName, limits, a);
        const std::shared_ptr<Line> mine = system ? open_line(system) : nullptr;
        {
            const std::lock_guard<std::mutex> lock(mu);
            if (left || !mine) return;
            line = mine;
        }
        Trouble too_much = Trouble::None;
        const auto takes = [&](uint64_t n) { return n <= kMostAnswer || (too_much = Trouble::TooMuch, false); };
        Exchange x{url, address, 0, 0, {}, {}, load};
        a.url = address;
        x.head = [&](int status, const std::vector<std::string>& lines) {
            read_head(status, lines, a);
            return takes(a.length);
        };
        x.body = [&](const uint8_t* data, size_t n) {
            if (!takes(said.size() + n)) return false;
            said.append(reinterpret_cast<const char*>(data), n);
            return true;
        };
        std::string detail;
        const Trouble t = mine->ask(x, detail);
        a.trouble = too_much != Trouble::None ? too_much : t;
        if (a.trouble == Trouble::None && said.size() < a.length) a.trouble = Trouble::Broken, detail = "the connection ended in the middle of the answer";
        if (a.trouble == Trouble::TooMuch) detail = "the answer is longer than " + std::to_string(kMostAnswer) + " bytes";
        if (a.trouble != Trouble::None) a.detail = detail, said.clear();
        const std::lock_guard<std::mutex> lock(mu);
        line.reset();
    }
};

}  // namespace

struct Sender::Impl {
    Receiver to;
    int most_ms = 0;
    std::mutex mu;
    bool cancelled = false;
    std::shared_ptr<Sending> now;
};

Sender::Sender(Receiver to, int most_ms) : p_(std::make_unique<Impl>()) { p_->to = std::move(to), p_->most_ms = most_ms; }
Sender::~Sender() { cancel(); }

void Sender::cancel() {
    std::shared_ptr<Sending> now;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p_->cancelled = true;
        now = p_->now;
    }
    if (now) now->leave();
}

Answer Sender::post(Post p, std::string& text) {
    text.clear();
    const auto refused = [](Trouble t, std::string why) {
        Answer a;
        a.trouble = t, a.detail = std::move(why);
        return a;
    };
    const auto s = std::make_shared<Sending>();
    s->address = p_->to.url + p.path;
    if (p.path.empty() || p.path[0] != '/' || !split_url(s->address, s->url) || s->url.host != p_->to.host.name || !secure_enough(s->url, p_->to.host)) return refused(Trouble::Address, "not an address of the receiver: '" + s->address.substr(0, 200) + "'");
    if (p.body.size() > kMostSent) return refused(Trouble::TooMuch, std::to_string(p.body.size()) + " bytes, " + std::to_string(kMostSent) + " can be sent");
    for (const std::string* line : {&p.type, &p.encoding})
        if (std::any_of(line->begin(), line->end(), [](char c) { return c < 0x20 || c == 0x7F; })) return refused(Trouble::Other, "not a line of a head");
    Load load;
    load.lines.push_back("Connection: close");
    if (!p.type.empty()) load.lines.push_back("Content-Type: " + p.type);
    if (!p.encoding.empty()) load.lines.push_back("Content-Encoding: " + p.encoding);
    load.body = std::move(p.body);
    s->load = std::make_shared<const Load>(std::move(load));
    s->limits = {p_->most_ms, p_->most_ms};
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->cancelled) return refused(Trouble::Cancelled, "");
        p_->now = s;
    }
    std::thread([s] { s->run(); }).detach();
    std::unique_lock<std::mutex> lock(s->mu);
    s->news.wait_for(lock, std::chrono::milliseconds(p_->most_ms), [&] { return s->over || s->left; });
    Answer a;
    if (s->over && !s->left) {
        a = std::move(s->answer), text = std::move(s->text);
    } else {
        a = refused(s->left ? Trouble::Cancelled : Trouble::Timeout, s->left ? "" : "no answer within " + std::to_string((p_->most_ms + 500) / 1000) + " s");
        lock.unlock();
        s->leave();
        lock.lock();
        s->news.wait_for(lock, kTidy, [&] { return s->over; });
    }
    lock.unlock();
    const std::lock_guard<std::mutex> l(p_->mu);
    p_->now.reset();
    return a;
}

}  // namespace bfuzed::https
