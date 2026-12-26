#include "server/access_parts.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>

#include "platform/private_file.hpp"
#include "product.hpp"
#include "serve/api_json.hpp"
#include "server/doors.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr double kADay = 86400.0;
constexpr size_t kMostNames = 500;
constexpr double kOutsideAgain = 60.0, kOutsideOther = 5.0;   // the last visit from outside is told now and then, not each time
constexpr double kNamesAgain = 5.0;
constexpr double kLooksAgain = 10.0;
constexpr size_t kMostPrograms = 200;

bool names_all(const std::string& host) { return host == "0.0.0.0" || host == "::"; }
bool names_here(const std::string& host) {
    const std::optional<Ip> ip = read_ip(host);
    return host == "localhost" || (ip && is_loopback(*ip));
}

// The secret that a program sends: in the header of the one API or of the other.
std::vector<std::string> sent_secrets(const HttpRequest& req) {
    std::vector<std::string> r;
    std::string a = req.header("authorization");
    static constexpr std::string_view kBearer = "bearer ";
    if (a.size() > kBearer.size() && std::equal(kBearer.begin(), kBearer.end(), a.begin(), [](char want, char is) { return want == (is >= 'A' && is <= 'Z' ? is - 'A' + 'a' : is); })) a.erase(0, kBearer.size());
    for (const std::string& s : {a, req.header("x-api-key"), req.header("api-key")})
        if (!s.empty()) r.push_back(s);
    return r;
}

bool matches(const std::string& given, const std::string& real, const secrets::Digest& digest) { return !real.empty() && secrets::same(secrets::digest(secrets::as_written(given, real)), digest); }

std::string minutes(double seconds) {
    const int m = static_cast<int>((seconds + 59.0) / 60.0);
    return seconds <= 90.0 ? "a minute" : std::to_string(m) + " minutes";
}

// The names under which the user has put the server on the internet are those of the websites that he lets in: the page at https://ai.example.org is then our own one.
std::vector<std::string> outside_names(const std::vector<std::string>& websites) {
    std::vector<std::string> r;
    for (const std::string& w : websites)
        if (const size_t at = w.find("://"); at != std::string::npos && w.find('*') == std::string::npos && w.compare(0, 4, "http") == 0)
            if (std::string host = host_of(std::string_view(w).substr(at + 3)); !host.empty()) r.push_back(std::move(host));
    return r;
}

// What has changed, for the log and the terminal. No secret stands in it.
void say_changes(const AccessRules& a, const AccessRules& b) {
    const auto say = [](const char* s) { console::say("%s\n", s); };
    if (a.network != b.network)
        say(b.network == Network::Local ? "network access off: only this computer reaches the server" : b.network == Network::Key ? "network access on, API key needed" : "network access on, no API key needed");
    if (a.manage != b.manage && (b.network != Network::Local || b.behind_proxy))
        say(b.manage == ManageOthers::Off ? "other devices can no longer manage the server" : b.manage == ManageOthers::Token ? "other devices can manage the server with the admin token" : "anyone on the network can manage the server");
    if (!a.key.empty() && a.key != b.key) say("API key changed, the old one is refused");
    if (!a.token.empty() && a.token != b.token) say("admin token changed, the old one is refused");
    if (a.ask_local != b.ask_local) say(b.ask_local ? "programs on this computer need the API key now" : "programs on this computer no longer need the API key");
    if (a.behind_proxy != b.behind_proxy) say(b.behind_proxy ? "behind a proxy: every client counts as another device" : "no longer behind a proxy: clients on this computer count as such");
    if (a.any_website != b.any_website || a.websites != b.websites) {
        std::string list;
        for (const std::string& w : b.websites) list += (list.empty() ? "" : ", ") + w;
        if (b.any_website) say("any website may use the server");
        else console::say("websites that may use the server: %s\n", list.empty() ? "none" : list.c_str());
    }
}

// Who is kept out, and what can be done about it. That others get in needs no word.
void say_firewall(const Firewall& f) {
    if (f.lets == Firewall::Lets::Nobody) console::warn("%s\n", console::reason(f.brief));
    else if (!f.brief.empty()) console::say("firewall: %s\n", console::reason(f.brief));
    if (!f.rule.empty()) console::detail("firewall rule that decides: %s\n", f.rule.c_str());
}

std::string of_container(const std::string& host, const std::string& program) {
    return host.find("docker") != std::string::npos || program.find("docker") != std::string::npos ? "Docker" : host.find("containers.internal") != std::string::npos ? "Podman" : "a container";
}

std::string without_exe(const std::string& program) { return program.size() > 4 && program.compare(program.size() - 4, 4, ".exe") == 0 ? program.substr(0, program.size() - 4) : program; }

// The tunnel or proxy among those that may be at the other end; empty: none.
std::string forwarder(const OtherEnd& end) {
    for (const std::string& name : end.one_of)
        if (passes_on(name) == Passes::Forwards) return name;
    return passes_on(end.program) == Passes::Forwards ? end.program : std::string();
}

bool is_ours(const std::string& program) {                     // the terminal's front and Studio: they are the interface, too
    std::string name = program;
    for (char& c : name) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".exe") == 0) name.resize(name.size() - 4);
    return name == product_slug() || name == product_slug() + " studio";
}

}  // namespace

const char* word(Network n) { return n == Network::Local ? "local" : n == Network::Key ? "key" : "open"; }
const char* word(ManageOthers m) { return m == ManageOthers::Off ? "off" : m == ManageOthers::Token ? "token" : "open"; }

std::string cookie_of(const HttpRequest& req, const std::string& name) {
    const std::string all = req.header("cookie");
    for (size_t at = 0; at < all.size();) {
        const size_t end = std::min(all.find_first_of(";,", at), all.size());                                // (',': two headers of this name have been put together)
        const size_t from = all.find_first_not_of(' ', at);
        if (from < end && all.compare(from, name.size() + 1, name + "=") == 0) return all.substr(from + name.size() + 1, end - from - name.size() - 1);
        at = end + 1;
    }
    return {};
}

// ---------------------------------------------------------------------------------------------------------------------
// One request
// ---------------------------------------------------------------------------------------------------------------------

std::shared_ptr<const Access::Impl::State> Access::Impl::now() const {
    const std::lock_guard<std::mutex> lock(mu);
    return state;
}

void Access::Impl::put(State s) {
    s.key = secrets::digest(s.rules.key), s.token = secrets::digest(s.rules.token);
    s.us.outside = outside_names(s.rules.websites);
    auto next = std::make_shared<const State>(std::move(s));
    const std::lock_guard<std::mutex> lock(mu);
    state = std::move(next);
}

void Access::Impl::look_around(State& s) {
    s.nets = net_addresses();
    s.us.names = computer_names();
    s.us.addresses.clear();
    for (const NetAddress& a : s.nets) s.us.addresses.push_back(to_text(a.ip));
}

std::string Access::Impl::counted_as(const Sight& at) {
    const std::string way = at.place == Place::Through ? "through " : "";
    const std::optional<Ip> ip = read_ip(at.address);
    if (!ip || !ip->six) return way + at.address;
    Ip net = *ip;                                             // one device has as many IPv6 addresses as it likes, but all in its network
    std::fill(net.bytes.begin() + 8, net.bytes.end(), uint8_t{0});
    return way + to_text(net);
}

// Where a guest of a tunnel comes from is only his own word, and with a new one for each try he would never have to wait. That matters where a secret of the user's own could be guessed.
std::string Access::Impl::crowd_of(const State& s, const Sight& at) {
    const auto guessed = [](const std::string& secret) { return !secret.empty() && !secrets::made_here(secret); };
    return at.place == Place::Through && (guessed(s.rules.key) || (others_manage(s) && guessed(s.rules.token))) ? "through" : "";
}

void Access::Impl::was_right(const State& s, const Sight& at, bool with_token) {
    if (with_token || !others_manage(s) || s.rules.token.empty()) return tries.right(counted_as(at), rule_now());
    // With the key alone he could still be guessing at the token: his wrong ones stay.
    if (secrets::made_here(s.rules.token)) tries.known(counted_as(at), rule_now());
}

void Access::Impl::was_wrong(const State& s, const Sight& at, const secrets::Digest& given, const std::string& name) {
    if (tries.wrong(counted_as(at), crowd_of(s, at), given, rule_now())) console::warn("%s blocked for a while: wrong keys\n", name.c_str());
}

bool Access::Impl::in_own_network(const State& s, const std::string& address) const {
    const std::optional<Ip> ip = read_ip(address);
    if (!ip) return false;
    if (is_private(*ip)) return true;
    if (!ip->six) return false;
    // At home every device has a public IPv6 address as well. It is one of ours when it is in the same network as an adapter of this computer that is in a private one, too.
    return std::any_of(s.nets.begin(), s.nets.end(), [&](const NetAddress& six) {
        return six.ip.six && six.bits >= 64 && in_net(*ip, six.ip, six.bits) &&
               std::any_of(s.nets.begin(), s.nets.end(), [&](const NetAddress& four) { return four.adapter == six.adapter && !four.ip.six && is_private(four.ip) && !is_link_local(four.ip); });
    });
}

OtherEnd Access::Impl::at_the_other_end(const HttpRequest& req) const {
    return opt.other_end ? opt.other_end(req) : other_end(req.peer, req.peer_port, doors ? doors->is_own(req.door) ? doors->own_port() : doors->port() : 0);
}

bool Access::Impl::looks_closer(const HttpRequest& req) {
    const std::lock_guard<std::mutex> lock(mu);
    if (tunnel_here) return true;
    if (known_programs.size() < kMostPrograms && known_programs.insert(req.header("user-agent") + '\n' + req.header("host")).second) return true;
    if (const double t = rule_now(); working && !want_look && (looked_at == 0.0 || t - looked_at > rule_time(kLooksAgain))) {
        looked_at = t;
        want_look.emplace();
        want_look->peer = req.peer, want_look->peer_port = req.peer_port, want_look->door = req.door;
        wake.notify_all();
    }
    return false;
}

void Access::Impl::has_forwarded(const std::string& program) {
    if (!tunnel_here) console::warn("%s does not mark forwarded requests; its clients count as other devices\n", without_exe(program).c_str());
    tunnel_here = true;
}

Access::Impl::Seen Access::Impl::see(const HttpRequest& req, const State& s, Caller& c, bool with_program) {
    Seen x;
    x.at = look_at(req, s.us, s.rules.behind_proxy);
    Sight& at = x.at;
    if (doors && doors->is_own(req.door) && (at.page == Page::Own || at.page == Page::None)) {
        const std::string shown = cookie_of(req, "bfuzed-door"), said = req.query.compare(0, 5, "door=") == 0 ? req.query.substr(5, req.query.find('&') - 5) : std::string();
        x.own_door = secrets::same(secrets::digest(shown.empty() ? said : shown), secrets::digest(door_token));
    }
    x.person = at.place == Place::Here || x.own_door;
    if (!x.own_door && (at.place == Place::Here ? with_program || looks_closer(req) : with_program && at.sign == kBehindProxy)) {
        const OtherEnd end = at_the_other_end(req);
        const std::string through = forwarder(end);
        c.program = through.empty() ? end.program : through;
        x.own_door = is_ours(end.program) && (at.page == Page::Own || at.page == Page::None);
        if (at.place == Place::Here && !through.empty()) {
            at.place = Place::Through, at.sign = through;
            const std::lock_guard<std::mutex> lock(mu);
            has_forwarded(through);
        }
        x.person = x.own_door || (at.place == Place::Here && passes_on(end.program) == Passes::Nothing);
    }
    c.local = at.place == Place::Here || x.own_door;           // not a container: it may use the model like any program here, but the files of this computer are not its own
    x.website = at.page == Page::Site && !s.rules.any_website && !is_listed(s.rules.websites, at.origin);
    if (x.website) return x;

    // What was given for a secret before. Only our own page has a use for it: every page at this address, whatever its port, makes the browser send it along.
    if (at.page == Page::Own || at.page == Page::None)
        if (const std::string value = cookie_of(req, cookie_name()); !value.empty())
            if (const auto d = s.devices.find(secrets::digest(value)); d != s.devices.end() && d->second.of == secrets::to_hex(d->second.by_token ? s.token : s.key)) {
                (d->second.by_token ? x.token : x.key) = true;
                x.id = d->second.id, x.name = d->second.name;
            }
    if (const std::vector<std::string> sent = sent_secrets(req); !sent.empty()) {
        x.given = true;
        if (counts(x)) x.wait = tries.wait(counted_as(at), crowd_of(s, at), rule_now());
        for (const std::string& one : sent) {
            if (x.wait > 0.0) break;
            const bool key = matches(one, s.rules.key, s.key), token = matches(one, s.rules.token, s.token);
            x.key = x.key || key, x.token = x.token || token;
            if (!key && !token) x.wrong.push_back(secrets::digest(one));
        }
    }
    return x;
}

bool Access::Impl::needs_key(const State& s, const Seen& x) const {
    if (x.own_door) return false;
    if (x.at.place == Place::Here || x.at.place == Place::Inside) return s.rules.ask_local && !(x.person && x.at.page == Page::Own);
    // What comes out of a tunnel or a proxy needs it whatever it says of itself: where it comes from is only its own word.
    return s.rules.network != Network::Open || x.at.place == Place::Through || !in_own_network(s, x.at.address);
}

bool Access::Impl::may_manage(const State& s, const Seen& x) const {
    const bool page_of_ours = x.at.page == Page::Own || x.at.page == Page::None;
    if (x.person && page_of_ours) return !needs_key(s, x) || x.key || x.token;
    if (x.person && x.token) return true;                     // another page of this computer that sends the token
    if (!others_manage(s)) return false;
    return x.token || (s.rules.manage == ManageOthers::Open && x.at.place == Place::Device && page_of_ours && in_own_network(s, x.at.address));
}

// A network inside this computer, to which this address belongs: "Docker", "WSL"; empty: none does.
std::string Access::Impl::inside_net(const State& s, const std::string& address) const {
    if (const std::optional<Ip> ip = read_ip(address))
        for (const NetAddress& a : s.nets)
            if (a.kind == NetKind::Virtual && in_net(*ip, a.ip, a.bits)) return a.name;
    return {};
}

void Access::Impl::somebody_from_outside(const std::string& address, const std::string& name, bool by_network) {
    const double t = wall_now();
    {
        const std::lock_guard<std::mutex> lock(mu);
        outside_at = t;
        if (by_network) came_in_at = t;
        if (t - outside_told < (outside_address == address && outside_name == name ? kOutsideAgain : kOutsideOther)) return;
        outside_address = address, outside_name = name, outside_told = t;
    }
    tell();
}

Caller Access::who(const HttpRequest& req, Right needed) {
    Impl& p = *p_;
    Caller c;
    std::shared_ptr<const Impl::State> s = p.now();
    if (needed == Right::Open) {                              // whoever it is
        const Sight at = look_at(req, s->us, s->rules.behind_proxy);
        c.local = at.place == Place::Here;
        return c;
    }
    Impl::Seen x = p.see(req, *s, c, needed >= Right::See);
    if (!x.at.by_our_name || x.website) {                     // has this computer got another name meanwhile, or another address?
        bool again = false;
        {
            const std::lock_guard<std::mutex> lock(p.mu);
            again = rule_now() - p.names_at > kNamesAgain;
            if (again) p.names_at = rule_now();
        }
        if (again) {
            {
                const std::lock_guard<std::mutex> one(p.change_m);
                Impl::State fresh = *p.now();
                Impl::look_around(fresh);
                p.put(std::move(fresh));
            }
            s = p.now();
            c = Caller();
            x = p.see(req, *s, c, needed >= Right::See);
        }
    }

    const bool named = x.at.by_our_name || x.key || x.token || x.own_door;
    c.uses = !x.website && named && (!p.needs_key(*s, x) || x.key || x.token);
    if (needed >= Right::See && !x.website && named) c.manages = p.may_manage(*s, x);
    c.uses = c.uses || c.manages;

    if (x.at.place == Place::Inside && !x.own_door) {
        c.device = x.name.empty() ? of_container(x.at.host, c.program) : x.name;
    } else if (!c.local) {
        const std::string inside = x.at.place == Place::Device ? p.inside_net(*s, x.at.address) : "";
        c.device = x.name.empty() && !inside.empty() ? inside + ", " + x.at.address : x.name;
        if (c.device.empty()) {
            const std::optional<Ip> ip = read_ip(x.at.address);
            const std::lock_guard<std::mutex> lock(p.mu);
            const auto known = p.names.find(x.at.address);
            if (known != p.names.end() && !known->second.empty()) c.device = known->second;
            else if (ip) c.device = x.at.address;
            else c.device = !c.program.empty() ? without_exe(c.program) : x.at.place == Place::Through ? "a proxy" : "another device";
            if (ip && known == p.names.end() && p.names.size() < kMostNames && p.working && p.in_own_network(*s, x.at.address)) {                          // who that is takes the network a while to say
                p.names[x.at.address];
                p.want_names.push_back(*ip);
                p.wake.notify_all();
            }
        }
        const bool perhaps_here = x.at.sign == kBehindProxy && x.at.address.empty();                       // everybody counts as another device then, whoever sits here, too
        if (inside.empty() && !perhaps_here) p.somebody_from_outside(x.at.address, c.device, x.at.place == Place::Device);
    }
    if (Impl::counts(x)) {
        // A wrong one counts wherever the answer tells that it was wrong, also beside a right key: from Right::See on it tells whether he may manage. What a program sends where nothing is asked for does not count.
        const bool told = needed == Right::Use || !Impl::others_manage(*s) ? !c.uses : !c.manages;
        for (const secrets::Digest& one : x.wrong)
            if (told) p.was_wrong(*s, x.at, one, c.device);
        if (x.given && x.wait <= 0.0 && x.wrong.empty()) p.was_right(*s, x.at, x.token);
    }
    if (!x.id.empty()) {
        const std::lock_guard<std::mutex> lock(p.mu);
        p.last[x.id] = wall_now();
    }
    return c;
}

Denied Access::Impl::explain(const State& s, const Seen& x, Right needed) const {
    const auto no = [](int status, std::string code, std::string reason, std::string message, double wait = 0.0) {
        Denied d;
        d.status = status, d.code = std::move(code), d.reason = std::move(reason), d.message = std::move(message), d.retry_after = static_cast<int>(wait + 0.999);
        return d;
    };
    const std::string here = computer.empty() ? "its own computer" : computer;
    if (x.website) {
        const std::string which = x.at.origin.empty() || x.at.origin == "null" || x.at.origin.compare(0, 5, "file:") == 0 ? "A web page that does not say where it comes from" : "The website " + x.at.origin;
        return no(403, "website_not_allowed", "website", which + " may not use this server. Whoever looks after the server can allow it, under API: \"Allow other websites\".");
    }
    const bool wrong = !x.wrong.empty();
    if (!x.at.by_our_name && !x.key && !x.token && x.wait <= 0.0 && !(wrong && needs_key(s, x)))
        return no(403, "unknown_host", "name", "This server does not know itself by the name '" + x.at.host + "'. Use its address, send the API key, or allow this name under API: \"Allow other websites\".");
    if (x.wait > 0.0) return no(429, "too_many_tries", "too_many_tries", "Too many wrong keys. Try again in " + minutes(x.wait) + ".", x.wait);

    const bool local = x.at.place == Place::Here || x.at.place == Place::Inside, by_token = others_manage(s);
    if (needed == Right::Manage && (!needs_key(s, x) || x.key || x.token)) {                                  // he may use it, and wants more
        if (x.at.page == Page::Local || x.at.page == Page::App) return no(403, "forbidden", "page", "Only the interface of this server may do that, or whoever sends the admin token.");
        if (x.at.place == Place::Here && !x.person && !by_token) return no(403, "forbidden", "proxy", "What comes through a proxy may not manage this server, because it could come from anybody. Open the interface without the proxy.");
        if (by_token) return no(401, "admin_token_needed", wrong ? "wrong_token" : "no_token", wrong ? "This is not the admin token of this server." : "This needs the admin token.");
        return no(403, "forbidden", "managed_there", "This server is managed on " + here + "." + (x.at.place == Place::Through && x.at.sign != kBehindProxy ? " (This request came through a tunnel or a proxy: " + x.at.sign + ".)" : ""));
    }
    if (needed == Right::Manage && by_token && !local) return no(401, "admin_token_needed", wrong ? "wrong_token" : "no_token", wrong ? "This is not the admin token of this server." : "This needs the admin token.");
    if (s.rules.key.empty() && !local)
        return no(403, "forbidden", "closed", x.at.place == Place::Through ? "What comes through a tunnel or a proxy needs the API key of this server, and none is set."
                                              : s.rules.network == Network::Open ? "This server is open to the devices in its own network. From outside of it an API key is needed, and none is set."
                                                                                 : "This server is for programs on its own computer.");
    if (wrong) return no(401, "invalid_api_key", "wrong_key", "This is not the API key of this server.");
    return no(401, "invalid_api_key", "no_key", "This server needs its API key: put it into the field \"API key\" of your program (Authorization: Bearer, or x-api-key).");
}

Denied Access::check(const HttpRequest& req, const Caller& who, Right needed) {
    if (needed == Right::Manage ? who.manages : needed != Right::Open && who.uses) return {};
    const std::shared_ptr<const Impl::State> s = p_->now();
    if (needed == Right::Open) {
        // What can be sent there is a key or a token. No page from elsewhere tries them out in somebody's browser.
        if (req.method != "POST") return {};
        Impl::Seen x;
        x.at = look_at(req, s->us, s->rules.behind_proxy);
        x.website = x.at.page == Page::Site;
        return x.website ? p_->explain(*s, x, needed) : Denied();
    }
    Caller again;
    const Impl::Seen x = p_->see(req, *s, again, needed >= Right::See || !who.program.empty());
    Denied no = p_->explain(*s, x, needed);
    // The interface asks him for the key or the token itself, or says where the server is managed: he is no program that was turned away.
    if (x.at.page == Page::Own && (no.reason == "no_key" || no.reason == "no_token" || no.reason == "managed_there")) no.reason.clear();
    return no;
}

std::string Access::cors(const HttpRequest& req, const Caller&, Right) {
    std::string origin = req.header("origin");
    if (origin.empty()) return {};
    const std::shared_ptr<const Impl::State> s = p_->now();
    const Sight at = look_at(req, s->us, s->rules.behind_proxy);
    if (at.page == Page::Own || at.page == Page::None || (at.page == Page::Site && !s->rules.any_website && !is_listed(s->rules.websites, at.origin))) return {};
    std::string lines = "Access-Control-Allow-Origin: " + origin + "\r\nVary: Origin\r\n";
    if (req.method != "OPTIONS") return lines + "Access-Control-Expose-Headers: X-Request-Id, X-Seed, Retry-After\r\n";
    std::string sends = req.header("access-control-request-headers");
    if (sends.empty() || sends.size() > 4000 || sends.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_, ") != std::string::npos) sends = "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta";
    lines += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: " + sends + "\r\nAccess-Control-Max-Age: 600\r\n";
    if (!req.header("access-control-request-private-network").empty()) lines += "Access-Control-Allow-Private-Network: true\r\n";                            // some browsers ask whether a page may reach into a network at all
    return lines;
}

std::string Access::own(const Caller& who) const {
    const std::shared_ptr<const Impl::State> s = p_->now();
    const std::string o = JsonObject()("may", who.manages ? "manage" : who.uses ? "use" : "nothing")("local", who.local)("key_required", who.local ? s->rules.ask_local : s->rules.network != Network::Open).str();
    return o.substr(1, o.size() - 2);
}

std::string Access::door_token() const { return p_->door_token; }

std::string Access::with_website(const std::string& origin) const {
    AccessRules r = p_->now()->rules;
    if (const std::string clean = clean_origin(origin); !clean.empty() && !is_listed(r.websites, clean)) r.websites.push_back(clean);
    return JsonObject()("websites", websites_json(r)).str();
}

// ---------------------------------------------------------------------------------------------------------------------
// What is kept
// ---------------------------------------------------------------------------------------------------------------------

std::optional<Network> network_of(const std::string& w) { return w == "local" ? std::optional(Network::Local) : w == "key" ? std::optional(Network::Key) : w == "open" ? std::optional(Network::Open) : std::nullopt; }
std::optional<ManageOthers> manage_of(const std::string& w) { return w == "off" ? std::optional(ManageOthers::Off) : w == "token" ? std::optional(ManageOthers::Token) : w == "open" ? std::optional(ManageOthers::Open) : std::nullopt; }

Json websites_json(const AccessRules& r) {
    if (r.any_website) return json_of(std::string("any"));
    if (r.websites.empty()) return json_of(std::string("own"));
    Json list;
    list.type = Json::Arr;
    for (const std::string& w : r.websites) list.a.push_back(json_of(w));
    return list;
}

Json rules_json(const AccessRules& r) {
    Json j;
    j.type = Json::Obj;
    j.o = {{"network", json_of(std::string(word(r.network)))}, {"listen", json_of(r.listen.empty() ? std::string("auto") : r.listen)}, {"ask_local", json_of(r.ask_local)},
           {"manage_others", json_of(std::string(word(r.manage)))}, {"websites", websites_json(r)}, {"behind_proxy", json_of(r.behind_proxy)}};
    return j;
}

AccessRules read_rules(const Json& j) {
    AccessRules r;
    const auto text = [&](const char* name) { const Json* v = j.get(name); return v && v->is_str() ? v->s : std::string(); };
    r.network = network_of(text("network")).value_or(Network::Local);
    r.manage = manage_of(text("manage_others")).value_or(ManageOthers::Off);
    r.listen = text("listen");
    if (!read_ip(r.listen)) r.listen.clear();                 // "auto"
    json_bool(j.get("ask_local"), r.ask_local);
    json_bool(j.get("behind_proxy"), r.behind_proxy);
    if (const Json* w = j.get("websites"); w && w->is_str()) r.any_website = w->s == "any";
    else if (w && w->type == Json::Arr)
        for (const Json& x : w->a)
            if (const std::string clean = x.is_str() ? clean_origin(x.s) : ""; !clean.empty() && std::find(r.websites.begin(), r.websites.end(), clean) == r.websites.end()) r.websites.push_back(clean);
    std::string err;
    if (secrets::usable(text("key"), err)) r.key = text("key");
    if (secrets::usable(text("token"), err)) r.token = text("token");
    return r;
}

void Access::Impl::load() {
    std::string note;
    file = read_own_json(opt.file, note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    saved = read_rules(file);
    State s;
    if (const Json* j = file.get("id"); j && j->is_str() && j->s.size() == 8 && j->s.find_first_not_of("0123456789abcdef") == std::string::npos) id = j->s;
    if (id.empty()) id = secrets::random_hex(4);
    if (const Json* list = file.get("devices"); list && list->type == Json::Obj)
        for (const auto& [name, j] : list->o) {
            Device d;
            const auto text = [&](const char* key) { const Json* v = j.get(key); return v && v->is_str() ? v->s : std::string(); };
            d.id = name, d.name = text("name"), d.address = text("address"), d.of = text("of");
            json_bool(j.get("by_token"), d.by_token);
            json_bool(j.get("stays"), d.stays);
            json_number(j.get("since"), d.since);
            json_number(j.get("last"), d.last);
            if (name.size() > 1 && name[0] == 'd') last_device = std::max(last_device, std::atoi(name.c_str() + 1));
            secrets::Digest value{};
            const std::string hex = text("value");
            if (hex.size() != 64 || hex.find_first_not_of("0123456789abcdef") != std::string::npos || (!d.stays && wall_now() - d.last > kADay)) continue;
            for (size_t i = 0; i < 32; ++i) value[i] = static_cast<uint8_t>(std::strtoul(hex.substr(i * 2, 2).c_str(), nullptr, 16));
            last[d.id] = d.last;
            s.devices[value] = std::move(d);
        }

    // The command line: for this run.
    AccessRules& r = s.rules;
    r = saved;
    if (!opt.key.empty()) r.key = opt.key;
    if (!opt.token.empty()) r.token = opt.token, r.manage = ManageOthers::Token;
    if (opt.ask_local) r.ask_local = *opt.ask_local;
    if (opt.manage) r.manage = *opt.manage;
    if (opt.behind_proxy) r.behind_proxy = true;
    for (const std::string& w : opt.websites) {
        if (w == "any" || w == "*") r.any_website = true;
        else if (const std::string clean = clean_origin(w); clean.empty()) console::warn("--cors-origins: ignored '%s', expected an address like https://example.com\n", w.c_str());
        else r.websites.push_back(clean);
    }
    if (!opt.host.empty()) {
        r.network = names_here(opt.host) ? Network::Local : r.key.empty() ? Network::Open : saved.network == Network::Open && opt.key.empty() ? Network::Open : Network::Key;
        r.listen = names_here(opt.host) || names_all(opt.host) ? "" : opt.host;
    }
    const bool made = complete(r, saved);
    // Those who were let in for a secret that is another one now.
    std::erase_if(s.devices, [&](const auto& one) {
        const auto of = [&](const AccessRules& from) { return secrets::to_hex(secrets::digest(one.second.by_token ? from.token : from.key)); };
        return one.second.of != of(r) && one.second.of != of(saved);
    });
    look_around(s);
    names_at = rule_now();
    put(std::move(s));
    std::string err;
    if (made && !save(err)) console::warn("%s\n", console::reason(err));
}

// What the rules need and nobody has made yet. True: something was.
bool Access::Impl::complete(AccessRules& now, AccessRules& kept) {
    bool made = false;
    if (now.behind_proxy && now.manage == ManageOthers::Off) now.manage = ManageOthers::Token;                // else nobody could manage the server any more: this computer counts as another device, too
    if ((now.network == Network::Key || (now.behind_proxy && now.network == Network::Local)) && now.key.empty()) now.key = kept.key = secrets::new_key(), made = true;
    if (now.manage == ManageOthers::Token && now.token.empty()) now.token = kept.token = secrets::new_token(), made = true;
    return made;
}

bool Access::Impl::save(std::string& err) {
    const std::shared_ptr<const State> s = now();
    Json j = rules_json(saved);
    j.o.insert(j.o.begin(), {{"version", Json{Json::Num, false, "1", {}, {}}}, {"id", json_of(id)}});
    if (!saved.key.empty()) j.o.emplace_back("key", json_of(saved.key));
    if (!saved.token.empty()) j.o.emplace_back("token", json_of(saved.token));
    Json list;
    list.type = Json::Obj;
    {
        const std::lock_guard<std::mutex> lock(mu);
        for (const auto& [value, d] : s->devices) {
            Json one;
            const auto number = [](double v) { return Json{Json::Num, false, json_text(v), {}, {}}; };
            const auto seen = last.find(d.id);
            one.type = Json::Obj;
            one.o = {{"name", json_of(d.name)}, {"address", json_of(d.address)}, {"by_token", json_of(d.by_token)}, {"stays", json_of(d.stays)}, {"since", number(d.since)}, {"last", number(seen == last.end() ? d.last : seen->second)},
                     {"value", json_of(secrets::to_hex(value))}, {"of", json_of(d.of)}};
            list.o.emplace_back(d.id, std::move(one));
        }
    }
    j.o.emplace_back("devices", std::move(list));
    static constexpr const char* kOurs[] = {"version", "id", "network", "listen", "ask_local", "manage_others", "websites", "behind_proxy", "key", "token", "devices"};
    for (const auto& [name, value] : file.o)                  // what a newer version has put there
        if (std::find_if(std::begin(kOurs), std::end(kOurs), [&](const char* k) { return name == k; }) == std::end(kOurs)) j.o.emplace_back(name, value);
    if (!write_whole(opt.file, json_dumps(j) + "\n", err, true)) return false;
    keep_private(opt.file);
    std::error_code ec;
    if (const std::string before = opt.file + ".old"; std::filesystem::exists(std::filesystem::path(reinterpret_cast<const char8_t*>(before.c_str())), ec)) keep_private(before);
    return true;
}

std::string Access::Impl::host(const State& s) const {
    if (s.rules.network == Network::Local) return "127.0.0.1";
    if (s.rules.listen.empty()) return "0.0.0.0";
    const std::optional<Ip> ip = read_ip(s.rules.listen);
    if (ip && is_loopback(*ip)) return "127.0.0.1";           // only a proxy on this computer lets others in
    return std::any_of(s.nets.begin(), s.nets.end(), [&](const NetAddress& a) { return a.ip == ip; }) ? s.rules.listen : "127.0.0.1";                             // an address that is gone: the doors open when it comes back
}

Access::Impl::Refused Access::Impl::change(const AccessWish& w, const std::string& keep, std::string& not_saved) {
    const std::lock_guard<std::mutex> one(change_m);
    const std::shared_ptr<const State> before = now();
    State next = *before;
    AccessRules kept = saved;
    std::string err;
    if (w.websites || w.any_website) {
        const bool any = w.any_website.value_or(false);
        for (AccessRules* r : {&next.rules, &kept}) {
            r->any_website = any;
            if (w.websites) r->websites = *w.websites;
            else if (!any) r->websites.clear();
        }
    }
    if (w.listen && !w.listen->empty()) {
        const std::optional<Ip> ip = read_ip(*w.listen);
        const std::vector<NetAddress> nets = net_addresses();
        if (!ip || (!is_loopback(*ip) && std::none_of(nets.begin(), nets.end(), [&](const NetAddress& a) { return a.ip == *ip; }))) return {400, "invalid_value", "listen", "'" + *w.listen + "' is no address of this computer.", ""};
        next.nets = nets;
    }
    for (const std::optional<std::string>* s : {&w.key, &w.token})
        if (*s && !secrets::usable(**s, err)) return {400, "invalid_value", "value", err, ""};
    for (AccessRules* r : {&next.rules, &kept}) {
        if (w.network) r->network = *w.network;
        if (w.manage) r->manage = *w.manage;
        if (w.ask_local) r->ask_local = *w.ask_local;
        if (w.behind_proxy) r->behind_proxy = *w.behind_proxy;
        if (w.listen) r->listen = *w.listen;
        if (w.key) r->key = *w.key;
        if (w.token) r->token = *w.token;
    }
    AccessRules& r = next.rules;
    if (w.manage && *w.manage != ManageOthers::Off && !others_come(next)) return {409, "forbidden", "manage_others", "Other devices can manage this server only when they reach it: choose a network access first.", ""};
    if (w.network && *w.network == Network::Local && !r.behind_proxy) r.manage = kept.manage = ManageOthers::Off;                                            // whoever opens the network again decides it anew
    complete(r, kept);
    if (!r.key.empty() && r.key == r.token) return {400, "invalid_value", "value", "The API key and the admin token have to be different.", ""};

    if (r.token != before->rules.token || r.key != before->rules.key)                                         // whoever makes a new secret need not show it himself
        for (auto& [value, d] : next.devices)
            if (d.id == keep && !keep.empty()) d.of = secrets::to_hex(secrets::digest(d.by_token ? r.token : r.key));

    const std::string from = host(*before), to = door(next);
    if (doors && doors->port() != 0 && doors->host() != to) {
        PortLook why;
        if (!doors->move(doors->port(), to, why)) return {409, "port_taken", "network", why.text, "\"port\":" + port_json(why, next_free_port(doors->port() + 1, to))};
    }
    if (w.key) key_before = before->rules.key;
    if (w.token) token_before = before->rules.token;
    const bool outside_changed = r.network != before->rules.network, local_changed = r.ask_local != before->rules.ask_local;
    const bool others_out = outside_changed || r.key != before->rules.key || r.token != before->rules.token || r.manage != before->rules.manage || r.behind_proxy != before->rules.behind_proxy || from != host(next);
    say_changes(before->rules, r);
    put(std::move(next));
    saved = std::move(kept);
    save(not_saved);
    if (outside_changed) {
        const std::lock_guard<std::mutex> lock(mu);
        outside_name.clear(), outside_address.clear(), outside_at = outside_told = came_in_at = 0.0;
        firewall.reset();
    }
    watch();
    if (others_out || local_changed) come_again(local_changed);
    return {};
}

void Access::Impl::watch() {
    const bool open = now()->rules.network != Network::Local;
    if (open && !wall_watch) wall_watch = std::make_unique<FirewallWatch>([this] { ask(false, true); });
    if (!open) wall_watch.reset();
}

void Access::Impl::come_again(bool everybody) {
    board.let_go([everybody](const Board::Reading& r) { return everybody || !r.local; }, {"key", doors ? doors->port() : 0}, 0.0);
}

// ---------------------------------------------------------------------------------------------------------------------
// The topic
// ---------------------------------------------------------------------------------------------------------------------

void Access::Impl::tell() {
    const std::lock_guard<std::mutex> in_turn(tell_m);
    const std::shared_ptr<const State> s = now();
    const AccessRules& r = s->rules;
    const bool open = r.network != Network::Local;
    const int port = doors ? doors->port() : 0;
    JsonObject addresses, devices, outside;
    JsonObject given;
    std::optional<Firewall> wall;
    {
        const std::lock_guard<std::mutex> lock(mu);
        int order = 0;
        const auto add = [&](const std::string& key, const std::string& host, const std::string& name, bool likely) {
            addresses(key, JsonObject()("url", "http://" + host + ":" + std::to_string(port))("name", name)("order", order++)("likely", likely));
        };
        if (port && host(*s) != "127.0.0.1") {
            const bool four = std::any_of(s->nets.begin(), s->nets.end(), [](const NetAddress& a) { return !a.ip.six; });
            bool named = reachable.empty();
            for (const NetAddress& a : s->nets) {
                if (!r.listen.empty() && to_text(a.ip) != r.listen) continue;
                if (is_link_local(a.ip) || (a.ip.six && four)) continue;                                      // nobody types those while there are others
                if (!a.likely && !named) add(reachable, reachable, "Name of this computer", true), named = true;
                add(to_text(a.ip), a.ip.six ? "[" + to_text(a.ip) + "]" : to_text(a.ip), a.name, a.likely);
            }
            if (!named) add(reachable, reachable, "Name of this computer", true);
        }
        std::vector<const Device*> list;
        for (const auto& [value, d] : s->devices)
            if (d.by_token && d.of == secrets::to_hex(s->token)) list.push_back(&d);
        std::sort(list.begin(), list.end(), [](const Device* a, const Device* b) { return a->since < b->since; });
        for (size_t i = 0; i < list.size(); ++i) {
            const Device& d = *list[i];
            const auto seen = last.find(d.id);
            devices(d.id, JsonObject()("name", d.name)("address", d.address)("since", d.since)("last", seen == last.end() ? d.last : seen->second)("order", static_cast<int>(i)));
        }
        if (outside_at > 0.0) outside("name", outside_name)("at", outside_at);
        wall = firewall;
        // Somebody has come in since it was looked at: whatever the rules seem to say, they let others in.
        if (wall && came_in_at > firewall_at && (wall->can_fix || wall->line.compare(0, 5, "sudo ") == 0)) wall = Firewall{Firewall::Lets::In, wall->is_public, false, "Other devices get in.", "", ""};
    }
    if (!opt.host.empty()) given("network", "--host " + opt.host);
    if (!opt.key.empty()) given("key", "--api-key");
    if (!opt.token.empty()) given("token", "--admin-token");
    if (opt.ask_local) given("ask_local", "--api-key-local");
    if (opt.manage) given("manage_others", "--manage");
    if (!opt.websites.empty()) given("websites", "--cors-origins");
    if (opt.behind_proxy) given("behind_proxy", "--image-remote-only");

    const JsonObject both = JsonObject()("network", word(r.network))("manage_others", others_come(*s) ? word(r.manage) : "off");
    JsonObject all = both, others = both;
    all("addresses", addresses)("firewall", wall && host(*s) != "127.0.0.1" ? Raw{firewall_json(*wall).str()} : Raw{"null"})(
        "access", JsonObject()("ask_local", r.ask_local)("key", !r.key.empty())("token", !r.token.empty())("websites", websites_json(r))("devices", devices)("outside", outside.empty() ? Raw{"null"} : Raw{outside.str()})(
                      "listen", r.listen.empty() ? std::string("auto") : r.listen)("behind_proxy", r.behind_proxy)("given", given));
    others("addresses", JsonObject())("firewall", nullptr)("access", nullptr);
    facts.set("access", all, others);

    if (open && r.manage == ManageOthers::Open)
        notes.put("manage_open", {Note::Rank::Harm, "open", "Everybody in your network can manage this server.", {{Note::Key::Go, "Network access", "#api/network", ""}}, false, false});
    else notes.take("manage_open");
    if (open && !r.listen.empty() && host(*s) != r.listen && r.listen != "127.0.0.1")
        notes.put("listen_gone", {Note::Rank::Broken, "listen_gone", "Other devices cannot reach the server: this computer does not have the address " + r.listen + " any more.", {{Note::Key::Go, "Network access", "#api/network", ""}}, false, false});
    else notes.take("listen_gone");
}

// ---------------------------------------------------------------------------------------------------------------------
// What takes its time
// ---------------------------------------------------------------------------------------------------------------------

void Access::Impl::ask(bool nets, bool walls) {
    const std::lock_guard<std::mutex> lock(mu);
    want_nets |= nets, want_walls |= walls;
    wake.notify_all();
}

// Asks the network something that may take it many seconds, on a thread that nobody has to wait for: false when the server ends meanwhile. `lock` holds mu, before and after.
bool Access::Impl::aside(std::unique_lock<std::mutex>& lock, std::string& answer, std::function<std::string()> question) {
    struct Box { std::mutex m; std::condition_variable there; bool done = false; std::string text; };
    const auto box = std::make_shared<Box>();
    std::thread([box, question = std::move(question)] {
        std::string text = question();
        const std::lock_guard<std::mutex> l(box->m);
        box->text = std::move(text), box->done = true;
        box->there.notify_all();
    }).detach();
    while (!stopping) {
        lock.unlock();
        bool done = false;
        {
            std::unique_lock<std::mutex> l(box->m);
            done = box->there.wait_for(l, std::chrono::milliseconds(100), [&] { return box->done; });
            if (done) answer = box->text;
        }
        lock.lock();
        if (done) return !stopping;
    }
    return false;
}

void Access::Impl::work() {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
        wake.wait(lock, [&] { return stopping || want_nets || want_walls || want_look || !want_names.empty(); });
        if (stopping) return;
        if (want_look) {
            const HttpRequest whose = *want_look;
            lock.unlock();
            const std::string through = forwarder(at_the_other_end(whose));
            lock.lock();
            want_look.reset();
            if (!through.empty()) has_forwarded(through);
            continue;
        }
        if (want_nets || want_walls) {                        // several things change at once when a cable is pulled or a rule is written
            wake.wait_for(lock, std::chrono::milliseconds(150), [&] { return stopping; });
            if (stopping) return;
            const bool nets = want_nets;
            want_nets = want_walls = false;
            lock.unlock();
            const bool open = host(*now()) != "127.0.0.1";
            if (nets) {
                {
                    const std::lock_guard<std::mutex> one(change_m);
                    State fresh = *now();
                    look_around(fresh);
                    const std::string to = door(fresh);       // another one when the address that was chosen has come or gone
                    put(std::move(fresh));
                    PortLook why;
                    if (doors && doors->port() && doors->host() != to && !doors->move(doors->port(), to, why)) console::problem("cannot listen on the new address (%s): %s\n", word(why.state), why.text.c_str());
                }
                tell();
                lock.lock();
                std::string name;
                if (open && !aside(lock, name, [nets = state->nets] { return reachable_name(nets); })) return;
                reachable = name;
                lock.unlock();
            }
            if (open) {
                std::optional<Firewall> f = look_at_firewall(doors ? doors->port() : kDefaultPort);
                lock.lock();
                if (f && (!firewall || firewall->text != f->text)) say_firewall(*f);
                firewall = std::move(f), firewall_at = wall_now();
                lock.unlock();
            }
            tell();
            lock.lock();
            continue;
        }
        const Ip ip = want_names.back();
        want_names.pop_back();
        std::string name;
        if (!aside(lock, name, [ip] { return device_name(ip); })) return;
        if (name.empty()) continue;
        names[to_text(ip)] = name;
        if (outside_address != to_text(ip) || outside_name == name) continue;
        outside_name = name;
        lock.unlock();
        tell();
        lock.lock();
    }
}

// ---------------------------------------------------------------------------------------------------------------------

Access::Access(AccessOptions opt, Board& board, Facts& facts, Notes& notes) : p_(std::make_unique<Impl>(std::move(opt), board, facts, notes)) {
    p_->load();
    p_->rules_part = make_rules_part(*p_);
    p_->secrets_part = make_secrets_part(*p_);
}

Access::~Access() { stop(); }

std::string Access::host() const { return p_->door(*p_->now()); }

std::vector<std::string> Access::said_at_the_start() const {
    const std::shared_ptr<const Impl::State> s = p_->now();
    const AccessRules& r = s->rules;
    std::vector<std::string> lines;
    // Where they can be read, for somebody who has only a terminal; those of the command line he has himself.
    const bool key = p_->opt.key.empty() && !r.key.empty() && (r.network == Network::Key || r.behind_proxy), token = p_->opt.token.empty() && !r.token.empty() && Impl::others_manage(*s) && r.manage == ManageOthers::Token;
    const std::string where_they_are = (key && token ? "API key and admin token are in " : key ? "the API key is in " : "the admin token is in ") + p_->opt.file;
    if (r.behind_proxy) lines.push_back("behind a proxy: every client counts as another device, the interface asks for the admin token");
    if (r.network == Network::Local) {
        if (key || token) lines.push_back(where_they_are);
        return lines;
    }
    const std::string host = p_->host(*s), port = ":" + std::to_string(p_->doors ? p_->doors->port() : kDefaultPort);
    std::string where;
    for (const NetAddress& a : s->nets)
        if (where.empty() && a.likely && (host == "0.0.0.0" || to_text(a.ip) == host)) where = "http://" + to_text(a.ip) + port;
    if (where.empty()) where = "port " + port.substr(1);
    const char* const manage = r.manage == ManageOthers::Open ? "; anyone can manage it" : r.manage == ManageOthers::Token && !r.behind_proxy ? "; admin token to manage" : "";
    lines.push_back("network: " + where + (r.network == Network::Key ? " (API key needed" : " (no API key: open to everyone") + manage + ")");
    if (key || token) lines.push_back(where_they_are);
    return lines;
}
void Access::use(Doors& doors) { p_->doors = &doors; }
void Access::moved() {
    p_->tell();
    if (p_->now()->rules.network != Network::Local) p_->ask(false, true);
}
std::vector<Route> Access::routes() { return p_->routes(*this); }
BackupPart& Access::backup_rules() { return *p_->rules_part; }
BackupPart& Access::backup_secrets() { return *p_->secrets_part; }

void Access::start() {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p_->working = true;
    }
    p_->worker = std::thread([this] { p_->work(); });
    p_->net_watch = std::make_unique<NetworkWatch>([this] { p_->ask(true, false); });
    {
        const std::lock_guard<std::mutex> one(p_->change_m);
        p_->watch();
    }
    p_->tell();
    if (p_->now()->rules.network != Network::Local) p_->ask(true, true);
}

void Access::stop() {
    p_->net_watch.reset();
    {
        const std::lock_guard<std::mutex> one(p_->change_m);
        p_->wall_watch.reset();
    }
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        p_->stopping = true, p_->working = false;
        p_->wake.notify_all();
    }
    if (!p_->worker.joinable()) return;
    p_->worker.join();
    const std::lock_guard<std::mutex> one(p_->change_m);      // when each device was here last
    std::string err;
    if (!p_->now()->devices.empty()) p_->save(err);
}

}  // namespace bfuzed
