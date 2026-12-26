#include "server/who.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <unordered_map>

#include "platform/ip.hpp"

namespace bfuzed {
namespace {
std::string lower(std::string_view v) {
    std::string s(v);
    for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return s;
}

std::string_view trim(std::string_view s) {
    const size_t from = s.find_first_not_of(" \t"), to = s.find_last_not_of(" \t");
    return from == std::string_view::npos ? std::string_view() : s.substr(from, to - from + 1);
}

bool begins(std::string_view s, std::string_view with) { return s.substr(0, with.size()) == with; }
bool ends(std::string_view s, std::string_view with) { return s.size() >= with.size() && s.substr(s.size() - with.size()) == with; }
bool digits(std::string_view s) { return !s.empty() && s.find_first_not_of("0123456789") == std::string_view::npos; }
bool among(const std::vector<std::string>& list, const std::string& s) { return std::find(list.begin(), list.end(), s) != list.end(); }

// ---------------------------------------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------------------------------------

bool is_localhost(const std::string& host) {                  // whatever.localhost is this computer in every browser
    if (host == "localhost" || ends(host, ".localhost") || host == "0.0.0.0" || host == "::") return true;
    const std::optional<Ip> ip = read_ip(host);
    return ip && is_loopback(*ip);
}

// 127.1, 0x7f000001, 2130706433: no name can end with a number, so no name server can make such a thing lead anywhere.
bool is_number(const std::string& host) {
    const std::string last = host.substr(host.rfind('.') + 1);
    return digits(last) || (begins(last, "0x") && last.find_first_not_of("0123456789abcdef", 2) == std::string::npos);
}

// By these a container calls the computer it runs on (Docker, Podman, Lima, OrbStack).
bool is_from_inside(const std::string& host) {
    static constexpr std::string_view kNames[] = {"host.docker.internal", "gateway.docker.internal", "kubernetes.docker.internal", "docker.for.win.localhost", "docker.for.mac.localhost", "docker.for.win.host.internal",
                                                  "docker.for.mac.host.internal", "host.containers.internal", "host.lima.internal", "host.orb.internal", "host.rancher-desktop.internal", "host.minikube.internal"};
    return std::find(std::begin(kNames), std::end(kNames), host) != std::end(kNames);
}

struct Origin { std::string scheme, host, place; };           // place: "localhost:3000", as a Host header has it

std::optional<Origin> read_origin(const std::string& s) {
    const size_t colon = s.find("://");
    if (colon == std::string::npos || colon == 0) return std::nullopt;
    Origin o{s.substr(0, colon), "", s.substr(colon + 3)};
    o.host = host_of(o.place);
    return o;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tunnels and proxies
// ---------------------------------------------------------------------------------------------------------------------

// The headers by which they say whom they speak for. No program that asks for itself sends them.
bool says_for_another(const std::string& header) {
    static constexpr std::string_view kNames[] = {
        "forwarded", "via", "x-real-ip", "x-client-ip", "client-ip", "true-client-ip", "x-cluster-client-ip", "proxy-client-ip", "wl-proxy-client-ip", "x-proxyuser-ip", "x-remote-ip", "x-remote-addr",
        "x-originating-ip", "x-host", "x-scheme", "x-real-port", "x-forwarded", "cdn-loop", "fastly-client-ip", "fly-client-ip", "x-sucuri-clientip", "akamai-origin-hop", "x-from-where", "x-cloud-trace-context",
        "x-bluecoat-via", "proxy-connection", "remote-user", "remote-groups", "remote-email", "x-ssl-client-verify", "ssl-client-verify"};
    static constexpr std::string_view kBegin[] = {"x-forwarded-", "x-original-", "x-envoy-", "x-amzn-", "x-amz-cf-", "x-azure-", "x-arr-", "x-appengine-", "x-vercel-", "cf-", "fly-", "tailscale-", "x-auth-request-",
                                                  "x-authentik-", "x-pomerium-", "x-zrok-", "x-pagekite-", "x-tunnel-"};
    std::string name = header;
    std::replace(name.begin(), name.end(), '_', '-');
    return std::find(std::begin(kNames), std::end(kNames), name) != std::end(kNames) || std::any_of(std::begin(kBegin), std::end(kBegin), [&](std::string_view b) { return begins(name, b); });
}

// For whom the nearest one speaks: what it has seen itself stands last in the list; everything in front of it may be made up.
std::string spoken_for(const HttpRequest& req) {
    const auto ip = [](std::string_view s) {
        s = trim(s);
        if (s.size() > 1 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
        if (const size_t colon = s.rfind(':'); colon != std::string_view::npos && (s.front() == '[' ? s[colon - 1] == ']' : s.find(':') == colon)) s = s.substr(0, colon);      // with a port
        const std::optional<Ip> a = read_ip(s);
        return a ? to_text(*a) : std::string();
    };
    for (const char* name : {"x-forwarded-for", "cf-connecting-ip", "true-client-ip", "x-real-ip", "x-client-ip"}) {
        const std::string all = req.header(name);
        if (const std::string a = ip(std::string_view(all).substr(all.rfind(',') + 1)); !a.empty()) return a;
    }
    const std::string f = lower(req.header("forwarded"));     // for=192.0.2.60;proto=http, for="[2001:db8::1]:4711"
    if (const size_t at = f.rfind("for="); at != std::string::npos) return ip(std::string_view(f).substr(at + 4, f.find_first_of(";,", at) - at - 4));
    return {};
}

// ---------------------------------------------------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------------------------------------------------

void look_at_page(const HttpRequest& req, const Known& us, Sight& s) {
    // What a browser says in the headers that begin with sec- no page can change.
    const std::string site = lower(trim(req.header("sec-fetch-site"))), written = lower(trim(req.header("origin")));
    if (written.empty()) {
        const std::string mode = lower(req.header("sec-fetch-mode")), to = lower(req.header("sec-fetch-dest"));
        if (site.empty() || site == "none") return;           // no browser, an old one, or an address that somebody has typed
        if (site == "same-origin") s.page = Page::Own;
        else if (mode != "navigate" || to == "iframe" || to == "frame" || to == "embed" || to == "object") s.page = Page::Site;                    // a link that somebody has followed is no page that asks
        return;
    }
    s.origin = written;
    while (s.origin.size() > 1 && s.origin.back() == '/') s.origin.pop_back();
    const std::optional<Origin> o = read_origin(s.origin);
    if (o && (site == "same-origin" || o->place == lower(trim(req.header("host"))) || (s.place == Place::Through && o->place == lower(trim(req.header("x-forwarded-host")))))) {
        s.page = Page::Own;                                   // (whether the name it was loaded by is ours is another question: by_our_name)
        s.origin.clear();
    } else if (!o || o->scheme == "file") {                   // "null": a file, or a frame that any website can make
        s.page = Page::Site;
    } else if (o->scheme != "http" && o->scheme != "https") {
        s.page = Page::App;
    } else {
        s.page = !o->host.empty() && (is_localhost(o->host) || among(us.names, o->host) || among(us.addresses, o->host)) ? Page::Local : Page::Site;
    }
}

}  // namespace

std::string host_of(std::string_view header) {
    std::string h = lower(trim(header));
    if (h.empty()) return h;
    if (h.front() == '[') {
        const size_t end = h.find(']');
        if (end == std::string::npos || (end + 1 < h.size() && (h[end + 1] != ':' || h.find_first_not_of("0123456789", end + 2) != std::string::npos))) return {};
        const std::optional<Ip> ip = read_ip(std::string_view(h).substr(1, end - 1));
        return ip ? to_text(*ip) : std::string();
    }
    if (const size_t colon = h.find(':'); colon != std::string::npos) {
        if (h.find(':', colon + 1) != std::string::npos) {    // an IPv6 address without its brackets
            const std::optional<Ip> ip = read_ip(h);
            return ip ? to_text(*ip) : std::string();
        }
        if (h.find_first_not_of("0123456789", colon + 1) != std::string::npos) return {};
        h.resize(colon);
    }
    while (!h.empty() && h.back() == '.') h.pop_back();
    if (h.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-._") != std::string::npos) return {};
    return h;
}

Sight look_at(const HttpRequest& req, const Known& us, bool all_through) {
    Sight s;
    const std::string asked = req.header("host");
    s.host = host_of(asked);
    const bool unsaid = trim(asked).empty(), number = !s.host.empty() && (read_ip(s.host) || is_number(s.host)), inside = is_from_inside(s.host);
    const bool ours = !s.host.empty() && (is_localhost(s.host) || among(us.names, s.host) || among(us.addresses, s.host) || (number && begins(s.host, "127.")));
    s.by_our_name = unsaid || ours || number || inside || among(us.outside, s.host);                         // (every browser says it, so what does not say it is no page)

    const std::optional<Ip> peer = read_ip(req.peer);
    if (!peer || (!is_loopback(*peer) && !among(us.addresses, to_text(*peer)))) {
        s.place = Place::Device;
        if (peer) s.address = to_text(*peer);
    } else {
        for (const auto& [name, value] : req.headers)
            if (says_for_another(name)) { s.sign = name; break; }
        if (s.sign.empty() && all_through) s.sign = kBehindProxy;
        if (s.sign.empty() && !unsaid && !ours && !inside) s.sign = "host";                                  // somebody has asked for another computer and has ended up here
        s.place = !s.sign.empty() ? Place::Through : inside ? Place::Inside : Place::Here;
        if (s.place == Place::Through) s.address = spoken_for(req);
    }
    look_at_page(req, us, s);
    return s;
}

std::string clean_origin(std::string_view written) {
    std::string s = lower(trim(written));
    if (s == "null") return s;
    size_t at = s.find("://");
    const bool bare = at == std::string::npos;
    if (bare) s = "https://" + s, at = 5;
    const size_t from = at + 3;
    s = s.substr(0, s.find_first_of("/?#", from));
    std::string scheme = s.substr(0, at), place = s.substr(from);
    if (place.empty() || scheme.empty() || scheme.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789+-.") != std::string::npos) return {};
    const bool web = scheme == "http" || scheme == "https";
    const bool below = begins(place, "*.");
    const std::string host = web ? host_of(below ? place.substr(2) : place) : place;
    if (host.empty() || (web && place.find('*', below ? 1 : 0) != std::string::npos)) return {};
    if (!web) return place.find_first_of(" \t,;\"'<>\\") == std::string::npos ? s : std::string();
    const std::string port = place.back() == ']' ? "" : place.substr(std::min(place.rfind(':'), place.size()));
    if (bare && (host.find('.') == std::string::npos || read_ip(host))) scheme = "http";                    // a computer at home
    const std::string name = host.find(':') == std::string::npos ? host : "[" + host + "]";
    return scheme + "://" + (below ? "*." : "") + name + (port == (scheme == "http" ? ":80" : ":443") ? "" : port);
}

bool is_listed(const std::vector<std::string>& websites, const std::string& origin) {
    return !origin.empty() && std::any_of(websites.begin(), websites.end(), [&](const std::string& w) {
        if (w == origin) return true;
        const size_t star = w.find("://*.");
        return star != std::string::npos && begins(origin, w.substr(0, star + 3)) && ends(origin, w.substr(star + 4)) && origin.size() > w.size() - 1;
    });
}

Passes passes_on(std::string_view program) {
    static const std::unordered_map<std::string_view, Passes> kKnown = [] {
        std::unordered_map<std::string_view, Passes> m;
        for (const std::string_view p : {"ngrok", "cloudflared", "frpc", "frps", "ssh", "autossh", "plink", "putty", "kitty", "bvssh", "mobaxterm", "securecrt", "dbclient", "tailscaled", "caddy", "nginx", "openresty", "traefik",
                                         "haproxy", "httpd", "apache2", "envoy", "lighttpd", "h2o", "varnishd", "stunnel", "stunnel4", "tstunnel", "socat", "rinetd", "redir", "gost", "chisel", "rathole", "bore", "zrok",
                                         "ziti-edge-tunnel", "ziti-tunnel", "ziti", "loclx", "localtonet", "playit", "playit-cli", "playitd", "pktriot", "inlets", "inlets-pro", "tunnelto", "telebit", "tsh", "teleport", "devtunnel",
                                         "code-tunnel", "wstunnel", "natapp", "npc", "nps", "newt", "pomerium", "oauth2-proxy", "authelia", "tunwg", "holesail", "svchost" /* Windows' own port forwarding */})
            m[p] = Passes::Forwards;
        for (const std::string_view p : {"clash", "clash-verge", "clash-meta", "clash-win64", "mihomo", "verge-mihomo", "v2ray", "v2rayn", "xray", "sing-box", "nekobox", "nekoray", "sslocal", "ss-local", "shadowsocks", "trojan",
                                         "trojan-go", "hysteria", "naive", "privoxy", "squid", "fiddler", "charles", "mitmproxy", "mitmdump", "mitmweb", "proxyman", "3proxy", "ccproxy", "tinyproxy", "polipo", "sockd", "danted",
                                         "microsocks", "glider", "cntlm", "px", "burpsuite"})
            m[p] = Passes::Mixes;
        for (const std::string_view p : {"com.docker.backend", "com.docker.vpnkit", "vpnkit", "docker-proxy", "slirp4netns", "pasta", "passt", "gvproxy", "rootlesskit", "rootlessport", "rancher-desktop", "host-switch"})
            m[p] = Passes::Containers;
        return m;
    }();
    std::string name = lower(program.substr(program.find_last_of("/\\") + 1));
    if (ends(name, ".exe")) name.resize(name.size() - 4);
    const auto at = kKnown.find(name);
    return at == kKnown.end() ? Passes::Nothing : at->second;
}

}  // namespace bfuzed
