// The calls of server/access.hpp: signing in from another device, and everything the user can change about who reaches the server.
#include "server/access_parts.hpp"

#include <algorithm>

#include "server/doors.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMostDevices = 100;                          // that have shown the token, and as many that have shown the key
constexpr const char* kAYear = "; Max-Age=31536000";

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

std::string reply_of(bool saved, const std::string& why) {
    JsonObject o;
    o("status", "ok")("saved", saved);
    if (!saved) o("text", why + " It holds until the server is started again.");
    return o.str();
}

}  // namespace

std::string named_by_browser(const std::string& agent) {
    if (has(agent, "iPhone")) return "iPhone";
    if (has(agent, "iPad")) return "iPad";
    if (const size_t at = agent.find("Android"); at != std::string::npos) {
        const size_t end = agent.find(')', at), from = agent.rfind("; ", end);                               // "(Linux; Android 15; Pixel 9)"; most browsers say K instead of a name
        if (end != std::string::npos && from != std::string::npos && from > at) {
            std::string model = agent.substr(from + 2, end - from - 2);
            model = model.substr(0, model.find(" Build/"));
            if (model.size() > 2 && model.size() < 40) return model;
        }
        return has(agent, "Mobile") ? "Android phone" : "Android tablet";
    }
    if (agent.compare(0, 8, "Mozilla/") != 0) {
        const std::string name = agent.substr(0, agent.find_first_of("/ "));
        return name.empty() || name.size() > 40 ? "Unnamed" : name;
    }
    const char* system = has(agent, "Windows") ? "Windows" : has(agent, "Macintosh") ? "Mac" : has(agent, "CrOS") ? "Chromebook" : has(agent, "Linux") ? "Linux" : "Browser";
    const char* browser = has(agent, "Edg/") ? "Edge" : has(agent, "OPR/") ? "Opera" : has(agent, "Firefox/") ? "Firefox" : has(agent, "Chrome/") ? "Chrome" : has(agent, "Safari/") ? "Safari" : "";
    return *browser ? std::string(system) + ", " + browser : system;
}

std::vector<Route> Access::Impl::routes(Access& self) {
    return {
        {"GET", "/v1/session", Right::Open, [this, &self](Asked& a) {
            const std::shared_ptr<const State> s = now();
            const Caller who = self.who(a.req, Right::See);   // (what a page of the interface may; for the files of the page nobody has asked that)
            const bool token = !who.manages && (s->rules.network != Network::Local || s->rules.behind_proxy) && s->rules.manage == ManageOthers::Token;
            const bool neighbour = who.uses || who.local || in_own_network(*s, look_at(a.req, s->us, s->rules.behind_proxy).address);
            a.reply(JsonObject()("may", who.manages ? "manage" : who.uses ? "use" : "nothing")("local", who.local)("asks_for", !who.uses ? "key" : token ? "token" : nullptr)("computer", neighbour ? text_or_null(computer) : Raw{"null"}));
        }},
        {"POST", "/v1/session", Right::Open, [this](Asked& a) { open_session(a); }},
        {"POST", "/v1/session/end", Right::Open, [this](Asked& a) { end_session(a); }},
        {"POST", "/v1/server/access", Right::Manage, [this](Asked& a) { change_access(a); }},
        {"POST", "/v1/server/secret", Right::Manage, [this](Asked& a) { change_secret(a); }},
        {"POST", "/v1/server/devices/remove", Right::Manage, [this](Asked& a) { remove_device(a); }},
        {"POST", "/v1/server/firewall/allow", Right::Manage, [this](Asked& a) { firewall_call(a, "allow"); }},
        {"POST", "/v1/server/firewall/remove", Right::Manage, [this](Asked& a) { firewall_call(a, "remove"); }},
        {"POST", "/v1/server/firewall/look", Right::Manage, [this](Asked& a) { firewall_call(a, "look"); }},
    };
}

// ---------------------------------------------------------------------------------------------------------------------
// Signing in
// ---------------------------------------------------------------------------------------------------------------------

std::string Access::Impl::sign_in(const HttpRequest& req, const Sight& at, bool by_token, bool stays, const std::string& name) {
    const std::string value = secrets::random_hex(32);
    const std::lock_guard<std::mutex> one(change_m);
    State next = *now();
    Device d;
    d.id = "d" + std::to_string(++last_device);
    d.name = name.empty() ? named_by_browser(req.header("user-agent")) : name;
    d.address = at.address;
    d.by_token = by_token, d.stays = stays;
    d.of = secrets::to_hex(by_token ? next.token : next.key);
    d.since = d.last = wall_now();
    {
        const std::lock_guard<std::mutex> lock(mu);
        // A computer is known by its name in the network, a phone better by what it is.
        const std::string agent = req.header("user-agent");
        const bool in_the_hand = has(agent, "iPhone") || has(agent, "iPad") || has(agent, "Android");
        if (const auto known = names.find(at.address); name.empty() && !in_the_hand && known != names.end() && !known->second.empty()) d.name = known->second;
        // One that comes with the key takes the place of the one with the key that has been away longest, never of one that manages.
        const auto when = [&](const Device& x) { const auto l = last.find(x.id); return l == last.end() ? x.last : l->second; };
        auto oldest = next.devices.end();
        size_t same = 0;
        for (auto x = next.devices.begin(); x != next.devices.end(); ++x)
            if (x->second.by_token == by_token && (++same, oldest == next.devices.end() || when(x->second) < when(oldest->second))) oldest = x;
        if (same >= kMostDevices) next.devices.erase(oldest);
        std::erase_if(last, [&](const auto& l) { return std::none_of(next.devices.begin(), next.devices.end(), [&](const auto& x) { return x.second.id == l.first; }); });
        last[d.id] = d.last;
    }
    console::say("%s (%s) signed in with the %s\n", d.name.c_str(), d.address.empty() ? "through a proxy" : d.address.c_str(), by_token ? "admin token" : "API key");
    next.devices[secrets::digest(value)] = std::move(d);
    put(std::move(next));
    std::string err;
    save(err);
    return "Set-Cookie: " + cookie_name() + "=" + value + "; Path=/; HttpOnly; SameSite=Strict" + (stays ? kAYear : "") + (req.header("x-forwarded-proto") == "https" ? "; Secure" : "") + "\r\n";
}

void Access::Impl::open_session(Asked& a) {
    const std::shared_ptr<const State> s = now();
    const Sight at = look_at(a.req, s->us, s->rules.behind_proxy);
    const std::string given = a.text("secret");
    if (given.empty() || given.size() > 1000) return a.refuse(400, "invalid_value", "Send the API key or the admin token as \"secret\".", "secret");
    const bool other = at.place == Place::Device || at.place == Place::Through, counts = at.place != Place::Here;
    if (const double wait = counts ? tries.wait(counted_as(at), crowd_of(*s, at), rule_now()) : 0.0; wait > 0.0) {
        Seen x;
        x.at = at, x.wait = wait;
        const Denied no = explain(*s, x, Right::Use);
        return a.refuse(no.status, no.code, no.message, "", {}, no.retry_after);
    }
    const auto is = [&](const std::string& real, const secrets::Digest& digest) { return !real.empty() && secrets::same(secrets::digest(secrets::as_written(given, real)), digest); };
    const bool token = is(s->rules.token, s->token), key = !token && is(s->rules.key, s->key);
    if (!token && !key) {
        if (counts) was_wrong(*s, at, secrets::digest(given), !other ? "a container" : at.address.empty() ? "a client behind a proxy" : at.address);
        return a.refuse(401, "invalid_api_key", s->rules.manage == ManageOthers::Off ? "This is not the API key of this server." : "This is neither the API key nor the admin token of this server.", "secret");
    }
    if (counts) was_right(*s, at, token);
    if (token && other && !others_manage(*s)) return a.refuse(403, "forbidden", "This server is managed on " + (computer.empty() ? "its own computer" : computer) + ". Other devices may not do that now.", "secret");
    const std::string cookie = sign_in(a.req, at, token, a.flag("remember"), "");
    tell();
    a.reply(JsonObject()("may", token ? "manage" : "use")("was", token ? "token" : "key").str(), 200, cookie);
}

void Access::Impl::end_session(Asked& a) {
    const std::string value = cookie_of(a.req, cookie_name());
    if (!value.empty()) {
        const std::lock_guard<std::mutex> one(change_m);
        State next = *now();
        if (next.devices.erase(secrets::digest(value))) {
            put(std::move(next));
            std::string err;
            save(err);
        }
    }
    tell();
    a.reply("{\"status\":\"ok\"}", 200, "Set-Cookie: " + cookie_name() + "=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0\r\n");
}

void Access::Impl::remove_device(Asked& a) {
    const std::string which = a.text("id");
    size_t gone = 0;
    {
        const std::lock_guard<std::mutex> one(change_m);
        State next = *now();
        gone = std::erase_if(next.devices, [&](const auto& d) {
            const bool goes = which.empty() ? d.second.by_token : d.second.id == which;
            if (goes) console::say("%s (%s) can no longer manage the server\n", d.second.name.c_str(), d.second.address.c_str());
            return goes;
        });
        if (gone) {
            put(std::move(next));
            std::string err;
            save(err);
        }
    }
    if (!which.empty() && !gone) return a.refuse(404, "not_here", "This device is not signed in any more.", "id");
    come_again(false);                                        // those that still may do so by themselves
    tell();
    a.reply(JsonObject()("removed", gone));
}

// ---------------------------------------------------------------------------------------------------------------------
// Changes
// ---------------------------------------------------------------------------------------------------------------------

void Access::Impl::change_access(Asked& a) {
    AccessWish w;
    const auto wrong = [&](const char* name, const char* must) { a.refuse(400, "invalid_value", std::string("\"") + name + "\" must be " + must + ".", name); };
    const auto yes_no = [&](const char* name, std::optional<bool>& to) {
        const Json* j = a.body.get(name);
        if (!j) return true;
        if (j->type != Json::Bool) return wrong(name, "true or false"), false;
        to = j->b;
        return true;
    };
    if (a.body.get("network") && !(w.network = network_of(a.text("network")))) return wrong("network", "local, key or open");
    if (a.body.get("manage_others") && !(w.manage = manage_of(a.text("manage_others")))) return wrong("manage_others", "off, token or open");
    if (!yes_no("ask_local", w.ask_local) || !yes_no("behind_proxy", w.behind_proxy)) return;
    if (a.body.get("listen")) w.listen = a.text("listen") == "auto" ? "" : a.text("listen");
    if (const Json* j = a.body.get("websites")) {
        w.any_website = j->is_str() && j->s == "any";
        w.websites.emplace();
        if (j->is_str() && j->s != "any" && j->s != "own") return wrong("websites", "own, any, or a list of addresses");
        for (const std::string& one : j->is_str() ? std::vector<std::string>() : a.list("websites")) {
            const std::string clean = clean_origin(one);
            if (clean.empty()) return a.refuse(400, "invalid_value", "'" + one + "' is no address of a website. It looks like https://chat.example.org.", "websites");
            if (std::find(w.websites->begin(), w.websites->end(), clean) == w.websites->end()) w.websites->push_back(clean);
        }
    }
    const std::shared_ptr<const State> before = now();
    Caller who;
    const Seen asker = see(a.req, *before, who, false);
    std::string not_saved;
    if (const Refused no = change(w, asker.id, not_saved)) {
        JsonObject more;
        if (!no.port.empty()) more("port", Raw{no.port});
        return a.refuse(no.status, no.code, no.message, no.param, more);
    }
    tell();
    ask(true, true);
    // From now on this browser counts as another device as well: it gets what the others have to earn, or its user would have locked himself out.
    const bool proxy = now()->rules.behind_proxy && !before->rules.behind_proxy && asker.person && !asker.own_door && asker.at.page == Page::Own;
    a.reply(reply_of(not_saved.empty(), not_saved), 200, proxy ? sign_in(a.req, asker.at, true, true, "This computer") : "");
    if (proxy) tell();
}

void Access::Impl::change_secret(Asked& a) {
    const std::string which = a.text("which"), what = a.text("do");
    if (which != "key" && which != "token") return a.refuse(400, "invalid_value", "\"which\" must be key or token.", "which");
    const bool key = which == "key";
    AccessWish w;
    std::optional<std::string>& fresh = key ? w.key : w.token;
    if (what == "new") {
        fresh = key ? secrets::new_key() : secrets::new_token();
    } else if (what == "set") {
        fresh = a.text("value");
    } else if (what == "undo") {
        const std::lock_guard<std::mutex> one(change_m);
        fresh = key ? key_before : token_before;
        if (!fresh || fresh->empty()) return a.refuse(409, "invalid_value", key ? "There is no earlier API key." : "There is no earlier admin token.", "do");
    } else if (what != "show") {
        return a.refuse(400, "invalid_value", "\"do\" must be show, new, set or undo.", "do");
    }
    std::string not_saved;
    if (fresh) {
        const std::shared_ptr<const State> before = now();
        Caller who;
        if (const Refused no = change(w, see(a.req, *before, who, false).id, not_saved)) return a.refuse(no.status, no.code, no.message, no.param);
        tell();
    }
    const AccessRules r = now()->rules;
    const std::string& value = key ? r.key : r.token;
    JsonObject o;
    o("value", text_or_null(value));
    if (!not_saved.empty()) o("saved", false)("text", not_saved + " It holds until the server is started again.");
    a.reply(o);
}

// ---------------------------------------------------------------------------------------------------------------------
// The firewall
// ---------------------------------------------------------------------------------------------------------------------

JsonObject firewall_json(const Firewall& f) {
    JsonObject o;
    o("blocks", f.lets == Firewall::Lets::Unknown ? Raw{"null"} : Raw{f.lets == Firewall::Lets::Nobody ? "true" : "false"})("text", f.text)("public", f.is_public)("can_fix", f.can_fix)("line", text_or_null(f.line));
    return o;
}

void Access::Impl::firewall_call(Asked& a, const std::string& what) {
    if (what != "look") {
        if (!a.who.local) return a.refuse(409, "forbidden", "Windows asks on the screen of " + (computer.empty() ? "the other computer" : computer) + ". Press it there.");
        std::string err;
        const FirewallChange done = what == "allow" ? allow_in_firewall(err) : forget_in_firewall(err);
        if (done == FirewallChange::Failed) return a.refuse(409, "firewall_not_changed", err);
        if (done == FirewallChange::Cancelled) return a.reply(JsonObject()("state", "cancelled"));
    }
    std::optional<Firewall> f = look_at_firewall(doors ? doors->port() : kDefaultPort);
    JsonObject o;
    o("state", "done")("firewall", f ? Raw{firewall_json(*f).str()} : Raw{"null"});
    {
        const std::lock_guard<std::mutex> lock(mu);
        firewall = std::move(f), firewall_at = wall_now();
    }
    tell();
    a.reply(o);
}

}  // namespace bfuzed
