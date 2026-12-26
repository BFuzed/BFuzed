// What of server/access.hpp goes into a backup: the rules, and, when the user asks for them, the key and the token.
#include "server/access_parts.hpp"

namespace bfuzed {
namespace {
constexpr int kVersion = 1;

const char* said(Network n) { return n == Network::Local ? "this computer only" : n == Network::Key ? "local network, with an API key" : "local network, without a key"; }
const char* said(ManageOthers m) { return m == ManageOthers::Off ? "off" : m == ManageOthers::Token ? "with the admin token" : "without a token"; }
const char* said(bool b) { return b ? "on" : "off"; }
std::string said_websites(const AccessRules& r) {
    if (r.any_website) return "any website";
    std::string s;
    for (const std::string& w : r.websites) s += (s.empty() ? "" : ", ") + w;
    return s.empty() ? "only pages of this computer" : s;
}

class RulesPart : public BackupPart {
public:
    explicit RulesPart(Access::Impl& p) : p_(p) {}
    std::string key() const override { return "network"; }
    std::string title() const override { return "Network access"; }
    int version() const override { return kVersion; }

    Json give() const override {
        const std::lock_guard<std::mutex> one(p_.change_m);
        return rules_json(p_.saved);
    }

    Fit fit(const Json& data, int) const override {
        Fit f;
        if (data.type != Json::Obj && data.type != Json::Null) return f.err = "The part \"Network access\" cannot be read.", f;
        AccessRules now;
        {
            const std::lock_guard<std::mutex> one(p_.change_m);
            now = p_.saved;
        }
        const AccessRules then = read_rules(data);
        const auto change = [&](const char* what, const std::string& a, const std::string& b) { if (a != b) f.changes.push_back({what, a, b}); };
        change("Network access", said(now.network), said(then.network));
        change("Listen on", now.listen.empty() ? "all addresses" : now.listen, then.listen.empty() ? "all addresses" : then.listen);
        change("Programs on this computer need the key", said(now.ask_local), said(then.ask_local));
        change("Manage from other devices", said(now.manage), said(then.manage));
        change("Other websites", said_websites(now), said_websites(then));
        change("Behind a proxy", said(now.behind_proxy), said(then.behind_proxy));
        if (!usable_here(then.listen)) f.notes.push_back("This computer does not have the address " + then.listen + ": it listens on all of its own.");
        if (then.network == Network::Key && now.key.empty()) f.notes.push_back("A new API key is made, unless the one of the backup is restored as well.");
        return f;
    }

    bool take(const Json& data, int, std::string& err) override {
        const AccessRules r = read_rules(data);
        AccessWish w;
        w.network = r.network, w.ask_local = r.ask_local, w.behind_proxy = r.behind_proxy, w.any_website = r.any_website, w.websites = r.websites;
        w.listen = usable_here(r.listen) ? r.listen : "";
        if (r.network != Network::Local || r.behind_proxy) w.manage = r.manage;
        return done(p_, w, err);
    }

    static bool done(Access::Impl& p, const AccessWish& w, std::string& err) {
        std::string not_saved;
        if (const Access::Impl::Refused no = p.change(w, "", not_saved)) return err = no.message, false;
        p.tell();
        p.ask(true, true);
        err = not_saved;
        return not_saved.empty();
    }

private:
    static bool usable_here(const std::string& listen) {
        const std::optional<Ip> ip = read_ip(listen);
        if (!ip || is_loopback(*ip)) return true;             // none was chosen, or the computer itself
        for (const NetAddress& a : net_addresses())
            if (a.ip == *ip) return true;
        return false;
    }
    Access::Impl& p_;
};

class SecretsPart : public BackupPart {
public:
    explicit SecretsPart(Access::Impl& p) : p_(p) {}
    std::string key() const override { return "access"; }
    std::string title() const override { return "API key and admin token"; }
    int version() const override { return kVersion; }
    bool secret() const override { return true; }

    Json give() const override {
        const std::lock_guard<std::mutex> one(p_.change_m);
        Json j;
        if (p_.saved.key.empty() && p_.saved.token.empty()) return j;
        j.type = Json::Obj;
        if (!p_.saved.key.empty()) j.o.emplace_back("key", json_of(p_.saved.key));
        if (!p_.saved.token.empty()) j.o.emplace_back("token", json_of(p_.saved.token));
        return j;
    }

    Fit fit(const Json& data, int) const override {
        Fit f;
        if (data.type != Json::Obj && data.type != Json::Null) return f.err = "The part \"API key and admin token\" cannot be read.", f;
        AccessRules now;
        {
            const std::lock_guard<std::mutex> one(p_.change_m);
            now = p_.saved;
        }
        const AccessRules then = read_rules(data);
        const auto change = [&](const char* what, const std::string& a, const std::string& b) {
            if (!b.empty() && a != b) f.changes.push_back({what, a.empty() ? "" : "the present one", "the one of the backup"});                             // (never the secret itself)
        };
        change("API key", now.key, then.key);
        change("Admin token", now.token, then.token);
        if (!f.changes.empty()) f.notes.push_back("Clients and devices with the present ones have to be given the restored ones.");
        return f;
    }

    bool take(const Json& data, int, std::string& err) override {
        const AccessRules r = read_rules(data);
        AccessWish w;
        if (!r.key.empty()) w.key = r.key;
        if (!r.token.empty()) w.token = r.token;
        if (data.type == Json::Null) w.key = secrets::new_key(), w.token = secrets::new_token();                               // as on the first day: nobody has the old ones any more
        return (!w.key && !w.token) || RulesPart::done(p_, w, err);
    }

private:
    Access::Impl& p_;
};

}  // namespace

std::unique_ptr<BackupPart> make_rules_part(Access::Impl& p) { return std::make_unique<RulesPart>(p); }
std::unique_ptr<BackupPart> make_secrets_part(Access::Impl& p) { return std::make_unique<SecretsPart>(p); }

}  // namespace bfuzed
