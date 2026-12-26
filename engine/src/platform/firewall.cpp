#include "platform/firewall.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "chat_format.hpp"
#include "product.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
std::string lower(std::string s) {
    for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return s;
}

bool any(const std::string& s) { return s.empty() || s == "*"; }

// "80,8000-9000,8816"; words such as "RPC" are ports that the system chooses for itself.
bool holds_port(const std::string& ports, int port) {
    if (any(ports)) return true;
    for (size_t at = 0; at < ports.size();) {
        const size_t end = std::min(ports.find(',', at), ports.size());
        const std::string one = ports.substr(at, end - at);
        char* rest = nullptr;
        const long from = std::strtol(one.c_str(), &rest, 10), to = *rest == '-' ? std::strtol(rest + 1, nullptr, 10) : from;
        if (rest != one.c_str() && from <= port && port <= to) return true;
        at = end + 1;
    }
    return false;
}

}  // namespace

Firewall verdict(const FirewallSetup& setup, const std::string& program, int port) {
    const int now = setup.profiles & kPrivateNet ? kPrivateNet : setup.profiles & kDomainNet ? kDomainNet : kPublicNet;                       // of several networks the one at home
    const FirewallSetup::Profile& profile = now == kDomainNet ? setup.domain : now == kPrivateNet ? setup.home : setup.open;
    const std::string mine = lower(program);
    Firewall f;
    f.is_public = now == kPublicNet;
    const auto nobody = [&](std::string text, std::string brief, bool can_fix) { return f.lets = Firewall::Lets::Nobody, f.text = std::move(text), f.brief = std::move(brief), f.can_fix = can_fix, f; };
    if (!setup.other_product.empty()) {
        f.lets = Firewall::Lets::Unknown;
        f.text = setup.other_product + " decides who gets in on this computer. If other devices cannot reach " + kProductName + ", allow it there.";
        f.brief = "\"" + setup.other_product + "\" decides who gets in; if other devices cannot, allow " + kProductName + " there";
        return f;
    }
    f.text = "Windows lets other devices in.";
    if (!profile.on) return f;
    if (profile.blocks_all) return nobody("Windows blocks all incoming connections. That is a switch of its own in Windows Security, Firewall.", "Windows blocks all incoming connections, a switch in Windows Security, Firewall", false);

    const auto applies = [&](const FirewallRule& r, int to) {
        return r.on && !r.special && (r.protocol == 6 || r.protocol == 256) && (r.profiles & to) && r.service.empty() && (r.program.empty() || lower(r.program) == mine) && holds_port(r.ports, port) &&
               (any(r.remotes) || lower(r.remotes).find("localsubnet") != std::string::npos);
    };
    const FirewallRule* by_all = nullptr;                     // a rule that blocks everybody's port
    bool blocked = false, allowed = profile.lets_in, elsewhere = false;
    for (const FirewallRule& r : setup.rules) {
        if (applies(r, now)) {
            if (!r.allows || !blocked) f.rule = r.name;
            if (r.allows) allowed = true;
            else blocked = true, by_all = r.program.empty() ? &r : by_all;
        } else if (r.allows && applies(r, kDomainNet | kPrivateNet)) {
            elsewhere = true;
        }
    }
    if (by_all) return nobody("A rule of the Windows firewall blocks this port for every program: \"" + by_all->name + "\".", "a firewall rule blocks this port for every program: \"" + by_all->name + "\"", false);
    if (!blocked && allowed) return f;
    if (!setup.rules_count) return nobody("The rules of your organisation block other devices on this computer.", "firewall rules of your organisation block other devices", false);
    const bool by_kind = f.is_public && !blocked && elsewhere;
    return nobody(by_kind ? "Windows blocks other devices, because this network is marked as public." : "Windows blocks other devices.",
                  std::string(by_kind ? "Windows blocks other devices, this network is marked as public" : "Windows blocks other devices") + "\ntry: bfuzed --firewall allow", true);
}

bool change_rules(FirewallRules& rules, const std::string& program, bool allow, int profiles, const std::function<bool(const std::string&)>& is_there) {
    const std::string mine = lower(program);
    std::vector<FirewallRule> all;
    if (!rules.list(all)) return false;
    for (size_t i = 0; i < all.size(); ++i) {
        const FirewallRule& r = all[i];
        const bool ours = r.group == kProductName, about_us = !r.program.empty() && lower(r.program) == mine;
        const bool goes = about_us ? !allow || ours || !r.allows : ours && !r.program.empty() && !is_there(r.program);
        if (goes && !rules.remove(i)) return false;
    }
    if (!allow) return true;
    FirewallRule r;
    r.name = r.group = kProductName;
    r.program = program;
    r.ports = r.remotes = "*";
    r.protocol = 6;
    // For networks at home and at work always; for public ones only when the user sits in such a one and asks for it. (Windows marks a new network as public unless somebody says otherwise.)
    r.profiles = kDomainNet | kPrivateNet | (profiles & kPublicNet);
    r.allows = r.on = true;
    return rules.add(r);
}

std::optional<Firewall> look_at_firewall(int port) {
    return firewall_of_the_system::look(port);
}

static FirewallChange change(bool allow, std::string& err) {
    return firewall_of_the_system::change(allow, err);
}

FirewallChange allow_in_firewall(std::string& err) { return change(true, err); }
FirewallChange forget_in_firewall(std::string& err) { return change(false, err); }

int firewall_command(const std::string& word) {
    if (word != "allow" && word != "remove") return console::problem("--firewall expects allow or remove, got '%s'\n", word.c_str()), 2;
#ifndef _WIN32
    if (word == "remove") return std::printf("nothing to remove: %s has changed nothing in this firewall\n", kProductName), 0;
    const std::optional<Firewall> f = look_at_firewall(8816);
    if (!f) return std::printf("no firewall found\n"), 0;
    std::printf("%s\n", f->brief.c_str());
    return 0;
#else
    std::string err;
    switch (change(word == "allow", err)) {
        case FirewallChange::Done:
            if (word == "allow") std::printf("other devices can reach %s now\n", kProductName);
            else std::printf("firewall rules for %s removed\n", kProductName);
            return 0;
        case FirewallChange::Cancelled: std::fprintf(stderr, "cancelled, nothing changed\n"); return 1;
        case FirewallChange::Failed: break;
    }
    console::problem("%s\n", console::reason(err));
    return 1;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Linux
// ---------------------------------------------------------------------------------------------------------------------

#ifndef _WIN32

namespace {
std::string text_of(const char* file) {
    std::ifstream f(file);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

bool runs(const std::string& name) {
    std::error_code ec;
    for (fs::directory_iterator p("/proc", ec), end; !ec && p != end; p.increment(ec)) {
        const std::string pid = p->path().filename().string();
        if (pid.empty() || pid[0] < '0' || pid[0] > '9') continue;
        std::ifstream f(p->path() / "comm");
        std::string s;
        std::getline(f, s);
        if (s == name) return true;
    }
    return false;
}

bool ufw_is_on() {
    const std::string conf = text_of("/etc/ufw/ufw.conf");
    for (size_t at = 0; at < conf.size();) {
        const size_t end = std::min(conf.find('\n', at), conf.size());
        if (lower(conf.substr(at, end - at)) == "enabled=yes") return true;
        at = end + 1;
    }
    return false;
}

}  // namespace

std::string firewall_of_the_system::program() { return "/proc/self/exe"; }

std::optional<Firewall> firewall_of_the_system::look(int port) {
    Firewall f;
    f.lets = Firewall::Lets::Unknown;
    std::error_code ec;
    if (fs::exists("/.dockerenv", ec) || fs::exists("/run/.containerenv", ec)) {
        f.text = std::string(kProductName) + " runs in a container. Other devices reach it when the container was started with this port open to the outside:";
        f.line = "docker run -p " + std::to_string(port) + ":" + std::to_string(port) + " ...";
        f.brief = "a container lets other devices in when it was started with " + f.line;
        return f;
    }
    if (lower(text_of("/proc/version")).find("microsoft") != std::string::npos && !fs::exists("/sys/class/net/loopback0", ec)) {                          // there in the mirrored mode only
        f.text = "This is WSL: other devices reach it only when its networking mode is \"mirrored\". These lines belong into the file .wslconfig in your Windows user folder:";
        f.line = "[wsl2]\nnetworkingMode=mirrored";
        f.brief = "WSL lets other devices in with networkingMode=mirrored under [wsl2] in .wslconfig";
        return f;
    }
    if (ufw_is_on()) {
        f.text = "A firewall runs on this computer (ufw). If other devices cannot get in, this line opens the port:";
        f.line = "sudo ufw allow " + std::to_string(port) + "/tcp";
        f.brief = "ufw is on; if other devices cannot get in: " + f.line;
        return f;
    }
    if (runs("firewalld")) {
        f.text = "A firewall runs on this computer (firewalld). If other devices cannot get in, this line opens the port:";
        f.line = "sudo firewall-cmd --permanent --add-port=" + std::to_string(port) + "/tcp && sudo firewall-cmd --reload";
        f.brief = "firewalld is on; if other devices cannot get in: " + f.line;
        return f;
    }
    return std::nullopt;
}

FirewallChange firewall_of_the_system::change(bool allow, std::string& err) {
    if (!allow) return FirewallChange::Done;                  // nothing was ever changed
    err = "Only an administrator can change the firewall of this computer.";
    return FirewallChange::Failed;
}

bool firewall_of_the_system::would_take(const FirewallRule&) { return true; }

struct FirewallWatch::Impl {};
FirewallWatch::FirewallWatch(std::function<void()>) {}
FirewallWatch::~FirewallWatch() = default;

#endif

}  // namespace bfuzed
