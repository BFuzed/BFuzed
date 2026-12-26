#pragma once
// Whether the firewall of this computer lets other devices reach this program, and the one change that is ever made to it: a rule for this program, when the user has asked for it.
//
// Windows. Whoever presses Cancel when Windows asks gets two rules that block the program for ever, and is never asked again; nobody connects that with "my phone does not reach it" a week later. So the rules are
// looked at, which needs no rights. Changing them needs an administrator: the program is started again for this one job, and Windows asks the user. Linux. Nobody but root sees the rules. It is found out which
// firewall runs, and the line to type is given.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed {
struct Firewall {
    enum class Lets {
        In,                                                   // others get in
        Nobody,                                               // it keeps them out
        Unknown,                                              // it runs, and only root knows its rules; or another product decides
    } lets = Lets::In;
    bool is_public = false;                                   // Windows: the network counts as a public one
    bool can_fix = false;                                     // allow_in_firewall() would help
    std::string text;                                         // for the user, a sentence: "Windows blocks other devices."
    std::string line;                                         // to be typed in a terminal, where that is the way; else empty
    std::string rule;                                         // the name of the rule that decides, for the log
    std::string brief;                                        // the text for the terminal, with what to type; names that are not ours in quotes. Empty: others get in, there is nothing to say
};
// For this program and this port, as it is now. Nothing: there is no firewall to speak of. Up to half a second.
std::optional<Firewall> look_at_firewall(int port);

enum class FirewallChange { Done, Cancelled, Failed };
// Exactly one rule for this program, and those that block it go / everything about this program goes. Windows asks for the administrator, on the screen of this computer; returns when that is decided.
// `err`: a sentence.
FirewallChange allow_in_firewall(std::string& err);
FirewallChange forget_in_firewall(std::string& err);

// `bfuzed --firewall allow | remove`: the same in the terminal, and the job that the elevated program does. The exit code.
int firewall_command(const std::string& word);

// Calls `changed` when somebody has changed the rules, until it is destroyed (Windows; elsewhere nobody tells). Nothing runs meanwhile.
class FirewallWatch {
public:
    explicit FirewallWatch(std::function<void()> changed);
    ~FirewallWatch();
    FirewallWatch(const FirewallWatch&) = delete;
    FirewallWatch& operator=(const FirewallWatch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// ---------------------------------------------------------------------------------------------------------------------
// The rules as plain data, so that verdict and change can be tried without touching any
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr int kDomainNet = 1, kPrivateNet = 2, kPublicNet = 4;                                         // kinds of networks, as bits

struct FirewallRule {                                         // for what comes in
    std::string name, group, program, service, ports, remotes;                                                // ports: "*", "8816", "8000-9000,80"; remotes: "*", "LocalSubnet", "192.168.1.0/255.255.255.0"
    int protocol = 256;                                       // 6: TCP, 256: any
    int profiles = 0x7fffffff;
    bool allows = false, on = true;
    bool special = false;                                     // for some adapters, addresses or apps only: it says nothing about us
};

class FirewallRules {                                         // where they are kept
public:
    virtual ~FirewallRules() = default;
    virtual bool list(std::vector<FirewallRule>& to) = 0;     // those for what comes in
    virtual bool remove(size_t which) = 0;                    // by its place in the last list; the other places stay
    virtual bool add(const FirewallRule& rule) = 0;
};

struct FirewallSetup {
    int profiles = kPrivateNet;                               // of the network by which others are likely to come
    struct Profile { bool on = true, blocks_all = false, lets_in = false; };                    // blocks_all: also what the rules allow; lets_in: what no rule speaks of
    Profile domain, home, open;
    bool rules_count = true;                                  // the rules of this computer; false: only those of the company
    std::string other_product;                                // the firewall of another maker that has taken over: "ESET Firewall"
    std::vector<FirewallRule> rules;
};
Firewall verdict(const FirewallSetup& setup, const std::string& program, int port);

// Lets the program in on networks of these kinds, or takes away whatever speaks of it. `is_there`: whether a program still exists: a rule of ours for one that has moved away is taken along.
bool change_rules(FirewallRules& rules, const std::string& program, bool allow, int profiles, const std::function<bool(const std::string&)>& is_there);

// Of the system, for platform/firewall.cpp alone.
namespace firewall_of_the_system {
std::string program();
std::optional<Firewall> look(int port);
FirewallChange change(bool allow, std::string& err);
bool would_take(const FirewallRule& rule);                    // the system understands every word of it; it is put nowhere
}  // namespace firewall_of_the_system

}  // namespace bfuzed
