#pragma once
// The inside of server/access.*; nobody else includes it.
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "chat_format.hpp"
#include "platform/firewall.hpp"
#include "platform/network.hpp"
#include "server/access.hpp"
#include "server/backup.hpp"
#include "server/secrets.hpp"
#include "server/who.hpp"

namespace bfuzed {
struct AccessRules {                                          // what the user has decided
    Network network = Network::Local;
    ManageOthers manage = ManageOthers::Off;                  // holds only while others can come at all: by the network, or by a proxy
    bool ask_local = false, behind_proxy = false, any_website = false;
    std::string listen;                                       // one address of this computer; empty: all of them
    std::vector<std::string> websites;
    std::string key, token;
    bool operator==(const AccessRules&) const = default;
};

struct AccessWish {                                           // a change of them; empty: stays
    std::optional<Network> network;
    std::optional<ManageOthers> manage;
    std::optional<bool> ask_local, behind_proxy, any_website;
    std::optional<std::string> listen, key, token;
    std::optional<std::vector<std::string>> websites;
};

struct Device {                                               // that has shown a secret, and has got a value of its own for it
    std::string id, name, address;                            // "d1", "iPhone", "192.168.1.33"
    bool by_token = false;                                    // else by the API key: it may use the model
    std::string of;                                           // the digest of that secret: with another one it does not count
    bool stays = false;                                       // for a year; else until its browser is closed
    double since = 0.0, last = 0.0;
};

struct Access::Impl {
    Impl(AccessOptions o, Board& b, Facts& f, Notes& n) : opt(std::move(o)), board(b), facts(f), notes(n) {}

    // As it is now. It is replaced as a whole, so a request sees one state from its beginning to its end.
    struct State {
        AccessRules rules;
        secrets::Digest key{}, token{};                       // of those in the rules
        std::map<secrets::Digest, Device> devices;            // by the digest of what their cookie holds
        Known us;
        std::vector<NetAddress> nets;
    };
    std::shared_ptr<const State> now() const;
    void put(State s);
    static void look_around(State& s);                        // its networks and names, as they are now

    // ---- one request (access.cpp) ----
    enum class Shown { Nothing, Wrong, Key, Token };
    struct Seen {                                             // what was found out about it
        Sight at;
        bool own_door = false;                                // Studio's window, or another program of ours: the interface, whatever else holds
        bool person = false;                                  // nothing speaks against somebody who sits here
        bool website = false;                                 // a page from elsewhere that is not on the list
        bool given = false, key = false, token = false;       // a secret was sent, and it is right; or a cookie that was given for it
        std::string id, name;                                 // of the device that the cookie knows
        double wait = 0.0;                                    // too many wrong ones: nothing is compared before that
        std::vector<secrets::Digest> wrong;                   // what was sent and is neither
    };
    Seen see(const HttpRequest& req, const State& s, Caller& c, bool with_program);
    bool needs_key(const State& s, const Seen& x) const;
    bool may_manage(const State& s, const Seen& x) const;
    static bool others_come(const State& s) { return s.rules.network != Network::Local || s.rules.behind_proxy; }
    static bool others_manage(const State& s) { return others_come(s) && s.rules.manage != ManageOthers::Off; }
    bool in_own_network(const State& s, const std::string& address) const;
    Denied explain(const State& s, const Seen& x, Right needed) const;
    static bool counts(const Seen& x) { return x.at.place != Place::Here && !x.own_door; }                 // whose wrong tries count: whoever sits here could read the secrets anyway
    static std::string counted_as(const Sight& at);
    static std::string crowd_of(const State& s, const Sight& at);
    void was_right(const State& s, const Sight& at, bool with_token);
    void was_wrong(const State& s, const Sight& at, const secrets::Digest& given, const std::string& name);
    std::string cookie_name() const { return "bfuzed-" + id; }
    std::string inside_net(const State& s, const std::string& address) const;
    void somebody_from_outside(const std::string& address, const std::string& name, bool by_network);

    // ---- what is kept (access.cpp) ----
    void load();
    bool save(std::string& err);                              // change_m is held
    static bool complete(AccessRules& now, AccessRules& kept);
    struct Refused {
        int status = 0;
        std::string code, param, message, port;               // port: JSON, who has it and which one is free
        explicit operator bool() const { return status != 0; }
    };
    // All or nothing. `keep`: the device that asks for it, which stays signed in when a secret changes.
    Refused change(const AccessWish& w, const std::string& keep, std::string& not_saved);
    void come_again(bool everybody);                          // whoever reads a stream ends it and asks anew what he may: other devices, or this computer, too
    std::string host(const State& s) const;                   // where the rules want the doors to be
    std::string door(const State& s) const { return opt.to_the_network ? host(s) : "127.0.0.1"; }
    void tell();                                              // the topic
    void watch();                                             // the rules of the firewall, while others may come; change_m is held

    // ---- calls (access_api.cpp) ----
    std::vector<Route> routes(Access& self);
    std::string sign_in(const HttpRequest& req, const Sight& at, bool by_token, bool stays, const std::string& name);       // the header line that gives the browser its cookie
    void open_session(Asked& a);
    void end_session(Asked& a);
    void change_access(Asked& a);
    void change_secret(Asked& a);
    void remove_device(Asked& a);
    void firewall_call(Asked& a, const std::string& what);

    // ---- tunnels that do not say so (access.cpp) ----
    // Who is at the other end is looked up for whoever wants more than the programs' API: it takes a thousandth of a second or more. But a tunnel that passes on bare requests would make the whole internet
    // programs of this computer. So the first request of each program is looked at, others now and then, beside their work; and once one has come out of a tunnel, all of them.
    bool looks_closer(const HttpRequest& req);
    OtherEnd at_the_other_end(const HttpRequest& req) const;
    void has_forwarded(const std::string& program);           // mu is held

    // ---- what takes its time: a thread of its own, asleep when there is nothing ----
    void ask(bool nets, bool walls);
    void work();
    bool aside(std::unique_lock<std::mutex>& lock, std::string& answer, std::function<std::string()> question);

    const AccessOptions opt;
    Board& board;
    Facts& facts;
    Notes& notes;
    Doors* doors = nullptr;
    const std::string door_token = secrets::random_hex(16), computer = computer_name();
    secrets::Tries tries;

    mutable std::mutex mu;                                    // of what stands below, for a moment only
    std::shared_ptr<const State> state = std::make_shared<State>();
    std::map<std::string, std::string> names;                 // of other devices, by address; empty: asked for, not known (yet)
    std::map<std::string, double> last;                       // when each device that is signed in was here
    std::string outside_name, outside_address;                // the last other device,
    double outside_at = 0.0, outside_told = 0.0;
    double came_in_at = 0.0;                                  // when the last one came by the network itself, not by a tunnel
    std::optional<Firewall> firewall;
    double firewall_at = 0.0;                                 // when it was looked at
    std::string reachable;                                    // a name of this computer that works for others
    double names_at = 0.0;                                    // when this computer's own names were looked up
    std::set<std::string> known_programs;                     // that have used the model from here, by what they say of themselves
    double looked_at = 0.0;                                   // when somebody was looked at beside his request
    bool tunnel_here = false;                                 // one that does not say so

    std::mutex tell_m;                                        // one word about it after the other
    std::mutex change_m;                                      // one change at a time
    AccessRules saved;                                        // without what the command line has said
    Json file;                                                // as it was read: what a newer version has put there stays
    std::string id;                                           // of this server: two of them on one computer must not take each other's cookie
    int last_device = 0;
    std::optional<std::string> key_before, token_before;      // for "Undo"

    std::condition_variable wake;                             // with mu
    std::thread worker;
    bool working = false, stopping = false, want_nets = false, want_walls = false;
    std::vector<Ip> want_names;
    std::optional<HttpRequest> want_look;                     // whose other end: only where it comes from
    std::unique_ptr<NetworkWatch> net_watch;
    std::unique_ptr<FirewallWatch> wall_watch;

    std::unique_ptr<BackupPart> rules_part, secrets_part;
};

std::unique_ptr<BackupPart> make_rules_part(Access::Impl& p);                                                 // access_backup.cpp
std::unique_ptr<BackupPart> make_secrets_part(Access::Impl& p);

Json rules_json(const AccessRules& r);                        // without the secrets
AccessRules read_rules(const Json& j);                        // what cannot be read has its usual value; secrets included when they are there
std::optional<Network> network_of(const std::string& word);
std::optional<ManageOthers> manage_of(const std::string& word);
Json websites_json(const AccessRules& r);                     // "own", "any" or the list
JsonObject firewall_json(const Firewall& f);
std::string cookie_of(const HttpRequest& req, const std::string& name);
std::string named_by_browser(const std::string& user_agent);  // "iPhone", "Windows, Edge"

inline Json json_of(const std::string& s) { Json j; j.type = Json::Str; j.s = s; return j; }
inline Json json_of(bool b) { Json j; j.type = Json::Bool; j.b = b; return j; }

}  // namespace bfuzed
