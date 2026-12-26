#pragma once
// Who reaches the server and what he may do: decided here for every request, before any part of the server sees it.
//
//   This computer      a person at the interface, a program, a script: everything, without a secret. (Programs have to send the key when the user wants it so; the interface never.)
//   Another device     by the network, or out of a tunnel or a proxy on this computer. It uses the model with the API key, or without one when the user has opened the network; it manages the server only when
//                      the user allows that, with the admin token. A device that has shown the token is known again by a value of its own, until the user removes it
//   A website          a page from elsewhere in anybody's browser: nothing, unless it is on the user's list; and then it uses the model and manages nothing
//
// "Without a key" means the user's own network: whoever comes from the internet needs the key in any case. All of it can be changed while requests run and counts from the next one on.
// It is kept in UserData/access.json, which only its user may read.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "platform/other_end.hpp"
#include "server/facts.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class BackupPart;
class Doors;

enum class Network { Local, Key, Open };                      // this computer only; the network with the API key; the network without one
enum class ManageOthers { Off, Token, Open };                 // other devices: not at all; with the admin token; whoever is in the network

struct AccessOptions {
    std::string file;                                         // UserData/access.json
    // From the command line: these count for this run, whatever is saved. A change by the user counts until the next start.
    std::string host;                                         // --host; empty: not given
    std::string key, token;                                   // --api-key, --admin-token
    std::optional<bool> ask_local;                            // --api-key-local
    std::optional<ManageOthers> manage;                       // --manage
    std::vector<std::string> websites;                        // --cors-origins; "any" or "*": every website
    bool behind_proxy = false;                                // --image-remote-only
    // Whether the doors are really opened to the network.
    bool to_the_network = true;
    // How the program at the other end of a connection within this computer is found. Empty: the system is asked.
    std::function<OtherEnd(const HttpRequest&)> other_end;
};
// What the words of the command line say of it (the API key is read by the parser). False with `err`: a file cannot be read, or what stands there is no secret.
bool access_from_words(const std::vector<std::string>& words, AccessOptions& out, std::string& err);

class Access : public Gate, public Module {
public:
    Access(AccessOptions opt, Board& board, Facts& facts, Notes& notes);
    ~Access() override;

    std::string host() const;                                 // where the doors have to listen: "127.0.0.1", "0.0.0.0", or one address of this computer
    void use(Doors& doors);                                   // before start(). They are moved when the network is opened or closed
    void moved();                                             // the port is another one now: the addresses for others follow
    std::vector<std::string> said_at_the_start() const;       // for the terminal: who gets in besides this computer, and how; empty: nobody. No secret stands in it

    // ---- Gate: for every request, from many threads ----
    // `manages` is found out from Right::See on; a request of the programs' API is not kept waiting for it, and there it is false.
    Caller who(const HttpRequest& req, Right needed) override;
    Denied check(const HttpRequest& req, const Caller& who, Right needed) override;
    std::string cors(const HttpRequest& req, const Caller& who, Right needed) override;

    // What stands in the topic "server" for this reader alone, as members: "may":"manage","local":true,"key_required":false
    std::string own(const Caller& who) const;
    // Opens the interface's own door, for Studio: ?door=<token> or the cookie bfuzed-door=<token>. Another one in each run. Whoever shows it there is this computer.
    std::string door_token() const;
    // The body of POST /v1/server/access that puts this website on the list, for the key "Allow this website".
    std::string with_website(const std::string& origin) const;

    std::vector<Route> routes() override;                     // /v1/session, /v1/server/access, /secret, /devices/remove, /firewall/...
    void start() override;
    void stop() override;

    // For a backup: the rules; the key and the token, which come along only when the user asks for them.
    BackupPart& backup_rules();
    BackupPart& backup_secrets();

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

const char* word(Network n);                                  // "local", "key", "open"
const char* word(ManageOthers m);                             // "off", "token", "open"

}  // namespace bfuzed
