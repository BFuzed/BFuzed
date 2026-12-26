#pragma once
// The port of the server: whether it can be had, who has it, the next one that is free, and taking it. And the one server of a folder: whoever starts a second one finds the first.
//
// `host` is where the server is to be reached, in the words of --host: "127.0.0.1" or "localhost": this computer only; "0.0.0.0" or "::": every computer that can reach this one; or one address of this computer.
// Behind each of the first two stand an IPv4 and an IPv6 address, because a client that says "localhost" may mean either; one address of its own is joined by those of this computer, so that the page always
// works here. A system without IPv6 has the IPv4 ones alone.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed {
inline constexpr int kDefaultPort = 8816;

enum class PortState {
    Free,
    Taken,                                                    // a program has it: `holder`
    Closing,                                                  // the program that had it has ended, and the system still closes its connections: free in a moment
    Reserved,                                                 // nobody has it, and the system does not give it: Windows keeps ranges for Hyper-V, WSL and others
    NoRight,                                                  // below 1024 a program needs a right of its own (Linux)
    Unsafe,                                                   // browsers refuse to open it, because another kind of server uses it by custom: 6000, 6667, 10080, ...
    Impossible,                                               // no port: 0, 70000; or `host` is no address of this computer
};
const char* word(PortState s);                                // "free", "taken", "closing", "reserved", "no_right", "unsafe", "impossible"

struct PortHolder {
    uint32_t pid = 0;                                         // 0: not told
    std::string program;                                      // "node.exe"; empty: not told (Linux: another user's program)
    std::string path;                                         // its file with the folder; empty: not told
    bool bfuzed = false;                                      // a server like this one,
    bool this_home = false;                                   // and the one of this folder
    std::string address;                                      // where `bfuzed` shows its page
};

struct PortLook {
    int port = 0;
    PortState state = PortState::Free;
    std::optional<PortHolder> holder;
    std::string text;                                         // the state in a sentence for the user: "Port 8816 is used by node.exe."
    std::string detail;                                       // the words of the system, for the log
};

// How it is now. It asks the system and tries to take the port for a moment; nobody outside is asked. `user_data` tells the server of this folder from others.
PortLook look_at_port(int port, const std::string& host, const std::string& user_data = {});
// The first free one from `from` on, `from` included; none within a hundred: empty.
std::optional<int> next_free_port(int from, const std::string& host);
std::string port_json(const PortLook& look, std::optional<int> next);         // {"port": 8080, "state": "taken", "text": "...", "holder": {...}, "next": 8081}

// Sockets that listen on one port, all of them or none. No child of this process inherits them.
class Listening {
public:
    Listening() = default;
    ~Listening() { close(); }
    Listening(Listening&& other) noexcept { *this = std::move(other); }
    Listening& operator=(Listening&& other) noexcept;
    void close();
    int port() const { return port_; }
    const std::vector<uintptr_t>& sockets() const { return sockets_; }                         // of the system (SOCKET); the IPv4 one first
    std::vector<uintptr_t> release();                         // they are the caller's now

private:
    friend bool listen_on(int port, const std::string& host, double patience, Listening& out, PortLook& why, const std::string& user_data);
    int port_ = 0;
    std::vector<uintptr_t> sockets_;
};

// Takes the port: when this says yes, nobody else has it, however many ask in the same moment. False with `why`. Port 0: one that the system chooses and a browser opens. `patience`: so many seconds it
// waits for a port that another server like this one is about to give back (a new start), or that the system still closes.
// The same port for another `host` cannot be had while this process has it: close the old ones first, and take them again when this says no.
bool listen_on(int port, const std::string& host, double patience, Listening& out, PortLook& why, const std::string& user_data = {});

// ---- the one server of a folder ----

// UserData/running.json, there as long as a server runs with this folder: {"pid": 4711, "started": 1798171680.120, "version": "1.1.0", "host": "127.0.0.1", "port": 8816, "page_port": 50123, "owner": 0}
struct RunningServer {
    uint32_t pid = 0;                                         // 0: it has only just begun
    double started = 0.0;                                     // seconds since 1970
    std::string version;
    std::string host;
    int port = 0;                                             // of the API; 0: it has none (yet): its port is taken, and somebody is being asked
    int page_port = 0;                                        // of this computer only, for the interface: there also when `port` is not to be had
    uint32_t owner = 0;                                       // the process that looks after it; 0: none, it goes on by itself
};

// The system deletes the file and lets go of it when the process ends, however it ends. What a power cut leaves behind belongs to nobody and is taken over.
// Others read it with running_server(): on Windows it can only be opened by someone who allows its deletion (FILE_SHARE_DELETE).
class OnlyServer {
public:
    OnlyServer();
    ~OnlyServer();                                            // the folder is free
    OnlyServer(const OnlyServer&) = delete;
    OnlyServer& operator=(const OnlyServer&) = delete;

    enum class Result { Yes, Another, CannotTell };           // CannotTell: the folder knows no locks (some network drives) or cannot be written; `err` has the words. The port alone decides then
    // First of all, before the port is taken. `patience`: so many seconds it waits for the one before to end (a new start).
    Result become(const std::string& user_data, const RunningServer& me, double patience, RunningServer& other, std::string& err);
    void tell(const RunningServer& me);                       // how it is reached now: when it listens, when the port or the owner changes

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// The server that runs with this folder now; empty: none does.
std::optional<RunningServer> running_server(const std::string& user_data);

}  // namespace bfuzed
