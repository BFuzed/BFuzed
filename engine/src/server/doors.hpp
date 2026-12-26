#pragma once
// The doors of the server: the port of the API, for this computer or for others too, and one of its own for the interface at this computer, which is there while the other is taken or being changed. Doors open
// and shut while everything goes on; replies that run finish on the connection they began on.
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "platform/port.hpp"
#include "serve/http_server.hpp"
#include "server/backup.hpp"
#include "server/board.hpp"
#include "server/facts.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class Doors : public Module {
public:
    struct Given { int port = 0; bool by_file = false; std::string as; };                                   // the port that this start came with: on its command line, as it was written there, or in its configuration file
    struct Options {
        std::string user_data;                                // tells the server of this folder from others
        std::string file;                                     // UserData/port.json: one port for the terminal, the interface and BFuzed Studio, the last that was chosen in any of them. Empty: none is kept
        std::string host = "127.0.0.1";                       // "127.0.0.1": this computer; "0.0.0.0": others, too
        std::optional<int> port;                              // empty: the one that is kept, else the usual one
        std::optional<Given> given;
        bool own_door = false;                                // one for the interface, too
    };
    Doors(HttpServer& http, Board& board, Facts& facts, Notes& notes, Options opt);
    ~Doors() override { stop(); }

    // Takes the port. False with `why`: it cannot be had; the interface's own door is open all the same.
    bool open(PortLook& why);
    bool open_own();                                          // the interface's own door, when it was not asked for before: the question about the port is asked there
    // The API is to be reached there from now on: the new door opens, whoever reads is told where it goes on, the old one shuts when they have gone. Nothing changes when it cannot be had.
    bool move(int port, const std::string& host, PortLook& why);

    // What somebody chooses at the terminal, by --port or by his answer when the port is taken, is a choice like one in the interface: it is kept, once the server listens on it. True: until now another one was.
    bool keep_chosen(int port);

    int port() const;                                         // of the API; 0: it has none
    std::string host() const;
    int own_port() const { return own_port_; }                // of the interface's own door; 0: there is none
    bool is_own(int door) const { return door != 0 && door == own_door_; }
    std::string address() const;                              // "http://127.0.0.1:8816", for this computer
    std::optional<int> next_free(int wanted) const;           // the first one that can be had, from the one on that was wanted
    // Asked after a change: where it listens now is remembered by whoever does that (settings, UserData/running.json).
    std::function<void()> moved;
    // Told when a door listens and nobody has been answered on it yet, with the port of the API (0: none) and of the own door: whoever finds the server by UserData/running.json finds it from its first answer on.
    std::function<void(int port, const std::string& host, int own_port)> known;

    BackupPart& backup() { return part_; }                    // the port that is kept
    std::vector<Route> routes() override;
    void stop() override;

private:
    class Part : public BackupPart {
    public:
        explicit Part(Doors& d) : d_(d) {}
        std::string key() const override { return "port"; }
        std::string title() const override { return "Port"; }
        int version() const override { return 1; }
        Json give() const override;
        Fit fit(const Json& data, int version) const override;
        bool take(const Json& data, int version, std::string& err) override;

    private:
        Doors& d_;
    };
    bool keep(int port, std::string& err);                    // for the next starts
    void tell();
    void elsewhere();                                         // a note as long as it listens on another port than it was to: programs do not find it there by themselves

    HttpServer& http_;
    Board& board_;
    Facts& facts_;
    Notes& notes_;
    Options opt_;
    mutable std::mutex mu_;
    std::mutex moving_;                                       // one change at a time
    int door_ = 0, port_ = 0;
    int own_door_ = 0, own_port_ = 0;
    std::optional<PortLook> trouble_;                         // the port that was wanted could not be had, and there is no other yet
    std::optional<PortLook> wanted_;                          // the same, until it can be had after all
    std::mutex keeping_;                                      // one is written after the other
    std::atomic<int> kept_{kDefaultPort};
    Part part_{*this};
    std::thread old_;                                         // shuts the door that was left
};

}  // namespace bfuzed
