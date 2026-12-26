#pragma once
// What everybody may know about the server, as topics (the forms: docs/api.md): each is one JSON object, put here whole by whoever owns it when it has changed. The page, the tray and the mini window read them
// through GET /v1/events. Only the newest is kept, so whoever reads slowly misses steps on the way, never the end, and nothing piles up for him.
//
// Any thread may call, also with locks of its own held: whoever puts a topic never waits for those who build on it.
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/timers.hpp"

namespace bfuzed {
struct TopicKind {
    const char* name;
    bool manage;                                              // only for those who may manage the server; else for everybody who may use it
    bool live;                                                // made only while somebody wants it, and forgotten afterwards
    bool grows;                                               // only ever added to: readers get what is new instead of the whole
};

class Board {
public:
    explicit Board(Timers& timers);
    Board(const Board&) = delete;
    Board& operator=(const Board&) = delete;

    static const TopicKind* kind(std::string_view topic);     // "settings:muse-30b" is of the kind "settings". Null: there is no such topic
    static const std::vector<TopicKind>& kinds();
    const std::string& run() const { return run_; }           // this life of the server: the numbers of the topics begin anew with it

    // ---- whoever makes a topic ----
    // How it is now, whole. The same text again is no change and wakes nobody. `for_others`: what those get who may not manage; empty: the same. A live topic that nobody wants is not kept: whoever asks for it
    // next would get old figures.
    void put(const std::string& topic, std::string json, std::string for_others = {});
    std::string get(const std::string& topic) const;          // empty: nothing was put there yet
    bool wanted(const std::string& topic) const;              // somebody reads it now
    bool made(const std::string& topic) const;                // it is there, or somebody makes it as soon as it is wanted
    // `f(topic, true)`: somebody wants it, and nobody did before; `f(topic, false)`: nobody has wanted it for three seconds. A live topic is put as soon as it is wanted, also when nothing goes on. For a kind with
    // parts ("settings") `f` gets the full name. Called on whatever thread it happens, never twice at a time.
    void on_wanted(const std::string& topic, std::function<void(const std::string& topic, bool wanted)> f);
    // Topics that grow: the entries stay with their owner. `all`: the first word for a new reader, `more`: what came after the entry `behind`, as a JSON array; empty: that is too long ago, the whole is sent.
    // Both say the number of the newest entry.
    struct Growing {
        std::function<std::string(uint64_t& newest)> all;
        std::function<std::string(uint64_t behind, uint64_t& newest)> more;
    };
    void grows(const std::string& topic, Growing from);
    void grown(const std::string& topic);                     // there are new entries
    // `f` is called soon after one of these topics has changed, on the thread of the timers, no lock held, and once for several changes that follow each other closely: so it looks at how things are now, not at
    // what has happened. It is told of its own puts, too.
    void on_change(const std::vector<std::string>& topics, std::function<void()> f);

    // ---- whoever reads ----
    struct Reading {
        std::vector<std::string> topics;                      // names that kind() knows and that this reader may have
        bool manages = false;
        std::map<std::string, uint64_t> have;                 // what he holds already, of this run
        std::map<std::string, std::string> own;               // members (JSON, "a":1,"b":2) that stand in a topic for this reader alone
        int door = 0;                                         // by which he came in
        bool local = true;                                    // he is at this computer
    };
    enum class Woken { News, Time, Over };
    struct Farewell { std::string why; int port = 0; };       // where the server goes on; 0: nowhere

    class Reader {
    public:
        Reader(Board& board, Reading what);
        ~Reader();
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;
        Woken wait(double most = 0.0);                        // until there is something for him, so many seconds at the most (0: however long it takes), or until it is over
        std::string news();                                   // as events: "event: engine\ndata: {...}\n\n", one for each topic that is new to him
        const std::vector<std::string>& topics() const { return r_.topics; }
        bool complete() const;                                // each of his topics has been put at least once
        std::string whole(const std::string& topic) const;    // one of them as it is now, as he may see it; empty: nothing was put there yet
        void leave();                                         // it is over: from any thread (the connection has gone)
        std::optional<Farewell> farewell() const;             // the server lets go of him

    private:
        friend class Board;
        Board& b_;
        const Reading r_;
        std::map<std::string, uint64_t> has_;                 // the numbers he was given last
        std::vector<std::string> fresh_;                      // topics that are new to him
        std::condition_variable woken_;
        bool over_ = false;
        std::optional<Farewell> bye_;
    };
    // Lets go of the readers it is `whom` true for: each gets a last word and ends. Returns when they have gone, `patience` seconds later at the most.
    void let_go(const std::function<bool(const Reading&)>& whom, const Farewell& word, double patience);

private:
    struct Topic {
        std::shared_ptr<const std::string> json, others;      // others: null when it is the same
        uint64_t n = 0;
        int readers = 0;
        bool on = false;                                      // its owner was told that it is wanted
        Timers::Id later = 0;
    };
    struct Owner { std::string topic; std::function<void(const std::string&, bool)> f; };
    struct Hearer { std::vector<std::string> topics; std::function<void()> f; bool due = false; };

    void wake(const std::string& topic);                      // everybody who reads it, and soon whoever builds on it. Under the lock
    void tell_hearers();
    void tell(const std::string& topic);                      // its owner, whether it is wanted
    bool newer(const Reader& r, const std::string& topic, const Topic& t) const;

    Timers& timers_;
    const std::string run_;
    mutable std::mutex mu_;
    std::map<std::string, Topic> topics_;
    std::map<std::string, Growing> growing_;
    std::vector<Reader*> readers_;
    std::condition_variable gone_;                            // a reader has gone
    std::deque<Owner> owners_;                                // of these two nobody goes, and nobody changes his place
    std::deque<Hearer> hearers_;
    bool telling_ = false;                                    // tell_hearers() comes soon
    std::mutex tell_mu_;
};

}  // namespace bfuzed
