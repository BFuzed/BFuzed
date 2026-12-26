#pragma once
// Brings blocks of one remote file with several connections at once and hands them on in their order (server/downloads.hpp).
//
// The connections fill blocks of 256 KB in a window of memory; whoever called run() takes them from its front. A connection asks for as much as it brings in about half a second, and stays open. When one is
// slow or silent, others take over what it has not done yet, so the front never waits long for a single one.
// The first request goes to the address of the hub, which leads to another one that holds for some time; that one is used for all others until it is refused, then the hub is asked again.
// When nothing comes on any connection, one of them tries again after 2, 5, 15, 30 seconds and then every minute, or when the server says; the others wait for what becomes of it.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "platform/disk.hpp"
#include "platform/https.hpp"
#include "server/downloads.hpp"

namespace bfuzed {
// What all connections of the program share: so many bytes a second, and so many requests at once.
class Throttle {
public:
    void set(uint64_t bytes_per_second);                      // 0: no limit
    uint64_t rate() const { return rate_; }
    double take(size_t n);                                    // seconds that whoever has got these bytes waits before it takes more

    void set_seats(int n) { seats_ = n; }
    bool enter();                                             // false: all seats are taken
    void leave() { --taken_; }

private:
    std::atomic<int> seats_{12}, taken_{0};
    std::atomic<uint64_t> rate_{0};
    std::mutex mu_;
    std::chrono::steady_clock::time_point free_{};            // when the bytes so far are paid for
};

// How fast something comes in: a point every half second, looked at over a window, so that the figure moves calmly and falls to nothing when nothing comes.
class Meter {
public:
    using Clock = std::chrono::steady_clock;
    void add(Clock::time_point now, uint64_t total);
    double over(double seconds, Clock::time_point now) const; // a second; 0 when too little is known
    double age(Clock::time_point now) const { return points_.empty() ? 0.0 : std::chrono::duration<double>(now - points_.front().at).count(); }

private:
    struct Point {
        Clock::time_point at;
        uint64_t total;
    };
    std::deque<Point> points_;
};

class Fetch {
public:
    struct Source {
        std::vector<std::string> urls;                        // the first that has the file is taken
        uint64_t from = 0, bytes = 0;                         // the piece of the remote file (all of it: from == 0)
        std::string sha256, git_id;
    };
    struct Receiver {                                         // all on the thread that called run()
        std::function<bool(uint32_t block, uint8_t* data, size_t n)> take;                      // the blocks, in order; false ends it
        std::function<void()> idle;                           // nothing is there to be taken at the moment
        std::function<void(const std::string& url)> address;  // of this very version: does not change when a new one comes out
        std::function<void()> changed;                        // state() is another one
    };
    enum class End { Complete, Stopped, NotTaken, Failed };

    Fetch(https::Session& session, Throttle& throttle, Source source, Receiver receiver);
    ~Fetch();
    End run(std::vector<uint32_t> blocks);                    // ascending; returns when all of them were taken, or when it is over

    // From any thread:
    void stop();
    void set_connections(int n);
    void hold(bool on);                                       // nothing is taken and, when the window is full, nothing comes
    void try_now();

    struct State {
        DownloadReason waits = DownloadReason::None;          // nothing comes, and why
        std::string detail;
        double retry = 0.0;                                   // seconds until the next try
        double speed = 0.0, steady = 0.0;                     // bytes a second over the line: of the last seconds, of the last half minute
    };
    State state() const;
    DownloadReason failure() const { return failure_; }       // End::Failed
    const std::string& detail() const { return detail_; }
    bool other_etag() const { return other_etag_; }           // the file seemed to be another one in between

private:
    static constexpr int kMostConnections = 16;
    using Clock = std::chrono::steady_clock;
    struct Slot {                                             // one block of the window
        disk::Pages memory;
        size_t have = 0, want = 0;
        uint32_t crc = 0;                                     // of what is there, taken when it came
    };
    enum class Verdict { None, Over, CutShort, Yield, Changed, NoRanges, WrongPlace, NotTheFile, NoMemory };
    struct Worker {
        std::unique_ptr<https::Connection> line;
        std::thread thread;
        size_t i = 0, end = 0;                                // these blocks of the list are its own
        bool busy = false;                                    // a request is under way
        bool waits = false;                                   // for room, or because of the limit: not for the server
        bool dropped = false;
        bool whole = false;                                   // asked for the file from its first byte (whole_)
        Verdict verdict = Verdict::None;
        uint64_t skip = 0;                                    // bytes in front of what is wanted, when the server sends the whole file
        Clock::time_point began{}, heard{}, not_before{};      // heard: its last byte, or the beginning of its request
        Clock::time_point well{};                             // a request of it ended as it should
        uint64_t got = 0;                                     // of this request
        double pace = 0.0;                                    // bytes a second
        int fails = 0;
    };

    void work(size_t index);
    bool may_ask(const Worker& w, size_t index, Clock::time_point now) const;
    bool task(Worker& w);
    size_t run_of(size_t i, size_t most) const;               // the end of the blocks from i on that lie side by side in the file
    void give_back(Worker& w);
    bool same_file(Worker& w, const https::Answer& a);        // by what the hub tells of it
    bool head(Worker& w, const https::Answer& a, const https::Request& r, bool first);
    bool data(Worker& w, const uint8_t* p, size_t n);
    void judge(Worker& w, const https::Answer& a, const std::string& asked, bool first);
    void trouble(Worker& w, DownloadReason reason, std::string detail, double wait);
    void next_url(DownloadReason reason, std::string detail);
    void fail(DownloadReason reason, std::string detail);
    void look_around(Clock::time_point now);
    void drop_lame(Clock::time_point now);
    size_t window() const;
    int useful() const;                                       // connections that this line has work for
    size_t block_bytes(uint32_t block) const;
    bool over() const { return stop_ || over_ || failure_ != DownloadReason::None; }

    https::Session& session_;
    Throttle& throttle_;
    const Source source_;
    const Receiver to_;

    mutable std::mutex mu_;                                   // everything below
    std::condition_variable news_, front_;                    // for the connections; for run()
    std::vector<uint32_t> list_;
    size_t base_ = 0;                                         // the first that was not taken yet
    size_t next_ = 0;                                         // the first that no connection has begun
    std::vector<std::pair<size_t, size_t>> holes_;            // what a connection gave back
    std::deque<Slot> slots_;                                  // from base_ on
    std::vector<disk::Pages> spare_;
    std::vector<std::unique_ptr<Worker>> workers_;
    int allowed_ = 8, cap_ = kMostConnections;                // connections: what was given to this file, what the server takes
    Meter meter_;
    uint64_t received_ = 0;                                   // bytes that came over the line
    double pace_ = 0.0;                                       // bytes a second of all of them, lately
    uint64_t pace_from_ = 0;
    Clock::time_point pace_since_{};
    int calm_ = 0;                                            // requests in a row since the server last said that it was too much
    bool stop_ = false, hold_ = false, over_ = false, tell_ = false;

    size_t url_ = 0;                                          // of source_.urls
    std::string address_;                                     // where it led; empty: to be asked
    bool asking_ = false;                                     // one connection is about to find out
    Clock::time_point address_at_{};
    int refused_ = 0;                                         // addresses in a row that did not hold
    bool whole_ = false;                                      // the server does not know parts: one connection, from the first byte
    std::string etag_, pinned_;
    bool other_etag_ = false;

    struct Line {
        int times = 0;                                        // tries in a row without success
        DownloadReason reason = DownloadReason::None;
        std::string detail;
        Clock::time_point since{}, until{};
        bool trying = false, flows = true;
        bool ordered = false;                                 // the server itself has said until when: nobody asks before, whatever still comes in
        uint64_t good = 0;                                    // bytes since then
    } line_;
    DownloadReason failure_ = DownloadReason::None;
    std::string detail_;
};

}  // namespace bfuzed
