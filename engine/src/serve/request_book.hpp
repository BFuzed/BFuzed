#pragma once
// The requests of this engine for whoever looks after it: what runs and what it is doing, what is queued, how each one has ended and how fast it was, and the last minutes of work second by second. Figures only,
// never what was asked or answered. The connection threads bring a request, the engine thread tells how it goes on, the reporter reads (serve/reporter.hpp).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bfuzed {
struct Job;

enum class RequestPhase { Queued, Prefill, Reasoning, Generating, Tool };
const char* request_phase_name(RequestPhase p);               // "queued" | "prefill" | "reasoning" | "generating" | "tool"

class RequestBook {
public:
    struct Arrival {
        uint64_t number = 0;                                  // by which the server in front knows it; 0: it came to the engine directly, and gets one of the engine's own
        std::string id;                                       // of its response
        std::string api;                                      // "chat" | "responses" | "messages" | "completions" | "embeddings"
        int prompt = 0;                                       // tokens
        int choices = 1;
        bool to_the_end = false;                              // the context is what limits its reply: one that comes to its limit has filled it
        std::string ran;                                      // JSON: the values it runs with, and which of them it brought itself
    };

    struct Row {                                              // one that is there
        uint64_t number = 0;
        std::string id, api;
        RequestPhase phase = RequestPhase::Queued;
        double started = 0.0;                                 // when it came, in seconds since 1970
        int prompt = 0, cached = 0, output = 0, reasoning = 0;
        int read = -1;                                        // of the prompt so far, the cached ones included; -1: not told
        double read_speed = 0.0, left = -1.0;                 // while its prompt is read: tokens a second, and the seconds that are left; 0 and -1: not told
        double prefill = 0.0;                                 // how fast its prompt was read, tokens a second; 0: it is still read, or it was too short to say
        double speed = 0.0;                                   // of its output so far; 0: not yet
        bool can_answer = false;                              // it reasons, and can be told to answer now
    };
    // All that was done since the start. What lies between two of them gives the speed of all requests together.
    struct Sums {
        uint64_t output = 0, prefill = 0;                     // tokens: generated (but for the first ones of each request, which come with its prompt), read (not those from the prompt cache),
        double output_seconds = 0.0, prefill_seconds = 0.0;   // and the time that took: several at once count once
        uint64_t ended = 0;
    };
    struct Picture {
        std::vector<Row> running, queued;                     // in the order they came
        Sums sums;
    };

    struct Begun { uint64_t number = 0; int prompt = 0, cached = 0; };
    struct Ended {
        uint64_t number = 0;
        std::string id, api;
        double ended = 0.0;                                   // seconds since 1970
        double seconds = 0.0, waited = 0.0;                   // from its coming to its end; until the engine took it
        double prefill_seconds = 0.0, first = 0.0, output_seconds = 0.0;                       // reading its prompt; from its coming to its first token; from there to the last one
        int prompt = 0, cached = 0, output = 0, reasoning = 0;
        double prefill = 0.0, speed = 0.0;                    // tokens a second; 0: too short to say
        uint64_t drafted = 0, kept = 0;                       // JobEnd::drafted, kept, of all its choices
        std::string end;                                      // "done" | "tool" | "length" | "context" | "cancelled" | "gone" (its client) | "failed" | "refused"
        std::string error, code;                              // why, in a sentence, and the API's word for it
        int status = 0;                                       // of the answer to one that was not taken
        std::string ran;
    };
    struct News { std::vector<Begun> begun; std::vector<Ended> ended; };

    // A second in which something ran. The time between them is not kept, only how long it was: `rest`.
    struct Second {
        uint64_t n = 0;                                       // counts up from 1
        double at = 0.0;                                      // its end, in seconds since 1970
        double output = 0.0, prefill = 0.0;                   // tokens a second of all requests together; -1: something ran and nobody has said yet how fast
        double rest = 0.0;                                    // for so many seconds nothing had run before it
        int failed = 0;
    };
    static constexpr size_t kSeconds = 300;                   // so many are kept
    static constexpr int kEnough = 16;                        // fewer tokens say nothing about a speed

    // One request. The assembler of a reply holds it and reports; a request with several choices has one card and one report for each.
    class Card {
    public:
        void started();                                       // the engine has taken it: its prompt is read
        void waits();                                         // the engine had no memory for it after all: it is queued again
        void read(int cached, int reached);                   // so much of its prompt was in the prompt cache, and so much has been read (-1: not known)
        void tokens(int output, int reasoning, RequestPhase now);                              // more of its reply
        void left();                                          // its client has closed the connection
        void given_back();                                    // the engine ends without having done anything for it: the server asks the next one, and nothing is told of it here
        void ended(const std::string& end, const std::string& error, int cached, uint64_t drafted = 0, uint64_t kept = 0);

    private:
        friend class RequestBook;
        using Clock = std::chrono::steady_clock;
        RequestBook* book = nullptr;
        Arrival of;
        double at = 0.0;                                      // when it came, on the clock on the wall
        int cached_ = 0, reached = -1, counted = 0, output_ = 0, reasoning_ = 0, open = 1, taken_n = 0;    // counted: of its prompt, in the sums already; taken_n: choices the engine has taken
        RequestPhase phase = RequestPhase::Queued;
        Clock::time_point came, taken, first, last, read_at;
        bool told = false, has_first = false, gone = false, has_left = false;
        uint64_t drafted_ = 0, kept_ = 0;
        std::string end, error;
        std::vector<std::weak_ptr<Job>> jobs;
    };

    // Called whenever take_news() has something new, on any thread and under a lock: it may only wake somebody. Set before the first request.
    std::function<void()> on_news;
    News take_news();                                         // what has begun and ended since the last time, in this order

    std::shared_ptr<Card> arrive(Arrival a);
    // What cancel() ends. `since`: calls() when the request came; when all were told to end in the meantime, that holds for this one, too.
    void set_jobs(const std::shared_ptr<Card>& card, const std::vector<std::shared_ptr<Job>>& jobs, uint64_t since);
    uint64_t calls() const { return calls_; }                 // how often cancel_all() was called
    void withdraw(const std::shared_ptr<Card>& card);         // it was turned away after all
    // One that the engine does not take, or could not begin: it is over at once.
    void refused(const Arrival& a, const std::string& end, const std::string& code, const std::string& why, int status);
    bool cancel(uint64_t number);                             // false: it is not there any more
    bool cancel(const std::string& id);
    int cancel_all();

    Picture picture() const;
    bool busy() const { return busy_; }                       // something runs or is queued
    std::vector<Second> seconds(uint64_t behind);             // those behind number `behind` that are over
    // Somebody looks: then on_news also comes when a request does something else than before, and moves() says how often that was.
    void watched(bool on) { watched_ = on; }
    uint64_t moves() const { return moves_; }

private:
    using Clock = std::chrono::steady_clock;
    static double wall();
    // (mu_ is held in all of these)
    void moved();
    void begins(Card& c);                                     // the server is told, once
    void close(Card& c);
    void tell(Ended e);
    void runs(int prefilling, int generating, Clock::time_point now);
    void count_prompt(Card& c, int until, Clock::time_point now);
    void pass(Clock::time_point now);                         // closes the seconds that are over

    std::atomic<uint64_t> calls_{0};
    std::atomic<bool> busy_{false}, watched_{false};
    std::atomic<uint64_t> moves_{0};
    mutable std::mutex mu_;
    std::deque<std::shared_ptr<Card>> live_;                  // in the order they came

    News news_;
    Sums sums_;
    uint64_t own_ = 0;                                        // numbers of the engine's own

    int prefilling_ = 0, generating_ = 0;                     // requests that do so now
    Clock::time_point prefill_since_, output_since_;          // up to here their time is in the sums
    Clock::time_point rests_since_;
    bool worked_ = false;                                     // something has run already
    struct Open {                                             // the second that is under way
        Clock::time_point until;
        uint64_t output = 0, prefill = 0;
        double output_seconds = 0.0, prefill_seconds = 0.0, rest = 0.0;
        bool generated = false, prefilled = false;            // somebody did so in it
        int failed = 0;
    } open_;
    bool ticking_ = false;                                    // open_ is one
    double output_was_ = -1.0, prefill_was_ = -1.0;           // the speeds of the last second in which somebody said how far he was; -1: nobody has yet
    uint64_t second_n_ = 0;
    std::deque<Second> seconds_;                              // oldest first
};

// The name a client gives itself in its User-Agent, as a person would write it: "claude-cli/2.1 (external, cli)" -> "Claude Code", "OpenAI/Python 1.99" -> "OpenAI Python", "curl/8.4" -> "curl". Empty when it says nothing.
std::string client_name(const std::string& user_agent);

}  // namespace bfuzed
