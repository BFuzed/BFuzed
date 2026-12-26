#pragma once
// What the server has done, in figures: how much, for whom, how fast. Every request that has ended becomes a few numbers, which are added to the sums of its hour. Nothing of what was asked or answered is
// kept, no address and no file name.
//
// The sums lie in UserData/statistics, a file for each month (2026-12.jsonl), a line for each hour, model, client and kind of API, as JSON that a person can read. What is new is gathered in memory and added
// at the end of the file: some minutes after the work, when a model is unloaded, when the server ends. That is some hundred bytes each time; a crash costs the last minutes. In months that are over the hours are
// put together to days, so that years stay small: half a million requests of six programs in a year are 4 MB, an ordinary year some hundred KB.
//
// Nothing of what was written stays in memory, and nothing runs while no request ends: the files are read when somebody asks.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "server/reports_text.hpp"
#include "server/timers.hpp"

namespace bfuzed {
struct Json;

// A request that has ended.
struct FinishedRequest {
    double ended = 0.0;                                       // seconds since 1970; 0: now
    std::string model;                                        // "qwen4-35b/BFuzed6.59": what answered, not what was asked for. Empty: nothing did
    std::string client;                                       // counted_client(); empty: it does not say
    std::string api;                                          // "chat" | "responses" | "messages" | "completions" | "embeddings"
    uint64_t prompt = 0, cached = 0;                          // tokens; `cached` of them were in the prompt cache and were not read again
    uint64_t output = 0, reasoning = 0;                       // tokens; `reasoning` of them were reasoning
    uint64_t drafted = 0, kept = 0;                           // tokens that a draft had proposed; `kept` of them became part of the reply
    double waited = 0.0;                                      // seconds from its arrival until the engine took it, a load it waited for included,
    double prefill_seconds = 0.0;                             // from there to the first token of the reply,
    double output_seconds = 0.0;                              // and from the first token to the last one. A request without a reply has none of the two
    double at_once = 1.0;                                     // requests that the engine worked on while it did on this one, itself included, on the average
    std::string end;                                          // "done" | "tool" | "length" | "context" | "cancelled" | "gone" | "failed" | "refused"
    bool test = false;                                        // the page's own question, the benchmark: counted apart, in no sum and in no speed
};

struct StatisticsOptions {
    std::string dir;                                          // made with the first thing that is written
    double write_after = 300.0;                               // seconds between the first figure that is not on the drive and its writing
    std::function<double()> now;                              // the clock, seconds since 1970; empty: the computer's
};

// What somebody wants to know. Days are those of the clock on the wall.
struct StatisticsQuestion {
    enum class Range { Days, All } range = Range::Days;
    int days = 7;                                             // so many, today included
    std::string from, to;                                     // "YYYY-MM-DD": in place of `range`, both included; one of them may be empty
    enum class Step { Fit, Hour, Day, Week, Month } step = Step::Fit;                         // of the series; Fit: what suits the range
    int week_begins = 1;                                      // 0: Sunday, 1: Monday, 6: Saturday
    enum class Split { No, Client, Model } split = Split::No;                                  // each step also by client or by model
    std::string model, client, api;                           // only these; empty: all. `model`: "qwen4-35b" or "qwen4-35b/BFuzed6.59"; `client`: its shown name, "-" for those that do not say one
};

class Statistics {
public:
    Statistics(Timers& timers, StatisticsOptions opt);
    ~Statistics();                                            // writes what is in memory
    Statistics(const Statistics&) = delete;
    Statistics& operator=(const Statistics&) = delete;

    void set_on(bool on);                                     // off: nothing new is taken; what is there stays until it is cleared
    bool on() const;

    // ---- what happens: quick, never touches the drive ----
    void add(const FinishedRequest& r);
    void loaded(const std::string& model, double seconds);    // it is ready, and that took so long
    void load_failed(const std::string& model);
    struct Setup { int64_t context = 0; int parallel = 0; uint64_t vram = 0, ram = 0; std::vector<ReportSetting> settings; };               // how a level runs: bytes that it took, settings that are not Auto
    static Setup setup_of(const Json& report);                // what an engine says when it is ready ("loaded", "memory"); without the settings
    void runs(const std::string& model, const Setup& s);      // behind loaded()
    void unloaded();                                          // whatever the reason; what is in memory is written now
    // Something that may have changed the speed: ("kv", "int8", "KV cache type INT8", model). It stands in the series at its time, with the words for the user. The same value again is no news, and the first one
    // there ever was is none either. That another level of a model was loaded is marked by loaded().
    void mark(const std::string& what, const std::string& value, const std::string& text, const std::string& model = {});

    void write();                                             // to the drive now, on this thread: before an update, a backup, the end

    // ---- what somebody asks ----
    std::string json(const StatisticsQuestion& q) const;      // what GET /v1/statistics answers
    std::string csv(const StatisticsQuestion& q) const;       // a line for each step, model, client and API
    struct Today { uint64_t requests = 0, refused = 0, prompt = 0, output = 0; };
    Today today() const;                                      // for those who ask often: it reads a file once a day
    ReportDay report(const std::string& day) const;           // "YYYY-MM-DD": what a report of a user's own will tells of it, but for what was said in the log. No levels: nothing ran. Reads a file
    double speed(const std::string& model) const;             // tokens a second that a reply of this level usually has here, by those of the last 30 days; 0: there was none. Reads files once a day, too

    // ---- names of clients ----
    // A client can be given a name of the user's; two with the same name are one from then on, in the past as well. An empty name gives its own back. `client`: a shown name.
    bool rename(const std::string& client, const std::string& name, std::string& err);
    std::string shown(const std::string& client) const;       // under which name one that calls itself so is shown

    // ---- clearing ----
    // The days from..to (both included; empty: from the beginning, to the end). What was cleared can be brought back for a while.
    bool clear(const std::string& from, const std::string& to, uint64_t& requests, std::string& err);
    bool undo_clear(std::string& err);

    // ---- as a whole, for a backup ----
    Json give() const;                                        // all sums and names; Null: there is nothing
    bool take(const Json& data, std::string& err);            // in place of what is there; Null: nothing is there any more
    struct Holds { uint64_t requests = 0; std::string first, last; };
    static Holds holds(const Json& data);                     // what give() gave, in short

private:
    struct Impl;
    std::shared_ptr<Impl> p_;
};

// "range=30d&by=day&client=Open%20WebUI", as the address of a request has it. False with `err`: a word it does not know.
bool read_question(std::string_view query, StatisticsQuestion& q, std::string& err);

// The name under which a client is counted: the title that it sends for that purpose (X-Title, X-OpenRouter-Title), else the name in its User-Agent (client_name). Readable, of 40 characters at the most, without
// a version.
std::string counted_client(const std::string& title, const std::string& user_agent);

}  // namespace bfuzed
