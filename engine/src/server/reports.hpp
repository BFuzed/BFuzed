#pragma once
// Reports that a user sends of his own will, so that BFuzed becomes better: what he has answered, what has gone and what waits, and the rules. The texts are made elsewhere (server/reports_text.hpp), and sent by
// server/reports_module.hpp; this is the memory of it, UserData/reports.json, and a copy of every text that went, UserData/reports.
//
//   A yes holds until it is taken back, and counts for what comes after it: errors from that moment on, days from that day on. "Not now" is asked again after 7 days the first time and then every 30, "Do not ask again" never.
//   The number in a report is there to count one computer once, and to delete on request. It comes from the random source of the system and from nothing else, it is another one every month, and it is made when the
//   first report of a month really goes. The numbers of the last 13 months are kept here, so that everything that was sent can be deleted.
//   Of each finished day there is one summary, of the last seven at the most; of errors five a day at the most, and the same one once a day. An error that somebody sends by hand goes in any case.
//   When one does not get through nothing goes any more before the next start or a day later, whichever comes first; and nothing waits for ever: after a week it has had its day.
//
// All of this goes by the clock on the wall, whose days are the user's. Any thread may call.
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "util/json_out.hpp"

namespace bfuzed {
enum class ReportKind { Summary, Log, Fault };
const char* word(ReportKind k);                               // "summary", "log", "fault"

struct SentReport {
    enum State { Waiting, Sent, Failed, Deleted } state = Waiting;                             // Failed: it was refused, or did not get through for a week
    std::string id;                                           // "r12"
    std::string day;                                          // "YYYY-MM-DD": the one it tells of
    ReportKind kind = ReportKind::Summary;
    size_t bytes = 0;                                         // of the text
    std::string error;                                        // Fault: the name of the error's file
    std::string number;                                       // that stands in it
    double made = 0.0;                                        // seconds since 1970
    bool by_hand = false;                                     // somebody has sent it himself: it goes also while the setting is off
};

class Reports {
public:
    struct Options {
        std::string file;                                     // UserData/reports.json
        std::string folder;                                   // UserData/reports: the copies
        std::function<double()> now;                          // seconds since 1970; empty: the computer's clock
        std::function<std::string()> number;                  // twelve hexadecimal digits; empty: from the system's random source
    };
    explicit Reports(Options opt);
    void read(std::string& note);                             // note: a sentence for the user when the file is damaged

    // ---- what the user has said. `choice`: the setting: "off", "faults", "all" ----
    enum class Answer { Yes, Later, Never };
    void answered(Answer a);
    bool never() const;
    void set_never(bool on);                                  // of a backup
    bool ask(const std::string& choice) const;                // it is off, he has not said "never", and nobody has asked him for 7 days, or for 30 when he has said "Not now" more than once
    // The setting is this one now: a yes counts from here on. Without one nothing waits any more but what was sent by hand; and who has turned it off himself has decided: he is not asked again.
    void chosen(const std::string& choice);
    bool seen() const;                                        // somebody has been shown what a report about an error holds
    void shown();

    // ---- what is to go by itself ----
    struct Error { std::string id; double time = 0.0; };      // the name of its file; seconds since 1970
    struct Due { ReportKind kind = ReportKind::Summary; std::string day, error; std::string id; };                             // id: this one again, as it is in its copy; empty: it has to be made
    // What may go now, in the order in which it goes. `errors`: those that there are; `fresh_start`: the first time since the program was started, so what waits may be tried again.
    std::vector<Due> due(const std::string& choice, const std::vector<Error>& errors, bool fresh_start) const;
    void nothing(ReportKind kind, const std::string& day, const std::string& error);                                            // there is nothing to tell, or enough was told: it is done
    bool enough(const std::string& about) const;              // of errors for today, or this one went today already. `about`: what makes two errors the same
    double until_tomorrow() const;                            // seconds
    double until_again() const;                               // seconds until something may go again, because one did not get through; < 0: at any time

    // ---- a report on its way ----
    std::string number();                                     // of this month. It is not kept before a report goes with it: until then it is only the one that would be used
    std::string today() const;
    // It is about to go: the copy is written, the number kept. Its id; empty with `err`, a sentence: it cannot be kept, so it does not go.
    std::string begin(ReportKind kind, const std::string& day, const std::string& error, const std::string& about, const std::string& number, const std::string& text, bool by_hand, std::string& err);
    void failed();                                            // it did not get through this time
    void ended(const std::string& id, SentReport::State state);
    std::optional<SentReport> find(const std::string& id) const;
    std::string sent_for(const std::string& error) const;     // the id of the report about this error, when it has got through; empty: none
    std::string waiting_for(const std::string& error) const;  // and when it has not yet
    bool copy(const std::string& id, std::string& text) const;                                                                  // as it went
    std::string place(const std::string& id) const;           // the file of that copy; empty: there is no such report

    // ---- taking it back ----
    std::vector<std::string> numbers() const;                 // of the last 13 months
    void deleted();                                           // the receiver has none of it any more: the numbers and the copies here go as well, the list stays and says so

    // The topic. `trouble`: a sentence, empty: none.
    std::string json(const std::string& choice, bool may_ask, const std::string& trouble) const;

private:
    struct Number { std::string month, value; };
    void save();                                              // the lock is held, by all of these
    void tidy();
    void done(ReportKind kind, const std::string& day, const std::string& error);
    std::string path_of(const SentReport& r) const;
    SentReport* at(const std::string& id);
    bool goes(const SentReport& r, const std::string& choice) const;                                                            // it waits, and may still go
    double now() const;

    const Options opt_;
    mutable std::mutex mu_;
    double asked_ = 0.0;                                      // when he said "Not now", seconds since 1970; 0: never
    int later_ = 0;                                           // and how often until now
    bool never_ = false, seen_ = false;
    std::string choice_ = "off";                              // as chosen() has heard it last
    double since_ = 0.0, all_since_ = 0.0;                    // when the yes was given: to errors, and to the days
    Number candidate_;                                        // the number that would be used, as long as none was used this month
    std::vector<Number> numbers_;                             // the newest first
    std::vector<std::string> days_;                           // whose summary is done
    std::vector<std::string> errors_;                         // that are done: sent, or not worth it
    std::string faults_day_;                                  // of the one below
    std::map<std::string, int> abouts_;                       // what went by itself on that day
    std::vector<SentReport> sent_;                            // the newest first, 200 at the most
    std::string last_;                                        // the day on which something got through,
    double failed_ = 0.0;                                     // and when one did not; 0: the last one did
    long long last_id_ = 0;
};

}  // namespace bfuzed
