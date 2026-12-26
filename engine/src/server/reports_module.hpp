#pragma once
// Reports of a user's own will (server/reports.hpp) as a part of the server: the topic "reports", what the page asks and orders, and the sending.
//
// While the setting is "off" there is not one connection, but for an error that somebody sends by hand. By itself something goes only while no request runs and no model loads, and not in the first ten minutes. It is
// made and sent on a thread of its own, and nobody waits for it, a server that ends included. At rest there is one timer, for the next day, and none while the setting is "off".
#include <functional>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

#include "server/backup.hpp"
#include "server/board.hpp"
#include "server/reports.hpp"
#include "server/reports_make.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class ReportsModule : public Module {
public:
    struct Options {
        std::string file, folder;                             // UserData/reports.json, UserData/reports
        double after_start = 600.0;                           // seconds before which nothing goes by itself; a rule, like the next one
        double quiet = 60.0;                                  // seconds without work before something goes
        double spread = 7200.0;                               // seconds behind midnight, at the most, in which a day is told: not all computers of a country in the same second
        std::function<double()> now;                          // these two: as in Reports::Options
        std::function<std::string()> number;
    };
    ReportsModule(Board& board, Timers& timers, Options opt);
    ~ReportsModule() override { stop(); }

    // ---- the texts, whole, as they go (server/reports_make.hpp). Set while the server is put together ----
    struct Head { std::string number, day; };                 // that stand in it: twelve hexadecimal digits, "YYYY-MM-DD"
    std::function<std::string(const Head&)> summary, log;     // of this day; empty: nothing ran on it
    std::function<MadeReport(const Head&, const std::string& error)> fault;                     // `error`: the name of its file; text empty: there is no such error any more
    std::function<std::string(const Head&, ReportKind)> example;                                // how one looks, as long as there is nothing to tell
    std::function<bool(const std::string& text, std::string& why)> good;                        // it has the form of a report; what has not does not go

    // ---- the way out ----
    using Post = std::function<ReportAnswer(const std::string& path, const std::string& body, bool packed, std::stop_token stop)>;                                      // it outlives this part
    Post post = post_report;
    std::function<bool()> seen_in_terminal = bfuzed::seen_in_terminal;                          // somebody can read what is said there

    // ---- the setting, and what others know ----
    std::function<std::string()> choice;                      // "off", "faults", "all"
    std::function<bool(const std::string&)> choose;           // sets it, as if the user had done it in the settings
    std::function<bool()> may_ask;                            // a model has run here, so the question does not stand in the way of the first start
    std::function<std::vector<Reports::Error>()> errors;      // the error files that there are
    std::function<void()> told;                               // sent() may have another answer

    // ---- what others tell, at any time ----
    void chosen();                                            // the setting may be another one now
    void error_written();                                     // there is a new error file
    void ready();                                             // a model is ready. Behind the first one of a run the terminal invites to the reports, in one line, when it is time to ask, somebody can see it, and no page was open that asks instead
    void working(bool on);                                    // a request runs or waits, or a model loads
    void loaded();                                            // a model was loaded: may_ask() can have another answer

    std::string sent(const std::string& error) const { return reports_.sent_for(error); }       // "r13": this error has gone; empty: it has not
    BackupPart& backup() { return part_; }                    // "Do not ask again". The choice itself is a setting; the numbers and the copies belong to this computer

    std::vector<Route> routes() override;                     // /v1/reports/answer, /preview, /send, /delete, /<id>
    void start() override;
    void stop() override;

private:
    struct Shared;                                            // what the sending thread may still touch when this part has gone
    class Part : public BackupPart {
    public:
        explicit Part(ReportsModule& m) : m_(m) {}
        std::string key() const override { return "reports"; }
        std::string title() const override { return "Reports"; }
        int version() const override { return 1; }
        Json give() const override;
        Fit fit(const Json& data, int version) const override;
        bool take(const Json& data, int version, std::string& err) override;

    private:
        ReportsModule& m_;
    };

    std::string chosen_now() const { return choice ? choice() : "off"; }
    std::vector<Reports::Error> errors_now() const { return errors ? errors() : std::vector<Reports::Error>(); }
    void invite();
    void later(std::function<void()> f);                      // on the thread of the timers, where nobody holds a lock that a hook might want
    void put();                                               // the topic
    void look();                                              // whether something is to go, and when: sets the timer
    void go();                                                // hands what is due to a thread that sends it
    void send_all(const std::shared_ptr<Shared>& s, bool fresh_start);                          // that thread
    MadeReport make(ReportKind kind, const Head& head, const std::string& error) const;
    void record(const std::string& id, SentReport::State state);

    void answer(Asked& a);
    void preview(Asked& a);
    void send(Asked& a);
    void take_back(Asked& a);

    Board& board_;
    Timers& timers_;
    const Options opt_;
    Reports reports_;
    Part part_{*this};
    std::shared_ptr<Shared> s_;
};

}  // namespace bfuzed
