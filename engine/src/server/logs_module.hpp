#pragma once
// The log and the errors as a part of the server: older lines and earlier runs, the topic "errors", and that the files do not grow for ever. (The lines as they come are the topic "log", log_topic.hpp.)
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "server/board.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"
#include "util/run_log.hpp"

namespace bfuzed {
class LogsModule : public Module {
public:
    struct Rules {
        bool keep = true;                                     // every run of the server has its file
        int days = 30;                                        // files of runs that are older go, and the oldest ones
        uint64_t bytes = uint64_t(200) << 20;                 // when all together are larger
        int error_days = 90;
    };
    LogsModule(Board& board, Timers& timers, const std::string& folder);                         // UserData/logs
    void set_rules(const Rules& r);

    // While the server is put together: what stands in the file of an error, besides what happened.
    std::function<std::vector<std::string>()> running;        // the requests, in a few words: "Open WebUI: generating, 812 tokens"
    std::function<std::vector<std::string>()> custom;         // what was set by hand: "Context length 64K"
    std::function<std::string(const std::string& name)> level_of;                                // "Qwen 4 35B BFuzed6.59" -> "qwen4-35b/BFuzed6.59"; empty: there is none of that name
    std::function<bool(const std::string& file)> of_the_page;                                    // whether the program has brought this file of its page ("places/api/view.js"); the user may have put others beside them
    void levels_changed() { const std::lock_guard<std::mutex> one(look_mu_); put(); }
    std::function<std::string(const std::string& name)> report;                                  // the id of the report by which this error was sent; empty: it was not
    void reports_changed() { levels_changed(); }
    std::function<void()> written;                            // there is a new error file; on the thread of the timers
    std::vector<runlog::File> errors() const { const std::lock_guard<std::mutex> lock(mu_); return errors_; }                                           // the newest first
    // An engine has ended by itself, or a model did not load: writes the file and gives its name (Keeper::Options::fault).
    std::string fault(const std::string& model, bool loading, const std::string& message) { return write(model, message, loading ? "Model did not load" : "The engine stopped unexpectedly"); }
    std::string request_failed(const std::string& model, const std::string& message) { return write(model, message, "Request failed"); }                 // one alone; the engine goes on
    // Something else of the program has failed. `title`: one that way_out() knows (server/logs_read.hpp); `detail`: what the system or somebody else said about it.
    std::string failed(const std::string& title, const std::string& message, const std::string& detail = {}, const std::string& model = {});

    std::vector<Route> routes() override;                     // /v1/logs, /files, /file, /record, /delete, /seen; /v1/errors/<name>, /page
    void start() override;
    void stop() override;

private:
    std::string write(const std::string& model, std::string message, const char* else_title);                                                            // else_title: when the message says nothing special
    void look();                                              // at the errors there are; puts the topic
    void put();                                               // the topic; look_mu_ is held
    std::string id_of(const std::string& model) const { return level_of && !model.empty() ? level_of(model) : std::string(); }
    void tidy();
    void answer_lines(Asked& a) const;
    void answer_error(Asked& a) const;
    void answer_page(Asked& a);                               // the page tells that it could not draw one of its places
    void save_seen();                                         // mu_ is held

    Board& board_;
    Timers& timers_;
    const std::string folder_;
    std::mutex look_mu_;                                      // one look after the other, so that the newest is put last
    mutable std::mutex mu_;
    Rules rules_;
    std::vector<runlog::File> errors_;                        // the newest first
    double seen_ = 0.0, last_ = 0.0;                          // until when somebody has looked at the errors; when the last one was, also when its file has gone
    bool on_ = false;
};

}  // namespace bfuzed
