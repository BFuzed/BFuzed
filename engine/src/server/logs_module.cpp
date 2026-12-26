#include "server/logs_module.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <iterator>
#include <regex>

#include "server/log_topic.hpp"
#include "server/logs_read.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMostErrors = 200;                           // files
constexpr size_t kErrorLines = 60;                            // of the log, that the page shows of an error
constexpr uint64_t kLargestRun = uint64_t(50) << 20;          // bytes; then the run goes on in a new file
constexpr size_t kMostLines = 5000;                           // in one answer
constexpr double kSamePage = 86400.0;                         // seconds: a place of the page that fails again is no other error
constexpr size_t kPageCalls = 20;
constexpr const char* kPageError = "Page error";

std::string seen_file(const std::string& folder) { return folder + "/seen.json"; }

std::string errors_folder() {                                 // as this system writes it
    const std::string logs = runlog::folder();
#ifdef _WIN32
    return logs + "\\errors";
#else
    return logs + "/errors";
#endif
}

uint64_t number(const std::string& s) { return s.empty() || s.find_first_not_of("0123456789") != std::string::npos ? 0 : std::strtoull(s.c_str(), nullptr, 10); }

std::string joined(const std::vector<std::string>& lines) {
    std::string all;
    for (const std::string& l : lines) all += (all.empty() ? "" : "\n") + l;
    return all;
}

}  // namespace

LogsModule::LogsModule(Board& board, Timers& timers, const std::string& folder) : board_(board), timers_(timers), folder_(folder) { runlog::set_folder(folder); }

void LogsModule::start() {
    std::string note;
    const Json j = read_own_json(seen_file(folder_), note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto time = [&j](const char* name) { const Json* v = j.get(name); return v && v->type == Json::Num ? std::strtod(v->s.c_str(), nullptr) : 0.0; };
        seen_ = time("seen");
        last_ = time("last");
        on_ = true;
    }
    runlog::set_largest(kLargestRun);
    set_rules(rules_);
    fault::on_written([this](const std::string&) { timers_.after(0.0, [this] { look(), tidy(), written ? written() : void(); }); });
    look();
}

void LogsModule::stop() {
    fault::on_written({});
    const std::lock_guard<std::mutex> lock(mu_);
    on_ = false;
}

void LogsModule::set_rules(const Rules& r) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        rules_ = r;
        if (!on_) return;
    }
    std::string err;
    if (r.keep ? !runlog::recording() && !runlog::record("server", err) : false) console::warn("%s\n", console::reason(err));
    if (!r.keep && runlog::recording()) runlog::stop_recording();
    tidy();
}

// ---------------------------------------------------------------------------------------------------------------- what went wrong

std::string LogsModule::write(const std::string& model, std::string message, const char* else_title) {
    if (message.size() > 1 && message[1] >= 'a' && message[1] <= 'z') message[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(message[0])));
    const std::string title = fault::title_of(message);
    return failed(title == "Engine error" ? else_title : title, message, {}, model);
}

std::string LogsModule::failed(const std::string& title, const std::string& message, const std::string& detail, const std::string& model) {
    fault::Fault f;
    f.title = title;
    f.message = message;
    f.model = model;
    f.more = detail;
    if (running) f.requests = joined(running());
    if (custom) f.settings = joined(custom());
    return fault::write(f);
}

void LogsModule::look() {
    const std::lock_guard<std::mutex> one(look_mu_);
    std::vector<runlog::File> now = runlog::files(runlog::Kind::Errors);
    if (now.size() > kMostErrors) now.resize(kMostErrors);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const runlog::File& f : now) last_ = std::max(last_, begun(f.name.substr(std::min(f.name.find('_') + 1, f.name.size()))));
        errors_ = std::move(now);
    }
    put();
}

void LogsModule::put() {
    std::vector<runlog::File> errors;
    double last, seen;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!on_) return;
        errors = errors_, last = last_, seen = seen_;
    }
    JsonObject files;
    int fresh = 0, order = 0;
    for (const runlog::File& f : errors) {
        const bool is_new = f.time > seen;
        fresh += is_new;
        const std::string id = id_of(f.model);
        files(f.name, JsonObject()("id", text_or_null(f.number ? std::to_string(f.number) : ""))("order", order++)("title", f.title)("time", f.time)("message", f.message)("model", text_or_null(id.empty() ? f.model : id))("bytes", f.bytes)("new", is_new)("sent", text_or_null(report ? report(f.name) : "")));
    }
    board_.put("errors", JsonObject()("new", fresh)("last", last > 0.0 ? std::optional<double>(last) : std::nullopt)("folder", errors_folder())("files", files).str());
}

void LogsModule::save_seen() {
    std::string err;
    if (!write_whole(seen_file(folder_), JsonObject()("version", 1)("seen", seen_)("last", last_).str() + "\n", err)) console::warn("%s\n", console::reason(err));
}

// ---------------------------------------------------------------------------------------------------------------- not for ever

void LogsModule::tidy() {
    Rules r;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        r = rules_;
    }
    const double now = wall_now();
    std::vector<std::string> old;
    uint64_t all = 0;
    for (const runlog::File& f : runlog::files(runlog::Kind::Runs)) {                            // the newest first
        all += f.bytes;
        if (!f.recording && (now - f.time > r.days * 86400.0 || all > r.bytes)) old.push_back(f.name);
    }
    runlog::remove(runlog::Kind::Runs, old);
    old.clear();
    size_t n = 0;
    for (const runlog::File& f : runlog::files(runlog::Kind::Errors))
        if (++n > kMostErrors || now - f.time > r.error_days * 86400.0) old.push_back(f.name);
    if (runlog::remove(runlog::Kind::Errors, old) > 0) look();
}

// ---------------------------------------------------------------------------------------------------------------- answers

void LogsModule::answer_lines(Asked& a) const {
    const uint64_t before = number(a.param("before")), after = number(a.param("after"));
    const std::string run = a.param("run"), asked = a.param("limit");
    const size_t limit = asked.empty() ? 500 : std::clamp<size_t>(static_cast<size_t>(number(asked)), 1, kMostLines);
    std::vector<runlog::Line> lines;
    uint64_t first = 1;
    if (!run.empty()) {
        std::string text, err;
        if (!runlog::read(runlog::Kind::Runs, run, 0, text, err)) return a.refuse(404, "not_found", err, "run");
        lines = read_run(text, before, limit).lines;
    } else if (after > 0) {
        lines = runlog::after(after, runlog::kKept);
        if (lines.size() > limit) lines.resize(limit);
    } else {
        // those in front of `before`, as far back as they are in memory; what is older stands in the file
        lines = runlog::after(before > limit + 1 ? before - limit - 1 : 0, before > 0 ? runlog::kKept : limit);
        if (before > 0) std::erase_if(lines, [before](const runlog::Line& l) { return l.n >= before; });
        if (lines.size() > limit) lines.erase(lines.begin(), lines.end() - static_cast<std::ptrdiff_t>(limit));
    }
    JsonArray list;
    for (const runlog::Line& l : lines) list(run.empty() ? Raw{to_json(l)} : Raw{JsonObject()("n", l.n)("time", l.time)("level", console::level_name(l.level))("from", nullptr)("text", l.text).str()});
    a.reply(JsonObject()("lines", list)("first", first));
}

void LogsModule::answer_error(Asked& a) const {
    std::string text, err;
    ErrorFile f;
    const std::string name = fault::find(a.rest);
    if (!runlog::read(runlog::Kind::Errors, name.empty() ? a.rest : name, 0, text, err) || !read_error(text, f)) return a.refuse(404, "not_found", err.empty() ? "This is no error file." : err);
    const std::string id = id_of(f.model);
    const WayOut way = way_out(f, id);
    JsonArray lines;
    for (size_t i = f.lines.size() > kErrorLines ? f.lines.size() - kErrorLines : 0; i < f.lines.size(); ++i)
        lines(JsonObject()("time", f.lines[i].time)("level", console::level_name(f.lines[i].level))("from", nullptr)("text", f.lines[i].text));
    a.reply(JsonObject()("name", name)("id", text_or_null(runlog::error_number(name) ? std::to_string(runlog::error_number(name)) : ""))("time", f.time)("title", f.title)("model", text_or_null(id.empty() ? f.model : id))("message", f.message)("advice", text_or_null(way.advice))("keys", to_json(way.keys))("times", f.times)("requests", f.requests)(
        "settings", f.settings)("lines", lines)("report", for_a_report(text)));
}

// By strict forms: the kind of the error and where in the files of the page it was. What the browser says besides may quote what stood there, so it is neither asked for nor taken. A page can be edited, and files can
// be added to it: a name that the program has not brought stands in quotes, and what is not ours stands so in every sentence (util/clean_text.hpp).
void LogsModule::answer_page(Asked& a) {
    static const std::regex kPlace("([a-z0-9_-]{1,40}(?:/[a-z0-9_-]{1,40}){0,4}\\.js):([0-9]{1,6})");
    static constexpr const char* kKinds[] = {"TypeError", "RangeError", "ReferenceError", "SyntaxError", "URIError", "EvalError", "AggregateError", "InternalError", "InvalidStateError", "InvalidCharacterError", "InvalidAccessError",
                                             "HierarchyRequestError", "NotFoundError", "NotSupportedError", "NotAllowedError", "QuotaExceededError", "SecurityError", "DataCloneError"};
    const std::string said = a.text("kind"), kind = std::find(std::begin(kKinds), std::end(kKinds), said) == std::end(kKinds) ? "Error" : said;
    struct Call { std::string file, line; bool ours; };
    std::vector<Call> calls;
    for (const std::string& place : a.list("places")) {
        std::smatch m;
        if (calls.size() == kPageCalls || !std::regex_match(place, m, kPlace)) return a.refuse(400, "invalid_value", "\"places\" are lines of the page's own files, the innermost first: \"places/api/view.js:12\".", "places");
        calls.push_back({m[1], m[2], of_the_page && of_the_page(m[1])});
    }
    if (calls.empty()) return a.refuse(400, "invalid_value", "\"places\" is missing.", "places");
    const Call& first = calls[0];
    const std::string message = "The interface could not show one of its places: " + kind + " in " + (first.ours ? first.file : "'" + first.file + "'") + ", line " + first.line + ".";
    std::string file;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const runlog::File& f : errors_)
            if (f.title == kPageError && f.message == message && wall_now() - f.time < kSamePage && file.empty()) file = f.name;
    }
    if (file.empty()) {
        for (const Call& c : calls) console::detail("  %s, line %s\n", c.ours ? console::ours(c.file) : c.file.c_str(), console::ours(c.line));
        file = failed(kPageError, message);
    }
    a.reply(JsonObject()("error", text_or_null(file)));
}

std::vector<Route> LogsModule::routes() {
    const auto kind = [](Asked& a, const std::string& word, runlog::Kind& k) {
        if (word == "runs" || word == "errors") { k = word == "runs" ? runlog::Kind::Runs : runlog::Kind::Errors; return true; }
        a.refuse(400, "invalid_value", "\"kind\" is runs or errors.", "kind");
        return false;
    };
    return {
        {"GET", "/v1/logs", Right::Manage, [this](Asked& a) { answer_lines(a); }},
        {"GET", "/v1/logs/files", Right::Manage, [this](Asked& a) {
            tidy();
            JsonArray runs;
            for (const runlog::File& f : runlog::files(runlog::Kind::Runs)) {
                const double began = begun(f.name);
                runs(JsonObject()("name", f.name)("began", began > 0.0 ? std::optional<double>(began) : std::nullopt)("ended", f.recording ? std::nullopt : std::optional<double>(f.time))("bytes", f.bytes)("recording", f.recording));
            }
            a.reply(JsonObject()("folder", runlog::folder())("runs", runs));
        }},
        {"GET", "/v1/logs/file", Right::Manage, [kind](Asked& a) {
            runlog::Kind k;
            if (!kind(a, a.param("kind"), k)) return;
            std::string text, err;
            const std::string name = a.param("name");
            if (!runlog::read(k, name, number(a.param("tail")), text, err)) return a.refuse(404, "not_found", err, "name");
            a.send(200, "text/plain; charset=utf-8", text, a.param("download").empty() ? "" : "Content-Disposition: attachment; filename=\"" + name + "\"\r\n");
        }},
        {"POST", "/v1/logs/record", Right::Manage, [](Asked& a) {
            std::string err;
            if (!a.flag("on", true)) runlog::stop_recording();
            else if (!runlog::record("server", err)) return a.refuse(500, "cannot_save", err);
            a.reply(JsonObject()("recording", runlog::recording())("file", text_or_null(runlog::file())));
        }},
        {"POST", "/v1/logs/delete", Right::Manage, [this, kind](Asked& a) {
            runlog::Kind k;
            if (!kind(a, a.text("kind"), k)) return;
            const int gone = runlog::remove(k, a.list("names"));
            if (k == runlog::Kind::Errors) look();
            a.reply(JsonObject()("deleted", gone));
        }},
        {"POST", "/v1/logs/seen", Right::Manage, [this](Asked& a) {
            {
                const std::lock_guard<std::mutex> lock(mu_);
                seen_ = std::ceil(wall_now() * 1000.0) / 1000.0;                                              // as exactly as it is saved, and not before the last error
                save_seen();
            }
            look();
            a.reply("{}");
        }},
        {"GET", "/v1/errors/*", Right::Manage, [this](Asked& a) { answer_error(a); }},
        {"POST", "/v1/errors/page", Right::Manage, [this](Asked& a) { answer_page(a); }}};
}

}  // namespace bfuzed
