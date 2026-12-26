#include "server/reports_module.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <thread>
#include <utility>

#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/run_log.hpp"

namespace bfuzed {
namespace {
constexpr size_t kShown = 8;                                  // texts that are kept as they were shown
constexpr double kBehindReady = 0.3;                          // seconds: the line that says a model is ready comes from another thread, and first

using Outcome = ReportOutcome;

// One report to the receiver, on whatever thread. It touches nothing but its arguments.
Outcome hand_over(const ReportsModule::Post& post, const std::string& text, std::stop_token stop) {
    return outcome_of(post ? post("/v1/report", text, true, std::move(stop)) : ReportAnswer());
}

double by_chance() {                                          // 0 to 1
    std::random_device rd;
    return static_cast<double>(rd()) / static_cast<double>(std::random_device::max());
}

const char* word(SentReport::State s) { return s == SentReport::Sent ? "sent" : s == SentReport::Waiting ? "waiting" : s == SentReport::Failed ? "failed" : "deleted"; }

// The name of an error's file, also when only its number was said: "12".
std::string error_named(const std::string& what) {
    if (what.empty() || what.size() > 9 || what.find_first_not_of("0123456789") != std::string::npos) return what;
    return runlog::error_with(static_cast<uint32_t>(std::stoul(what)));
}

}  // namespace

struct ReportsModule::Shared {
    std::atomic<bool> over{false};
    std::stop_source stop;                                    // whoever waits for the receiver does not any more
    std::shared_mutex use;                                    // whoever shares it and finds `over` false may use the module. The sending thread lets go of it while it waits for the receiver
    std::mutex mu;                                            // of all that follows; never held for longer than a moment
    std::atomic<bool> busy{false};                            // a request runs, or a model loads
    double idle = 0.0, begun = 0.0;                           // rule clock: since when nothing does; when the server started
    bool started = false, fresh = true;                       // fresh: nothing was sent since the start, so what waits may be tried again
    bool sending = false, due = false;                        // due: something is to go, as soon as there is no work
    bool thread = false;                                      // the one that sends is there; with `gone`, for the end
    std::condition_variable gone;
    bool asks = false;                                        // may_ask() has said yes
    bool invited = false;                                     // the first model of this run was ready
    bool page = false;                                        // somebody has opened the page in this run: it asks there, and once is enough
    std::mutex putting;                                       // the topic is made and put by one thread at a time: an older picture never comes behind a newer one
    const double share = by_chance();                         // of Options::spread
    Timers::Id timer = 0;
    std::string trouble;
    struct Shown { std::string error, day, number; MadeReport made; };
    std::vector<Shown> shown;                                 // the newest last: what was shown is what goes

    // f() while the module is there; false: it has gone.
    template <class F> bool with(F&& f) {
        const std::shared_lock<std::shared_mutex> lock(use);
        if (over) return false;
        f();
        return true;
    }
};

ReportsModule::ReportsModule(Board& board, Timers& timers, Options opt)
    : board_(board), timers_(timers), opt_(std::move(opt)), reports_({opt_.file, opt_.folder, opt_.now, opt_.number}), s_(std::make_shared<Shared>()) {
    board_.on_wanted("reports", [this](const std::string&, bool wanted) {                                    // whether he is to be asked depends on the day
        if (!wanted) return;
        {
            const std::lock_guard<std::mutex> lock(s_->mu);
            s_->page = true;
        }
        later([this] { put(); });
    });
}

void ReportsModule::start() {
    std::string note;
    reports_.read(note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->begun = s_->idle = rule_now();
        s_->started = true;
    }
    reports_.chosen(chosen_now());
    put();
    later([this] { look(); });
}

void ReportsModule::stop() {
    s_->stop.request_stop();
    {
        const std::unique_lock<std::shared_mutex> use(s_->use);                                              // (a text that is being made just now is waited for, the receiver is not)
        s_->over = true;
    }
    std::unique_lock<std::mutex> lock(s_->mu);
    timers_.cancel(s_->timer);
    s_->gone.wait_for(lock, std::chrono::milliseconds(500), [this] { return !s_->thread; });                 // it has let go of the receiver at once: nothing of it runs while the program goes away
}

void ReportsModule::later(std::function<void()> f) {
    timers_.after(0.0, [s = s_, f = std::move(f)] { s->with(f); });
}

void ReportsModule::put() {
    const std::lock_guard<std::mutex> one(s_->putting);
    const bool asks = !may_ask || may_ask();
    std::string trouble;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->asks = asks, trouble = s_->trouble;
    }
    board_.put("reports", reports_.json(chosen_now(), asks, trouble));
}

// ---------------------------------------------------------------------------------------------------------------------
// What others tell
// ---------------------------------------------------------------------------------------------------------------------

void ReportsModule::chosen() {
    later([this] {
        reports_.chosen(chosen_now());
        put();
        look();
    });
}

void ReportsModule::ready() {
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (std::exchange(s_->invited, true)) return;
    }
    timers_.after(kBehindReady, [s = s_, this] { s->with([this] { invite(); }); });
}

void ReportsModule::invite() {
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (s_->page) return;
    }
    if (!seen_in_terminal() || (may_ask && !may_ask()) || !reports_.ask(chosen_now())) return;
    reports_.answered(Reports::Answer::Later);                // it was asked, so the page does not
    put();
    std::string all = report_command();                       // (with the folder, when this server has one of its own)
    console::hint("optional: help improve BFuzed with anonymous speed and error reports: " + all.replace(all.find("report #"), 8, "--reports all"));
}

void ReportsModule::error_written() {
    later([this] { if (chosen_now() != "off") look(); });
}

void ReportsModule::working(bool on) {
    if (s_->busy.exchange(on) == on || on) return;
    bool due;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->idle = rule_now(), due = s_->due;
    }
    if (due) later([this] { look(); });
}

void ReportsModule::loaded() {
    bool asks;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        asks = s_->asks;
    }
    if (!asks) later([this] { put(); });
}

// ---------------------------------------------------------------------------------------------------------------------
// By itself
// ---------------------------------------------------------------------------------------------------------------------

void ReportsModule::look() {
    const std::string c = chosen_now();
    bool fresh;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (!s_->started) return;
        fresh = s_->fresh;
    }
    const bool due = !reports_.due(c, errors_now(), fresh).empty();
    const double again = reports_.until_again();
    double next = c == "all" ? reports_.until_tomorrow() + s_->share * opt_.spread : -1.0;
    if (again >= 0.0 && (next < 0.0 || again < next)) next = again + 1.0;

    const std::lock_guard<std::mutex> lock(s_->mu);
    timers_.cancel(s_->timer);
    s_->due = due;
    if (due) {
        if (s_->busy || s_->sending) return;                  // working(false), or the end of the sending, looks again
        const double now = rule_now();
        next = std::max({0.0, rule_time(opt_.after_start) - (now - s_->begun), rule_time(opt_.quiet) - (now - s_->idle)});
    }
    if (next >= 0.0) s_->timer = timers_.after(next, [this, s = s_] { s->with([this] { go(); }); });
}

void ReportsModule::go() {
    bool fresh;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->timer = 0;
        if (s_->sending || s_->busy) { s_->due = true; return; }
        s_->sending = s_->thread = true;
        fresh = std::exchange(s_->fresh, false);
    }
    std::thread([this, s = s_, fresh] {
        send_all(s, fresh);
        const std::lock_guard<std::mutex> lock(s->mu);
        s->thread = false;
        s->gone.notify_all();
    }).detach();
}

void ReportsModule::record(const std::string& id, SentReport::State state) {
    if (state == SentReport::Waiting) reports_.failed();
    else reports_.ended(id, state);
    if (state == SentReport::Sent)
        if (const std::optional<SentReport> r = reports_.find(id)) console::detail("Report %s was sent: %s of %s, %s bytes.\n", console::ours(id), bfuzed::word(r->kind), console::ours(r->day), console::ours(console::grouped(static_cast<long long>(r->bytes))));
    if (told) told();
}

MadeReport ReportsModule::make(ReportKind kind, const Head& head, const std::string& error) const {
    MadeReport f;
    if (kind == ReportKind::Summary && summary) f.text = summary(head);
    if (kind == ReportKind::Log && log) f.text = log(head);
    if (kind == ReportKind::Fault && fault) f = fault(head, error);
    if (std::string why; !f.text.empty() && good && !good(f.text, why)) {
        console::detail("A report does not have its form and is not sent: %s\n", console::ours(why));
        f.text.clear();
    }
    return f;
}

// While it waits for the receiver it holds nothing of the module: that may go.
void ReportsModule::send_all(const std::shared_ptr<Shared>& s, bool fresh_start) {
    std::vector<Reports::Due> due;
    Post way;
    if (!s->with([&] { due = reports_.due(chosen_now(), errors_now(), fresh_start), way = post; })) return;
    std::optional<std::string> trouble;                       // of the last one that went; none did: it stays as it was
    bool stop = false;
    const auto one = [&](const Reports::Due& d) {             // whether the receiver wants the log of that day as well
        std::string id = d.id, text;
        const bool there = s->with([&] {
            if (!id.empty()) {
                if (!reports_.copy(id, text)) reports_.ended(id, SentReport::Failed);                       // its copy was deleted by hand
                return;
            }
            const Head head{reports_.number(), d.day};
            const MadeReport f = make(d.kind, head, d.error);
            if (f.text.empty() || (d.kind == ReportKind::Fault && reports_.enough(f.about))) return reports_.nothing(d.kind, d.day, d.error);
            std::string err;
            id = reports_.begin(d.kind, d.day, d.error, f.about, head.number, f.text, false, err);
            if (id.empty()) trouble = err, stop = true;
            else text = f.text;
        });
        if (!there) stop = true;
        if (stop || text.empty()) return false;
        const Outcome o = hand_over(way, text, s->stop.get_token());
        trouble = o.state == SentReport::Waiting ? "Reports do not get through. BFuzed tries again tomorrow." : o.trouble;
        stop = !s->with([&] { record(id, o.state), put(); }) || o.state == SentReport::Waiting;             // nobody there: the others would not get through either
        return o.wants_log;
    };
    for (const Reports::Due& d : due) {
        if (stop || s->busy) break;
        if (one(d) && d.kind == ReportKind::Summary && !stop && !s->busy) one({ReportKind::Log, d.day, "", ""});
    }
    s->with([&] {
        {
            const std::lock_guard<std::mutex> lock(s->mu);
            s->sending = false;
            if (trouble) s->trouble = *trouble;
        }
        put();
        look();
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// What the page asks and orders
// ---------------------------------------------------------------------------------------------------------------------

void ReportsModule::answer(Asked& a) {
    const std::string c = a.text("choice");
    if (c != "faults" && c != "all" && c != "later" && c != "never") return a.refuse(400, "invalid_value", "\"choice\" is faults, all, later or never.", "choice");
    if (c == "faults" || c == "all") {
        if (choose && !choose(c)) return a.refuse(500, "cannot_save", "The choice could not be saved.");
        reports_.chosen(c);
        reports_.answered(Reports::Answer::Yes);
    } else {
        reports_.answered(c == "never" ? Reports::Answer::Never : Reports::Answer::Later);
    }
    put();
    later([this] { look(); });
    a.reply(JsonObject()("choice", chosen_now()));
}

void ReportsModule::preview(Asked& a) {
    const std::string kind = a.param("kind").empty() ? "summary" : a.param("kind");
    Head head{reports_.number(), reports_.today()};
    MadeReport f;
    if (kind == "fault") {
        const std::string error = error_named(a.param("fault"));
        if (!a.param("fault").empty()) {
            if (const std::string day = error_day(error); !day.empty()) head.day = day;
            if (!reports_.copy(reports_.waiting_for(error), f.text)) f = make(ReportKind::Fault, head, error);                                                               // one that did not get through goes again as it is
            if (f.text.empty()) return a.refuse(404, "not_found", "There is no such error any more.", "fault");
            reports_.shown();
            {
                const std::lock_guard<std::mutex> lock(s_->mu);
                std::erase_if(s_->shown, [&](const Shared::Shown& x) { return x.error == error; });
                s_->shown.push_back({error, head.day, head.number, f});
                if (s_->shown.size() > kShown) s_->shown.erase(s_->shown.begin());
            }
            put();
        } else if (example) {
            f.text = example(head, ReportKind::Fault);
        }
    } else if (kind == "summary" || kind == "log") {
        const ReportKind k = kind == "log" ? ReportKind::Log : ReportKind::Summary;
        f = make(k, head, "");
        if (f.text.empty() && example) f.text = example(head, k);
    } else {
        return a.refuse(400, "invalid_value", "\"kind\" is summary, log or fault.", "kind");
    }
    if (f.text.empty()) return a.refuse(404, "nothing", "There is nothing to tell yet.");
    a.send(200, "text/plain; charset=utf-8", f.text, "Cache-Control: no-store\r\n");
}

void ReportsModule::send(Asked& a) {
    std::string id = a.text("id"), text;
    const std::string error = error_named(a.text("fault"));
    if (!error.empty()) {                                     // one that is on its way already, or has arrived, is not sent twice
        id = reports_.sent_for(error);
        if (id.empty()) id = reports_.waiting_for(error);
    }
    if (!id.empty()) {
        const std::optional<SentReport> r = reports_.find(id);
        if (!r) return a.refuse(404, "not_found", "There is no such report.", "id");
        if (r->state == SentReport::Sent) return a.reply(JsonObject()("id", id)("state", "sent")("copy", reports_.place(id)));
        if (!reports_.copy(id, text)) return a.refuse(404, "not_found", "This report was deleted.", "id");
    } else {
        if (!a.text("fault").empty() && error.empty()) return a.refuse(404, "not_found", "There is no such error any more.", "fault");
        if (error.empty()) return a.refuse(400, "invalid_value", "Say what is to be sent: {\"fault\": \"<name of the error>\"}, or {\"id\": \"r12\"}.");
        Shared::Shown x{error, error_day(error), reports_.number(), {}};
        if (x.day.empty()) x.day = reports_.today();
        bool shown = false;
        {
            const std::lock_guard<std::mutex> lock(s_->mu);
            const auto at = std::find_if(s_->shown.begin(), s_->shown.end(), [&](const Shared::Shown& y) { return y.error == error; });
            if (at != s_->shown.end() && at->number == x.number) x = *at, shown = true;                      // what was shown is what goes
        }
        if (!shown) x.made = make(ReportKind::Fault, {x.number, x.day}, error);
        if (x.made.text.empty()) return a.refuse(404, "not_found", "There is no such error any more.", "fault");
        std::string err;
        id = reports_.begin(ReportKind::Fault, x.day, error, x.made.about, x.number, x.made.text, true, err);
        if (id.empty()) return a.refuse(500, "cannot_save", err);
        text = x.made.text;
        put();
    }
    const Outcome o = hand_over(post, text, s_->stop.get_token());
    record(id, o.state);
    if (o.state == SentReport::Sent) {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->trouble.clear();                                  // one has got through: so will the others
    }
    put();
    later([this] { look(); });
    if (o.state == SentReport::Sent) return a.reply(JsonObject()("id", id)("state", "sent")("copy", reports_.place(id)));
    const bool waits = o.state == SentReport::Waiting;
    a.refuse(waits ? 503 : 502, waits ? "not_sent" : "refused", waits ? "It did not get through: " + o.trouble + ". BFuzed tries again tomorrow." : o.trouble, {}, JsonObject()("id", id)("state", word(o.state))("copy", reports_.place(id)));
}

void ReportsModule::take_back(Asked& a) {
    const std::vector<std::string> numbers = reports_.numbers();
    if (!numbers.empty()) {
        const ReportAnswer r = post ? post("/v1/delete", JsonObject()("numbers", numbers).str(), false, s_->stop.get_token()) : ReportAnswer();
        if (r.status != 200) return a.refuse(503, "not_deleted", "Nothing was deleted: " + (r.status ? std::string("it cannot be done at the moment") : r.trouble.empty() ? std::string("there was no answer") : r.trouble) + ". Try again later.");
    }
    reports_.deleted();
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->trouble.clear(), s_->shown.clear();
    }
    put();
    if (told) told();
    a.reply(JsonObject()("deleted", !numbers.empty()));
}

std::vector<Route> ReportsModule::routes() {
    return {{"POST", "/v1/reports/answer", Right::Manage, [this](Asked& a) { answer(a); }},
            {"GET", "/v1/reports/preview", Right::Manage, [this](Asked& a) { preview(a); }},
            {"POST", "/v1/reports/send", Right::Manage, [this](Asked& a) { send(a); }},
            {"POST", "/v1/reports/delete", Right::Manage, [this](Asked& a) { take_back(a); }},
            {"GET", "/v1/reports/*", Right::Manage, [this](Asked& a) {
                std::string text;
                if (!reports_.copy(a.rest, text)) return a.refuse(404, "not_found", "There is no such report.");
                a.send(200, "text/plain; charset=utf-8", text, "Cache-Control: no-store\r\n");
            }}};
}

// ---------------------------------------------------------------------------------------------------------------------
// In a backup
// ---------------------------------------------------------------------------------------------------------------------

namespace {
bool never_in(const Json& data) {
    bool never = false;
    json_bool(data.get("never"), never);
    return never;
}
}  // namespace

Json ReportsModule::Part::give() const {
    Json j;
    if (!m_.reports_.never()) return j;
    std::string err;
    json_parse("{\"never\":true}", j, err);
    return j;
}

BackupPart::Fit ReportsModule::Part::fit(const Json& data, int) const {
    Fit f;
    const bool now = m_.reports_.never(), then = never_in(data);
    if (now != then) f.changes.push_back({"Question about reports", now ? "never" : "once a month", then ? "never" : "once a month"});
    return f;
}

bool ReportsModule::Part::take(const Json& data, int, std::string&) {
    m_.reports_.set_never(never_in(data));
    m_.later([m = &m_] { m->put(); });
    return true;
}

}  // namespace bfuzed
