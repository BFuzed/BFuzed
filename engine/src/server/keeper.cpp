#include "server/keeper.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <utility>

#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr double kBreath = 10.0;                              // nobody has asked the loaded model for so long: another one's turn comes at once
constexpr double kTurn = 30.0;                                // so long a model stays at least while it is asked, and nobody waits longer for the other one than this and the replies that run
constexpr double kAfterEach = 10.0;                           // "after each request": programs ask again after every tool call
constexpr double kByHand = 900.0;                             // a model that somebody has loaded himself, and nobody has asked yet, stays so long at least
constexpr double kAtOnce = 15.0;                              // requests that were cancelled and have not ended by then go with the engine
constexpr double kCrashes = 600.0;                            // three crashes within this time: it is not loaded again by itself
constexpr double kCounts = 0.25;                              // how many requests run is told at most so often
constexpr double kOneLoad = 1800.0;
constexpr double kComes = 300.0;                              // so long a model that is to be loaded by itself is waited for: its drive may come late, or its last file has only just come
constexpr double kFirstLook = 5.0;                            // so long somebody who asks right after the start waits for the first look at the folders
constexpr uint64_t kNoNews = 100u << 20;                      // free memory that has changed by less is told with the next change of something else
constexpr size_t kOutcomes = 64;

const char* const kNotLoaded = "No model is loaded. Load one in BFuzed, or turn on \"Load on request\".";
const char* const kByHandOnly = "No model is loaded, and requests may load none of those that are here. Load one in BFuzed, or turn on \"Available on request\" for it.";
const char* const kPaused = "Paused on this computer.";
const std::string kLastLine = ". Its last line: ";
const char* const kEnding = "BFuzed is ending.";
const char* const kLooking = "The folders with the models are still being looked through. Try again in a moment.";

std::string clock_text(double t) {                            // "14:02", and its day when that is another one
    const std::time_t at = static_cast<std::time_t>(t), now = static_cast<std::time_t>(wall_now());
    std::tm a{}, b{};
#ifdef _WIN32
    localtime_s(&a, &at), localtime_s(&b, &now);
#else
    localtime_r(&at, &a), localtime_r(&now, &b);
#endif
    char s[80];
    std::strftime(s, sizeof(s), a.tm_yday == b.tm_yday && a.tm_year == b.tm_year ? "%H:%M" : "%H:%M on %d %B", &a);
    return s;
}

std::string seconds_text(double s) { return json_text(s, s < 9.95 ? 1 : 0) + " s"; }

std::string span_text(double s) {                             // of a rule: "10 seconds", "15 minutes", "1 hour"
    const auto n = [](double v, const char* one) { return json_text(v, 1) + " " + one + (v == 1.0 ? "" : "s"); };
    return s < 60.0 ? n(s, "second") : s < 3600.0 ? n(std::round(s / 6.0) / 10.0, "minute") : n(std::round(s / 360.0) / 10.0, "hour");
}

std::string one_digit(double v) {
    char b[32];
    return {b, static_cast<size_t>(std::snprintf(b, sizeof(b), "%.1f", v))};
}

std::string brief_span(double s) {                            // the same in a line of the terminal: "30 s", "15 min", "1 h"
    return s < 60.0 ? json_text(std::round(s), 0) + " s" : s < 3600.0 ? json_text(std::round(s / 6.0) / 10.0, 1) + " min" : json_text(std::round(s / 360.0) / 10.0, 1) + " h";
}

std::string typed(const Level& l) { return l.api.empty() ? l.title() : l.api; }                          // a model as one types it: "qwen4-35b:6.59"

std::string requests_text(size_t n) { return n == 1 ? "1 request" : std::to_string(n) + " requests"; }

const char* word(Who::Kind k) {
    switch (k) {
        case Who::You: return "you";
        case Who::Request: return "request";
        case Who::Start: return "start";
        case Who::Download: return "download";
        case Who::Pause: return "pause";
        case Who::Update: return "update";
        case Who::Error: return "error";
        case Who::Idle: return "idle";
        case Who::AfterRequest: return "after_request";
    }
    return "you";
}

struct Why { std::string words, name; };                      // the name: of a program, a game
Why for_whom(const Who& w) {                                  // behind "Loading Qwen 4 35B BFuzed6.59"
    switch (w.kind) {
        case Who::Request: return {w.name.empty() ? " for a request" : " for ", w.name};
        case Who::Start: return {" at the start", ""};
        case Who::Download: return {" after its download", ""};
        case Who::Pause: return {w.name.empty() ? " again after the pause" : " again after ", w.name};
        case Who::Update: return {" again after the update", ""};
        default: return {};
    }
}

Keeper::Result refused(const std::string& code, const std::string& message) {
    Keeper::Result r;
    r.is = Keeper::Result::Refused, r.code = code, r.message = message;
    return r;
}

}  // namespace

JsonObject to_json(const Level& l) {
    return JsonObject()("id", l.id)("family", l.family)("level", l.level)("name", l.name)("number", l.number)("lossless", l.lossless)("api", l.api)("api_family", l.model_api())("nick", text_or_null(l.nick));
}

struct Keeper::Place::Inner {
    Keeper::Impl* k = nullptr;
    Asking a;
    std::optional<Level> wants, usual;                        // the level it has to be; empty: whatever is there, and `usual` when nothing is
    double since = 0.0;                                       // of the rule clock
    enum { Line, Ready, Refused } is = Line;
    bool left = false, begun = false;
    std::condition_variable news;
    std::function<void()> cut;
    int port = 0, status = 0, retry_after = 0;
    std::string key, code, message;
    Level level;
};

struct Keeper::Impl {
    using Inner = Place::Inner;
    using Lock = std::unique_lock<std::mutex>;

    Impl(Levels& l, Board& b, Timers& t, Options o) : levels(l), board(b), timers(t), opt(std::move(o)) {}

    Levels& levels;
    Board& board;
    Timers& timers;
    const Options opt;
    std::vector<Told> told;                                   // filled while the server is put together

    mutable std::mutex mu;
    std::condition_variable wake;                             // the thread that does the steps
    std::condition_variable settled;                          // an order has come to its end
    std::thread thread;
    bool stopping = false, look = false;

    // ---- place
    enum class At { Empty, Starting, Serving, Ending } at = At::Empty;
    std::optional<Level> here;
    Levels::Start with;
    uint64_t with_version = 0;
    std::unique_ptr<Engine> engine, buried;                   // buried: it has ended; the thread that does the steps takes it away
    uint64_t turn = 0;                                        // counts the engines: what one says that has gone is no news
    double begun = 0.0, ready_at = 0.0, took = 0.0;           // rule clock; seconds
    double loaded_at = 0.0;                                   // wall
    double since = wall_now();                                // the state as people see it
    Json loaded, memory;                                      // reports of the engine
    double read = 0.0, of = 0.0;
    mutable double left_told = 0.0;                           // seconds that this load still takes, as they were told last; 0: not yet
    bool copies = false;                                      // this load writes a copy of the model first: it takes longer than the level usually does
    std::string step;
    std::vector<std::string> reload;                          // settings that wait
    bool kept = false;                                        // "Keep loaded"

    // ---- want
    struct Want {
        std::optional<Level> model;                           // empty: nothing
        Who who;
        When when = When::Idle;
        bool fresh = false;                                   // it has to be loaded anew
        double since = 0.0;                                   // wall
        uint64_t order = 0;
        bool stops = false;                                   // it ends a load that was under way
    } want;
    uint64_t last_order = 0;
    std::map<uint64_t, Result> outcome;                       // of the last orders
    struct Cause {                                            // of the state as it is
        Who who;
        double at = 0.0, after = 0.0;
        bool stopped = false;
        bool again = false, settings = false;                 // the same model anew; because of settings that waited for it
    } cause{{Who::Start, ""}, wall_now()};
    std::optional<Level> before;                              // the one that was there last, for "load it again"

    // ---- holds
    struct Hold { std::string name; double since = 0.0; std::optional<double> until; Timers::Id timer = 0; int order = 0; };
    std::map<std::string, Hold> holds;
    std::optional<Level> back;                                // what comes back when the last one is gone
    Who back_who;
    When hold_when = When::Idle;
    int last_hold = 0;

    // ---- line, and those in the engine
    std::list<std::shared_ptr<Inner>> line;
    std::set<std::shared_ptr<Inner>> running;
    double last_end = 0.0;                                    // of a reply, rule clock
    bool asked = false;                                       // this load has been asked
    bool closed = false;                                      // another model's turn has come: newcomers stand behind it
    bool cancelled = false;                                   // the running ones were told to end
    bool hangs = false;                                       // and did not

    // ---- failures
    struct Failed { bool loading = true; Level level; std::string message, file, keys; double at = 0.0; int cut_off = 0; uint64_t version = 0; bool by_hand = false, told = false; };
    std::optional<Failed> failed;
    std::deque<double> crashes;

    // ---- for the topic
    Rules rules;
    Timers::Id idle_timer = 0, turn_timer = 0, force_timer = 0;
    std::optional<uint64_t> vram;
    // The model that is to be loaded by itself, as long as it is not here. `after`: the last order then; when there is another one, something else is wanted.
    struct Awaited { std::string name; Who who; double until = 0.0; uint64_t after = 0; bool told = false; } awaited;
    std::optional<Level> usual, by_request;                   // what would be loaded when nothing was there before; what a request that names nothing would load
    double usual_seconds = 0.0;                               // that the model it is about takes to load here
    bool none_here = false;                                   // no level that could be loaded is on this computer
    // One line. `name`: who asked, a game, what somebody has written, and `last`, what may name a file: they stand apart, because the copy of the log that a user may hand on leaves them out. `why`: the words of a failure.
    // `then`: what belongs right behind it, done by the thread of the steps without the lock.
    struct Said { bool trouble; std::string line, name, why, rest; std::function<void()> then; std::string last = {}; };
    std::vector<Said> says;                                   // lines for the log, in their order
    bool dirty = true, counts_dirty = false;                  // the topic has to be put anew; only its counts have changed
    bool telling = false;                                     // the board is being told
    double told_at = -1e9;

    // ---------------------------------------------------------------------------------------------------------------------
    // What is wanted
    // ---------------------------------------------------------------------------------------------------------------------

    void poke() { look = true, wake.notify_one(); }

    std::optional<Level> target() const { return stopping || !holds.empty() ? std::optional<Level>() : want.model; }
    bool serves_what_is_wanted() const { return at == At::Serving && !stopping && holds.empty() && want.model && *want.model == *here && !want.fresh; }

    void settle(uint64_t order, Result r) {
        if (!order || outcome.count(order)) return;
        r.order = order;
        outcome[order] = std::move(r);
        while (outcome.size() > kOutcomes) outcome.erase(outcome.begin());
        settled.notify_all();
    }

    // Something else is wanted from now on.
    uint64_t wish(std::optional<Level> model, const Who& who, When when, bool fresh) {
        settle(want.order, refused("replaced", model ? "Something else was asked for meanwhile: " + model->title() + "." : "The model was unloaded meanwhile."));
        want = {std::move(model), who, when, fresh, wall_now(), ++last_order, false};
        cancelled = false;
        timers.cancel(force_timer);
        poke();
        return want.order;
    }
    void want_nothing(const Who& who) { want = {{}, who, When::Idle, false, wall_now(), 0, false}; }

    Result busy(When when) const {                            // the requests that stand in the way
        Result r;
        r.running = static_cast<int>(running.size());
        std::set<std::string> names;
        for (const auto& p : running)
            if (!p->a.client.empty() && names.insert(p->a.client).second) r.clients.push_back(p->a.client);
        r.is = when == When::Ask ? Result::Busy : Result::Waits;
        return r;
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // The line
    // ---------------------------------------------------------------------------------------------------------------------

    void let_in(const std::shared_ptr<Inner>& p) {
        p->is = Inner::Ready;
        p->port = engine->port(), p->key = engine->key(), p->level = *here;
        running.insert(p);
        asked = counts_dirty = true;
        p->news.notify_all();
    }

    void refuse(const std::shared_ptr<Inner>& p, int status, const std::string& code, const std::string& message, int retry_after = 0) {
        p->is = Inner::Refused;
        p->status = status, p->code = code, p->message = message, p->retry_after = retry_after;
        counts_dirty = true;
        p->news.notify_all();
    }

    template <class F> void refuse_all(F whom, int status, const std::string& code, const std::string& message, int retry_after = 0) {
        for (auto p = line.begin(); p != line.end();)
            if (whom(**p)) refuse(*p, status, code, message, retry_after), p = line.erase(p);
            else ++p;
    }
    static bool everybody(const Inner&) { return true; }

    bool fits(const Inner& p) const { return !p.wants || *p.wants == *here; }
    std::pair<std::string, std::string> why(const Inner& in) const;       // what it waits for: a word and a sentence

    // The first one in the line that waits for another model than the one that serves.
    std::shared_ptr<Inner> other() const {
        for (const auto& p : line)
            if (!fits(*p)) return p;
        return nullptr;
    }

    // Lets in whoever may go in now, in the order of the line.
    void admit() {
        if (!serves_what_is_wanted()) return;
        const std::shared_ptr<Inner> next = closed ? other() : nullptr;
        for (auto p = line.begin(); p != line.end();) {
            if (std::any_of(running.begin(), running.end(), [](const auto& r) { return r->a.alone; })) break;
            if (!fits(**p) || (next && (*p)->since > next->since)) {
                ++p;
                continue;
            }
            if ((*p)->a.alone && !running.empty()) break;     // nobody passes it
            let_in(*p);
            p = line.erase(p);
        }
    }

    void later(Timers::Id& timer, double seconds) {
        timer = timers.after(seconds, [this] {
            const std::lock_guard<std::mutex> lock(mu);
            poke();
        });
    }

    // Another model's turn: when nobody has asked the loaded one for a breath, or when somebody has waited long enough for the other one.
    void turns() {
        timers.cancel(turn_timer);
        if (!serves_what_is_wanted()) return;
        const std::shared_ptr<Inner> next = other();
        if (!next) {
            closed = false;
            return;
        }
        const double now = rule_now(), breath = std::max(ready_at, last_end) + rule_time(kBreath), due = std::max(next->since, ready_at) + rule_time(kTurn);
        if (now >= due || (running.empty() && now >= breath)) closed = true;
        if (closed && running.empty()) {
            wish(next->wants, {Who::Request, next->a.client}, When::Idle, false);
            return;
        }
        if (!closed) later(turn_timer, (running.empty() ? std::min(breath, due) : due) - now);
    }

    // Nothing is there and nothing is wanted: what the first one in the line needs is wanted.
    void serve_the_line() {
        while (at == At::Empty && !stopping && holds.empty() && !want.model && !line.empty()) {
            if (!rules.load_on_request) return refuse_all(everybody, 503, "not_loaded", kNotLoaded);
            if (failed && failed->by_hand) return refuse_all(everybody, 503, "model_load_failed", failed->message);
            const std::shared_ptr<Inner> p = line.front();
            if (const std::optional<Level> l = p->wants ? p->wants : p->usual) {
                wish(l, {Who::Request, p->a.client}, When::Idle, false);
            } else {
                line.pop_front();
                refuse(p, 503, "not_loaded", "No model is on this computer yet.");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // Unloading by itself
    // ---------------------------------------------------------------------------------------------------------------------

    // When it is unloaded if nobody asks (rule clock); empty: not by itself, or not as long as requests run.
    std::optional<double> idle_due() const {
        if (!serves_what_is_wanted() || kept || !rules.unload_after || !running.empty()) return {};
        const double seconds = *rules.unload_after > 0.0 ? *rules.unload_after : kAfterEach;
        if (asked) return last_end + rule_time(seconds);
        return ready_at + rule_time(want.who.kind == Who::Request ? seconds : std::max(seconds, kByHand));
    }

    void idle() {
        timers.cancel(idle_timer);
        const std::optional<double> due = idle_due();
        if (!due) return;
        const double left = *due - rule_now();
        if (left > 0.03) later(idle_timer, left);
        else wish({}, {*rules.unload_after > 0.0 ? Who::Idle : Who::AfterRequest, ""}, When::Idle, false);
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // The steps
    // ---------------------------------------------------------------------------------------------------------------------

    void run() {
        Lock lock(mu);
        for (;;) {
            look = false;
            if (buried) {                                     // its reading thread is waited for: without the lock
                std::unique_ptr<Engine> old = std::move(buried);
                lock.unlock();
                old.reset();
                lock.lock();
                continue;
            }
            if (failed && !failed->told) {                    // it is said before anything else begins, also when that is at once
                failed->told = dirty = true;
                show(lock);
                continue;
            }
            serve_the_line();
            admit();
            turns();
            idle();
            const std::optional<Level> to = target();
            if (at == At::Empty && to) {
                begin(lock, *to);
                continue;
            }
            const bool not_this = !to || !here || !(*to == *here) || want.fresh;
            if (at == At::Starting && not_this) {
                end(lock);
                continue;
            }
            if (at == At::Serving && not_this) {
                if (running.empty()) {
                    end(lock);
                    continue;
                }
                if (!cancelled && (stopping || (holds.empty() ? want.when : hold_when) == When::Now)) {
                    cancel(lock);
                    continue;
                }
            }
            if (!says.empty() || dirty || (counts_dirty && rule_now() >= told_at + kCounts)) {
                show(lock);
                continue;
            }
            if (stopping && at == At::Empty) return;
            const auto something = [this] { return look; };
            if (counts_dirty) wake.wait_for(lock, std::chrono::duration<double>(std::max(0.001, told_at + kCounts - rule_now())), something);
            else wake.wait(lock, something);
        }
    }

    Why for_what() const { return !cause.again ? for_whom(cause.who) : Why{cause.settings ? " again with the new settings" : " again", ""}; }

    void begin(Lock& lock, const Level l) {
        at = At::Starting, here = l;
        const uint64_t mine = ++turn;
        const bool again = std::exchange(want.fresh, false);
        begun = rule_now(), since = wall_now(), took = 0.0;
        cause = {want.who, since, 0.0, false, again, again && !reload.empty()};
        failed.reset();
        loaded = memory = Json();
        read = of = left_told = 0.0, copies = false, step = "starting";
        reload.clear();
        kept = closed = cancelled = asked = hangs = false;
        last_end = 0.0;
        const Why why = cause.who.kind == Who::Start && !cause.again ? Why{} : for_what();                  // (at the start nobody has to be told why)
        says.push_back({false, "loading " + typed(l) + (why.words.empty() ? "" : " (" + why.words.substr(1)), why.name, "", why.words.empty() ? "" : ")", {}});
        dirty = true;
        lock.unlock();
        const double seconds = levels.usual_seconds(l.id);
        const uint64_t version = levels.version(l.id);
        lock.lock();
        usual_seconds = seconds, with_version = version;
        show(lock);
        if (const std::optional<Level> to = target(); !to || !(*to == l) || want.fresh) {                   // it is not wanted any more: nothing was started yet
            at = At::Empty, before = l, since = wall_now(), dirty = true;
            return unloaded();
        }
        lock.unlock();
        remember(l.id);
        Levels::Start s = levels.start(l.id);
        std::string err = s.err;
        std::unique_ptr<Engine> fresh;
        if (err.empty()) fresh = opt.engine({opt.program, s.words}, {[this, mine](const Json& j) { hear(mine, j); }, [this, mine](const EngineEnd& x) { gone(mine, x); }});
        Engine* const e = fresh.get();
        lock.lock();
        with = std::move(s);
        engine = std::move(fresh);
        lock.unlock();
        const bool runs = e && e->start(err);
        if (!runs) remember("");
        if (!runs && err.empty()) err = "The engine could not be started.";
        const LoadHelp help = runs ? LoadHelp() : help_for(l, err);
        lock.lock();
        if (runs) return;
        at = At::Empty;
        buried = std::move(engine);
        did_not_load(err, "", help, {});
    }

    // It goes: what it had to do is done, or was given up.
    void end(Lock& lock) {
        const bool loading = at == At::Starting;
        at = At::Ending;
        since = wall_now();
        timers.cancel(idle_timer), timers.cancel(turn_timer), timers.cancel(force_timer);
        if (loading) says.emplace_back(false, "Loading was stopped.");
        dirty = true;
        Engine* const e = engine.get();                       // nobody but this thread takes it away
        show(lock);
        const bool slow = hangs;
        lock.unlock();
        if (e) e->let_go(slow);
        lock.lock();
    }

    // The running requests are ended.
    void cancel(Lock& lock) {
        cancelled = dirty = true;
        const uint64_t mine = turn;
        timers.cancel(force_timer);
        force_timer = timers.after(kAtOnce, [this, mine] {
            std::vector<std::function<void()>> cuts;
            {
                const std::lock_guard<std::mutex> again(mu);
                if (turn != mine || at != At::Serving || !cancelled) return;
                for (const auto& p : running)
                    if (p->cut) cuts.push_back(p->cut);
                running.clear();                              // they go with the engine
                hangs = true;
                poke();
            }
            for (const auto& f : cuts) f();
        });
        Engine* const e = engine.get();
        lock.unlock();
        Engine::Reply r;
        e->ask("/v1/requests/cancel", "{\"all\":true}", 3000, r);
        lock.lock();
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // What the engine says, on its own thread
    // ---------------------------------------------------------------------------------------------------------------------

    void hear(uint64_t mine, const Json& j) {
        std::function<void()> ready;
        uint64_t order = 0;                                   // it has come true with this
        {
            const std::lock_guard<std::mutex> lock(mu);
            if (mine != turn || at == At::Empty) return;
            if (const Json* l = j.get("loading"); l && at == At::Starting) {
                json_number(l->get("read"), read), json_number(l->get("of"), of);
                if (const Json* s = l->get("step"); s && s->is_str()) step = s->s;
                if (const Json* c = l->get("copy"); c && c->b && !copies) copies = true, left_told = 0.0;
                dirty = true;
                poke();
            }
            if (const Json* m = j.get("memory")) memory = *m, dirty = true, poke();
            if (const Json* l = j.get("loaded")) loaded = *l, dirty = true, poke();
            if (j.get("listens") && at == At::Starting) {
                at = At::Serving;
                ready_at = rule_now(), took = ready_at - begun, since = loaded_at = wall_now();
                cause.at = since;
                says.push_back({false, "ready in " + one_digit(took) + " s" + how_it_lies(), "", "", "", {}});
                if (want.model && *want.model == *here && !want.fresh) order = want.order;
                ready = [this, l = *here, seconds = took, usual = copies ? 0.0 : took, e = engine.get()] {
                    remember("");
                    levels.loaded(l.id, usual);
                    refresh();                                // it is the one used last now
                    for (const Told& t : told)
                        if (t.ready) t.ready(l, *e, seconds);
                };
                admit();
                dirty = true;
                poke();
            }
        }
        if (ready) ready();
        for (const Told& t : told)
            if (t.report) t.report(j);
        if (order) {                                          // whoever waits for the answer finds everything as it is now
            const std::lock_guard<std::mutex> lock(mu);
            settle(order, {});
        }
    }

    void gone(uint64_t mine, EngineEnd e) {
        bool loading = false;
        {
            Lock lock(mu);
            if (mine != turn || at == At::Empty) return;
            LoadHelp help;
            const std::string message = e.said_why ? e.why : "The engine stopped while it was starting" + in_brackets(e.why) + ".";
            const std::string more = e.said_why ? "" : e.why + (e.last_line.empty() ? "" : kLastLine + e.last_line);
            if (at == At::Starting) {                         // (nobody else makes the place empty meanwhile)
                const Level l = *here;
                lock.unlock();
                help = help_for(l, message);
                lock.lock();
            }
            loading = at == At::Starting;
            const bool wanted = at == At::Ending;
            const int cut_off = e.cut_off = static_cast<int>(std::count_if(running.begin(), running.end(), [](const auto& p) { return p->begun; }));     // (the others are asked once more)
            e.wanted = wanted;
            at = At::Empty;
            since = wall_now();
            before = here;
            buried = std::move(engine);
            running.clear();
            timers.cancel(idle_timer), timers.cancel(turn_timer), timers.cancel(force_timer);
            if (wanted) unloaded();
            else if (loading) did_not_load(message, more, help, ways_text(e.ways));
            else crashed(e, cut_off);
            dirty = true;
            poke();
        }
        remember("");
        for (const Told& t : told)
            if (t.gone) t.gone(e, loading);
    }

    // Behind "ready in 8.5 s": ": context 131,072, VRAM 25.5 of 31.8 GB, draft DFlash2".
    std::string how_it_lies() const {
        const auto gb = [](double bytes) { return one_digit(bytes / 1073741824.0); };                       // (as cards and systems count memory)
        std::string s;
        const auto add = [&](const std::string& part) { s += (s.empty() ? ": " : ", ") + part; };
        double context = 0.0, all = 0.0, in_ram = 0.0;
        if (json_number(loaded.get("context"), context) && context > 0.0) add("context " + console::grouped(static_cast<long long>(context)));
        std::vector<std::string> buses;
        if (const Json* cards = memory.get("cards")) for (const auto& [bus, x] : cards->o) buses.push_back(bus);
        if (opt.vram && !buses.empty()) all = static_cast<double>(opt.vram(buses));
        if (const double used = held_bytes("cards"); used > 0.0) add("VRAM " + gb(used) + (all > 0.0 ? " of " + gb(all) : "") + " GB");
        if (const Json* ram = memory.get("ram"); ram && json_number(ram->get("weights"), in_ram) && in_ram >= 50e6) add("RAM " + gb(in_ram) + " GB");
        if (const Json* draft = loaded.get("draft")) add(draft->is_str() ? "draft " + draft->s : "no draft");
        return s;
    }

    // Why it is quiet: "paused", " for Cyberpunk 2077" (a name is nobody else's business), " for 30 min".
    Said paused(std::string before, const std::string& behind) const {
        const Hold& h = first_hold().second;
        before += "paused";
        const std::string time = h.until ? " for " + brief_span(std::max(1.0, *h.until - wall_now())) : "";
        return {false, h.name.empty() ? before : before + " for ", h.name, "", (h.name.empty() || time.empty() ? time : "," + time) + behind, {}};
    }

    void unloaded() {
        const std::string what = "unloaded " + typed(*here);
        if (stopping) return;                                 // the end of the server says it
        if (!holds.empty()) return says.push_back(paused(what + " (", ")"));
        if (want.model) {                                     // another one comes, or the same anew
            if (!(*want.model == *here)) says.emplace_back(false, what + (want.who.kind == Who::Request ? " (for a request to " : " (for ") + typed(*want.model) + ")");
            return;
        }
        cause = {want.who, since, want.who.kind == Who::Idle ? rules.unload_after.value_or(0.0) : 0.0, want.stops};
        if (!want.stops) says.emplace_back(false, what + (cause.after > 0.0 ? " (idle " + brief_span(cause.after) + ")" : want.who.kind == Who::AfterRequest ? " (after the last request)" : ""));
        settle(want.order, {});
        want.order = 0;
    }

    // What the system says of an end, without the addresses: "access violation (0xC0000005) writing address 0x8" is " (access violation)".
    static std::string in_brackets(const std::string& why) {
        const std::string s = why.substr(0, why.find(" ("));                                                // (what follows is a number of the system and an address)
        return s.empty() ? "" : " (" + s + ")";
    }

    LoadHelp help_for(const Level& l, const std::string& message) const { return opt.help ? opt.help(l, message) : LoadHelp(); }          // without the lock

    // `message`: the engine's own words. They are for the log and the error file, with `more` behind them; people get the short sentence of `help`.
    void did_not_load(const std::string& message, const std::string& more, const LoadHelp& help, const std::string& ways) {
        const Level l = *here;
        const std::string text = help.text.empty() ? message : help.text;
        failed = Failed{true, l, text, "", with.err == message && !with.keys.empty() ? with.keys : help.keys, wall_now(), 0, with_version, false};
        before = l;
        since = failed->at;
        cause = {{Who::Error, ""}, failed->at};
        const std::string words = message + (more.empty() ? "" : " " + more);
        const size_t end = words.find(kLastLine);
        const std::string way = !ways.empty() ? ways : !l.ready && !l.api.empty() ? "bfuzed download " + l.api : "";
        says.push_back({true, typed(l) + " not loaded: ", "", help.line.empty() ? words.substr(0, end) : help.line, "", [this, l, words, way, brief = !help.line.empty()] {
                            if (brief) console::detail("%s\n", console::reason(words));                      // every figure, for the log
                            if (!way.empty()) console::hint("try: " + way);
                            note_failure(l, true, words);
                        }, end == std::string::npos || !help.line.empty() ? "" : words.substr(end)});
        if (want.model && *want.model == l && !want.fresh) {  // (else something else is wanted already)
            settle(want.order, refused("model_load_failed", text));
            want_nothing({Who::Error, ""});
        }
        refuse_all([&](const Inner& p) { return p.wants ? *p.wants == l : !p.usual || *p.usual == l; }, 503, "model_load_failed", text);
        dirty = true;
    }

    void crashed(const EngineEnd& e, int cut_off) {
        const Level l = *here;
        const double now = rule_now();
        crashes.push_back(now);
        while (!crashes.empty() && now - crashes.front() > rule_time(kCrashes)) crashes.pop_front();
        const bool often = crashes.size() >= 3;
        const std::string how = (e.why.empty() ? "" : " (" + e.why + ")") + ".", what = "The engine stopped unexpectedly" + how;
        failed = Failed{false, l, often ? "The engine stopped three times. It is not loaded again by itself." : "The engine stopped unexpectedly.", "", "", wall_now(), cut_off, 0, often};
        cause = {{Who::Error, ""}, failed->at};
        says.push_back({true, "The engine stopped unexpectedly", "", in_brackets(e.why), cut_off ? ", " + requests_text(static_cast<size_t>(cut_off)) + " cut off" : "", [this, l, what] { note_failure(l, false, what); }});         // (the addresses stand in the error's file)
        if (want.model && *want.model == l && !want.fresh) want_nothing({Who::Error, ""});
        if (often) crashes.clear();                           // somebody loads it by hand: it is counted anew
    }

    void note_failure(const Level& l, bool loading, const std::string& message) {                            // without the lock
        const std::string file = opt.fault ? fault::offered(opt.fault(l, loading, message)) : std::string();
        const std::lock_guard<std::mutex> lock(mu);
        if (!failed || !(failed->level == l)) return;
        failed->file = file;
        dirty = true;
        poke();
    }

    // A load that is under way when the computer stops is not tried again by itself at the next start.
    void remember(const std::string& starting) const {
        if (opt.state.empty()) return;
        std::string err;
        if (!write_whole(opt.state, JsonObject()("version", 1)("starting", text_or_null(starting)).str() + "\n", err)) console::detail("%s\n", console::reason(err));
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // How it is
    // ---------------------------------------------------------------------------------------------------------------------

    // Lines for the log, work for others, and the topic: by the thread of the steps alone, so they go out in the order in which things happened.
    void show(Lock& lock) {
        const std::vector<Said> lines = std::exchange(says, {});
        lock.unlock();
        for (const Said& s : lines) {
            const console::Together one_piece;
            if (s.trouble) console::problem("%s%s%s%s%s\n", console::ours(s.line), s.name.c_str(), console::reason(s.why), console::ours(s.rest), s.last.c_str());
            else console::say("%s%s%s%s%s\n", console::ours(s.line), s.name.c_str(), console::reason(s.why), console::ours(s.rest), s.last.c_str());
            if (s.then) s.then();
        }
        lock.lock();
        if (!dirty && !counts_dirty) return;
        dirty = counts_dirty = false;
        telling = true;
        told_at = rule_now();
        const Status all = status(true), others = status(false);
        lock.unlock();
        board.put("engine", all.json, others.json == all.json ? std::string() : others.json);
        for (const Told& t : told)
            if (t.changed) t.changed(all);
        lock.lock();
        telling = false;
        settled.notify_all();
    }

    std::string state_word() const {
        if (at == At::Starting) return "loading";
        if (at == At::Ending) return "unloading";
        if (at == At::Serving) return "ready";
        if (!holds.empty()) return "paused";
        if (failed) return "failed";
        return none_here ? "none" : "unloaded";
    }

    size_t parallel() const {
        double n = 0.0;
        return json_number(loaded.get("parallel"), n) && n > 0 ? static_cast<size_t>(n) : 0;
    }

    const std::pair<const std::string, Hold>& first_hold() const {
        return *std::min_element(holds.begin(), holds.end(), [](const auto& a, const auto& b) { return a.second.order < b.second.order; });
    }

    double held_bytes(const char* what) const {               // that this engine holds
        double sum = 0.0;
        const auto add = [&](const Json& x) {
            double a = 0.0, b = 0.0, p = 0.0;
            json_number(x.get("weights"), a), json_number(x.get("kv"), b), json_number(x.get("process"), p);
            sum += p > 0 ? p : a + b;
        };
        if (const Json* m = memory.get(what)) {
            if (std::string(what) == "cards") for (const auto& [bus, x] : m->o) add(x);
            else add(*m);
        }
        return sum;
    }
    Raw held(const char* what) const {
        const double sum = held_bytes(what);
        return {sum > 0 ? json_text(sum, 0) : "null"};
    }

    // Something waits for running requests, or for the end of a breath.
    bool change_waits() const { return at == At::Serving && (serves_what_is_wanted() ? other() != nullptr : !running.empty()); }

    JsonObject change_json(bool manages) const {
        const bool turn_ = serves_what_is_wanted();           // a request waits for another model
        const std::shared_ptr<Inner> next = turn_ ? other() : nullptr;
        const std::optional<Level> to = turn_ ? next->wants : target();
        const std::string who = !manages ? "" : turn_ ? next->a.client : want.who.kind == Who::Request ? want.who.name : "";
        const bool leaves = !to && want.who.kind == Who::Update;                              // the server is to end, its name says for what
        const std::string what = !holds.empty() ? "pause" : stopping ? "stop" : leaves ? want.who.name : !to ? "unload" : *to == *here ? "reload" : "load";
        const std::string when = cancelled ? " now, running requests are being cancelled." : running.empty() ? " in a moment." : " when " + requests_text(running.size()) + (running.size() == 1 ? " has finished." : " have finished.");
        const std::string text = (!holds.empty() ? "Pauses" : stopping || (leaves && what == "stop") ? "BFuzed ends" : leaves ? "BFuzed restarts" : !to ? "Unloads" : *to == *here ? (reload.empty() ? "Loads again" : "Loads again with the new settings") : "Changing to " + to->brief() + (who.empty() ? "" : " for " + who)) + when;
        return JsonObject()("to", what)("model", to ? Raw{to_json(*to).str()} : Raw{"null"})("who", text_or_null(who))("waits_for", running.size())
                           ("since", turn_ ? wall_now() - (rule_now() - next->since) : want.since)("now", cancelled)("text", text);
    }

    std::vector<std::string> can(const std::string& state, bool changing) const {
        if (state == "none") return {"download"};
        if (state == "loading") return {"stop", "pause", "change"};
        if (state == "unloaded" || state == "failed") return {"load", "change", "pause"};
        if (state == "paused") return {"resume", "resume_empty", "change"};
        if (state != "ready") return {};
        std::vector<std::string> c = {"unload", "pause", "change"};
        if (rules.unload_after) c.push_back(kept ? "unkeep" : "keep");
        if (!reload.empty()) c.push_back("reload");
        if (changing) c.insert(c.end(), {"change_now", "cancel_change"});
        return c;
    }

    std::string why_loaded(const std::string& who) const {
        const std::string clock = " at " + clock_text(cause.at), seconds = " in " + seconds_text(took);
        if (cause.again) return (at == At::Starting ? "Loads again" : "Loaded again") + std::string(cause.settings ? " with the new settings" : "") + (at == At::Starting ? "." : clock + seconds + ".");
        if (at == At::Starting) {
            switch (cause.who.kind) {
                case Who::You: return "You asked for this model" + clock + ".";
                case Who::Request: return (who.empty() ? "A request" : who) + " asked for this model" + clock + ".";
                case Who::Start: return "Loads because BFuzed has started.";
                case Who::Download: return "Loads after the download.";
                case Who::Pause: return "Loads again after " + (who.empty() ? "the pause" : who) + ".";
                case Who::Update: return "Loads again after the update.";
                default: return "Loads again.";
            }
        }
        switch (cause.who.kind) {
            case Who::You: return "Loaded by you" + clock + seconds + ".";
            case Who::Request: return "Loaded for " + (who.empty() ? "a request" : who) + clock + seconds + ".";
            case Who::Start: return "Loaded when BFuzed started," + seconds + ".";
            case Who::Download: return "Loaded after the download.";
            case Who::Pause: return "Loaded again after " + (who.empty() ? "the pause" : who) + ".";
            case Who::Update: return "Loaded again after the update.";
            default: return "Loaded again.";
        }
    }

    std::string why_ending(bool manages) const {
        const std::string whom = manages && !want.who.name.empty() ? " for " + want.who.name : "";
        if (stopping) return "BFuzed is ending.";
        if (!holds.empty()) return "Pausing" + (manages && !first_hold().second.name.empty() ? " for " + first_hold().second.name : "") + ".";
        if (want.model) return *want.model == *here ? (reload.empty() ? "Loading again." : "Loading again with the new settings.") : "Changing to " + want.model->brief() + (want.who.kind == Who::Request ? whom : "") + ".";
        switch (want.who.kind) {
            case Who::Idle: return "Unloading after " + span_text(rules.unload_after.value_or(0.0)) + " without requests.";
            case Who::AfterRequest: return "Unloading after the last request.";
            default: return want.stops ? "Loading is being stopped." : "Unloading, as you asked.";
        }
    }

    std::string why_empty(const std::string& state) const {
        const std::string clock = " at " + clock_text(cause.at);
        if (state == "none") return "";
        if (failed && failed->loading) return "The model did not load: " + failed->message;
        if (failed && failed->by_hand) return failed->message;
        if (failed) return "The engine stopped unexpectedly at " + clock_text(failed->at) + "." + (failed->cut_off ? " " + requests_text(static_cast<size_t>(failed->cut_off)) + (failed->cut_off == 1 ? " was" : " were") + " cut off." : "");
        switch (cause.who.kind) {
            case Who::Start: return "BFuzed has just started.";
            case Who::Idle: return "Unloaded" + clock + " after " + span_text(cause.after) + " without requests.";
            case Who::AfterRequest: return "Unloaded after the last request.";
            case Who::You: return cause.stopped ? "Loading was stopped" + clock + "." : "Unloaded by you" + clock + ".";
            default: return "Unloaded" + clock + ".";
        }
    }

    // The next step, as data and as a sentence.
    std::string next(const std::string& state, bool manages, bool changing, JsonObject& n) const {
        if (at == At::Starting) return n("kind", "ready"), "";
        if (at == At::Ending || state == "none") return "";
        if (at == At::Serving && changing) return n("kind", "change"), "";
        if (at == At::Serving) {
            const double seconds = rules.unload_after.value_or(0.0);
            if (kept || !rules.unload_after) return n("kind", "stays"), "Stays loaded until you unload it.";
            if (const std::optional<double> due = idle_due()) {
                const double when = wall_now() + (*due - rule_now());
                n("kind", "idle_at")("at", when)("after", seconds);
                return seconds <= 0.0 && asked ? "Unloads in a moment if no request comes." : "Unloads at " + clock_text(when) + " if no request comes.";
            }
            n("kind", "idle_after")("after", seconds);
            return seconds > 0.0 ? "Unloads after " + span_text(seconds) + " without requests." : "Unloads after the last request.";
        }
        if (!holds.empty()) {
            const auto& [by, h] = first_hold();
            if (h.until) return n("kind", "at")("at", *h.until), "Resumes at " + clock_text(*h.until) + ".";
            if (by != "game") return n("kind", "resume"), "Requests are refused until you resume.";
            n("kind", "after_game")("who", text_or_null(manages ? h.name : ""))("after", 30);
            return back ? "Loads again 30 s after it is closed." : "Resumes 30 s after it is closed.";
        }
        if (failed && (failed->loading || failed->by_hand)) return n("kind", "hand"), failed->by_hand ? "Load it when you are ready." : "It is not loaded again by itself. Load it when you are ready.";
        if (!rules.load_on_request || (usual && !by_request)) return n("kind", "hand"), "Stays unloaded until you load it.";
        n("kind", "request");
        if (const std::optional<Level>& shown = failed ? std::optional(failed->level) : before ? before : usual; shown && by_request && !(*shown == *by_request)) return "The next request loads " + by_request->brief() + ".";
        return failed ? "The next request loads the model again." : before ? "The next request loads it again." : "The next request loads it.";
    }

    Status status(bool manages) const {                       // under the lock
        Status s;
        s.state = state_word();
        s.model = at != At::Empty ? here : failed ? std::optional(failed->level) : !holds.empty() && back ? back : before ? before : usual;
        if (s.state == "none") s.model.reset();
        s.loaded = at == At::Serving;
        s.pid = engine ? engine->pid() : 0;
        const size_t most = parallel(), inside = running.size(), over = most && inside > most ? inside - most : 0;                                        // more than it answers at once: they wait in the engine
        s.running = static_cast<int>(inside - over), s.queued = static_cast<int>(line.size() + over);
        const bool changing = change_waits();
        const bool held_ = at == At::Empty && !holds.empty();
        const auto who = [&](const std::string& name) { return manages ? name : std::string(); };

        JsonObject c, n;
        if (held_) {
            const auto& [by, h] = first_hold();
            c("kind", by)("who", text_or_null(who(h.name)))("at", h.since)("after", nullptr);
            s.why = (by == "you" ? "Paused by you" : by == "shortcut" ? "Paused with the shortcut" : who(h.name).empty() ? "Paused" : "Paused for " + h.name) + " at " + clock_text(h.since) + ".";
        } else {
            c("kind", cause.stopped && at == At::Empty ? "stopped" : cause.again ? "reload" : word(cause.who.kind))("who", text_or_null(who(cause.who.name)))("at", cause.at)("after", cause.after > 0.0 ? Raw{json_text(cause.after)} : Raw{"null"});
            s.why = at == At::Empty ? why_empty(s.state) : at == At::Ending ? why_ending(manages) : why_loaded(who(cause.who.name));
        }
        s.then = next(s.state, manages, changing, n);

        JsonObject o;
        o("state", s.state)("since", since)("running", s.running)("queued", s.queued)("model", s.model ? Raw{to_json(*s.model).str()} : Raw{"null"});
        if (at == At::Serving || (at == At::Ending && took > 0.0)) {
            JsonObject l;
            l("at", loaded_at)("seconds", took, 1);
            for (const char* key : {"context", "parallel", "kv", "draft", "vision", "lora"}) l(key, loaded.get(key) ? Raw{json_dumps(*loaded.get(key))} : Raw{"null"});
            l("preset", text_or_null(manages ? with.preset : ""))("modified", with.modified)("vram", held("cards"))("ram", held("ram"))("api_name", here->in_api());
            o("loaded", l);
        } else {
            o("loaded", nullptr);
        }
        o("cause", c)("next", n.empty() ? Raw{"null"} : Raw{n.str()})("why", s.why)("then", s.then);
        if (at == At::Starting) {
            // The model file is what takes the time; what comes behind it (the first runs of the kernels) takes a second or two.
            const double share = of > 0 ? std::min(1.0, read / of) : 0.0, elapsed = rule_now() - begun;
            const bool reads = share > 0.0 && share < 0.955 && step != "preparing";
            // The first parts of a model come later than the others, so the share says nothing before it is a fifth: until then it is the time that this level usually takes. Whoever waits never sees it climb.
            double left = 0.0;
            if (reads && share >= 0.2 && elapsed >= 2.0) left = (elapsed - 0.6) * (1.0 - share) / share + 1.5;
            else if (usual_seconds > elapsed && !copies) left = usual_seconds - elapsed;
            if (left > 0.0) left_told = left_told > 0.0 ? std::min(left_told, left) : left;
            o("loading", JsonObject()("percent", of > 0 ? Raw{json_text(std::min(99.0, std::floor(100.0 * share)), 0)} : Raw{"null"})("step", reads ? "reading" : share > 0.0 ? "preparing" : "starting")
                                     ("text", reads ? "Reading the model file" : share > 0.0 ? "Getting ready" : "Starting the engine")("elapsed", elapsed, 1)("left", left_told > 0.0 ? Raw{json_text(left_told, 1)} : Raw{"null"}));
        } else {
            o("loading", nullptr);
        }
        o("change", changing ? Raw{change_json(manages).str()} : Raw{"null"});
        JsonObject h;
        for (const auto& [by, x] : holds) h(by, JsonObject()("name", text_or_null(who(x.name)))("since", x.since)("until", x.until)("order", x.order));
        o("holds", h)("back", !holds.empty() && back ? Raw{to_json(*back).str()} : Raw{"null"});
        if (failed && at == At::Empty && !held_)
            o("failed", JsonObject()("while", failed->loading ? "loading" : "serving")("message", failed->message)("file", text_or_null(who(failed->file)))("at", failed->at)("cut_off", failed->cut_off)
                                    ("again", failed->by_hand ? "hand" : failed->loading ? "change" : "request")("keys", Raw{manages && !failed->keys.empty() ? failed->keys : "[]"}));
        else o("failed", nullptr);
        const double again = took > 0.0 ? took : usual_seconds;
        o("keep", kept)("reload", reload)("reload_seconds", again > 0 ? Raw{json_text(again, 0)} : Raw{"null"})("usual_seconds", usual_seconds > 0 ? Raw{json_text(usual_seconds, 0)} : Raw{"null"})("free_vram", vram);
        o("can", manages ? can(s.state, changing) : std::vector<std::string>());
        s.json = o.str();
        return s;
    }

    void refresh() {                                          // what the levels say about the one that is shown
        const std::optional<Level> u = levels.usual(), r = levels.usual(true);
        const std::vector<Level> all = levels.all();
        const bool none = levels.looked() && std::none_of(all.begin(), all.end(), [](const Level& l) { return l.ready; });
        std::string id;
        {
            const std::lock_guard<std::mutex> lock(mu);
            const std::optional<Level> it = at != At::Empty ? here : !holds.empty() ? back : before ? before : u;
            id = it ? it->id : "";
        }
        const double seconds = id.empty() ? 0.0 : levels.usual_seconds(id);
        {
            const std::lock_guard<std::mutex> lock(mu);
            usual = u, by_request = r, none_here = none, usual_seconds = seconds;
            dirty = true;
            poke();
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The place of a request
// ---------------------------------------------------------------------------------------------------------------------

Keeper::Place::Place(std::shared_ptr<Inner> in) : in_(std::move(in)) {}

Keeper::Place::~Place() {
    Impl& k = *in_->k;
    const std::lock_guard<std::mutex> lock(k.mu);
    in_->cut = nullptr;
    k.line.remove(in_);
    if (k.running.erase(in_)) k.last_end = rule_now();
    k.counts_dirty = true;
    k.poke();
}

Keeper::Place::Is Keeper::Place::wait(double most) {
    Impl& k = *in_->k;
    Impl::Lock lock(k.mu);
    const auto over = [&] { return in_->is != Inner::Line || in_->left; };
    const double longest = in_->since + rule_time(k.rules.longest_wait), until = std::min(rule_now() + most, longest);
    while (!over() && rule_now() < until) in_->news.wait_for(lock, std::chrono::duration<double>(std::max(0.001, until - rule_now())), over);
    if (!over() && rule_now() >= longest) {
        k.line.remove(in_);
        k.refuse(in_, 503, "waited_too_long", "The model was not ready within " + span_text(k.rules.longest_wait) + ".", 60);
        k.poke();
    }
    if (in_->is == Inner::Ready) {
        port = in_->port, key = in_->key, level = in_->level;
        return Is::Ready;
    }
    if (in_->is == Inner::Refused || in_->left) {
        status = in_->status, code = in_->code, message = in_->message, retry_after = in_->retry_after;
        return Is::Refused;
    }
    std::tie(reason, text) = k.why(*in_);
    return Is::Waits;
}

std::pair<std::string, std::string> Keeper::Place::why() const {
    const Impl& k = *in_->k;
    const std::lock_guard<std::mutex> lock(in_->k->mu);
    return in_->is != Inner::Line || in_->left ? std::pair<std::string, std::string>() : k.why(*in_);
}

std::pair<std::string, std::string> Keeper::Impl::why(const Inner& in) const {
    if (const std::optional<Level>& comes = at == At::Empty ? want.model : here; at == At::Empty || at == At::Starting) return {"loading", (comes ? comes->title() : std::string("The model")) + " is loading."};
    if (at == At::Ending) return {"unloading", here->title() + " is being unloaded."};
    if (in.a.alone) return {"alone", "Waits until no request runs."};
    return {"change", in.wants && !(here && *in.wants == *here) ? "Waits for the turn of " + in.wants->title() + "." : "Another model comes first."};
}

void Keeper::Place::leave() {
    Impl& k = *in_->k;
    const std::lock_guard<std::mutex> lock(k.mu);
    in_->left = true;
    k.line.remove(in_);
    k.counts_dirty = true;
    in_->news.notify_all();
    k.poke();
}

void Keeper::Place::begun() {
    const std::lock_guard<std::mutex> lock(in_->k->mu);
    in_->begun = true;
}

void Keeper::Place::on_cut(std::function<void()> f) {
    const std::lock_guard<std::mutex> lock(in_->k->mu);
    in_->cut = std::move(f);
}

std::unique_ptr<Keeper::Place> Keeper::line_up(const Asking& a) {
    Impl& k = *p_;
    const auto in = std::make_shared<Place::Inner>();
    in->k = &k;
    in->a = a;
    const bool looked = k.levels.looked(kFirstLook);
    // what the name means, before anybody waits for the lock
    const Levels::Meaning means_ = a.model.empty() ? Levels::Meaning() : k.levels.meaning(a.model, true);
    const std::string& family = means_.family;
    std::optional<Level> named = means_.level;                // that it would be loaded for
    if (named && (!named->ready || !named->by_request)) named.reset();
    in->usual = k.levels.usual(true);
    Levels::Coming coming = in->usual ? Levels::Coming() : k.levels.coming();
    if (!in->usual && !looked) coming = {kLooking, 5};
    if (!in->usual && coming.text.empty() && k.levels.usual()) coming = {kByHandOnly, -1};
    if (!in->usual && coming.text.empty())
        if (const std::vector<Level> all = k.levels.all(); !all.empty()) coming.text = all[0].title() + " is not complete: " + all[0].problem;
    const uint64_t version = named ? k.levels.version(named->id) : in->usual ? k.levels.version(in->usual->id) : 0;

    std::unique_ptr<Place> place(new Place(in));              // (it locks when it goes, so it is made before the lock and goes after it)
    const Impl::Lock lock(k.mu);
    in->since = rule_now();
    const auto refuse = [&](const char* code, const std::string& message, int retry_after = 0) {
        k.refuse(in, 503, code, message, retry_after);
        return std::move(place);
    };
    if (k.stopping) return refuse("server_stopping", kEnding, 30);
    if (!k.holds.empty()) {
        const std::optional<double>& until = k.first_hold().second.until;
        return refuse("paused", kPaused, until ? std::max(1, static_cast<int>(std::ceil(*until - wall_now()))) : 60);
    }
    const std::optional<Level>& now = k.want.model;           // what is there, or comes
    if (now && ((means_.level && *means_.level == *now) || now->family == family)) named = now;                               // its own name, or that of its model: nothing else has to be loaded for it
    if (named && now && !(*named == *now) && !k.rules.may_change) named.reset();
    in->wants = named;
    const std::optional<Level> means = named ? named : now ? now : in->usual;
    if (!means) return refuse("not_loaded", coming.text.empty() ? "No model is on this computer yet." : coming.text, coming.seconds > 0 ? std::clamp(coming.seconds, 5, 600) : coming.seconds < 0 ? 0 : 60);
    if (!now || !(*now == *means)) {                          // it would have to be loaded for this request
        if (!now && !k.rules.load_on_request) return refuse("not_loaded", kNotLoaded);
        if (!now && k.failed && k.failed->by_hand) return refuse("model_load_failed", k.failed->message);
        if (k.failed && k.failed->loading && k.failed->level == *means && k.failed->version == version) return refuse("model_load_failed", k.failed->message);
    }
    const bool nobody_first = k.line.empty() && !k.closed && std::none_of(k.running.begin(), k.running.end(), [](const auto& r) { return r->a.alone; });
    if (k.serves_what_is_wanted() && k.fits(*in) && nobody_first && (!a.alone || k.running.empty())) {
        k.let_in(in);                                         // the usual way: nobody waits for anything
    } else {
        k.line.push_back(in);
        k.counts_dirty = true;
        k.dirty = k.dirty || (k.at == Impl::At::Serving && !k.fits(*in));                                   // a change waits now
    }
    k.poke();
    return place;
}

// ---------------------------------------------------------------------------------------------------------------------
// What people want
// ---------------------------------------------------------------------------------------------------------------------

Keeper::Keeper(Levels& levels, Board& board, Timers& timers, Options opt) : p_(std::make_unique<Impl>(levels, board, timers, std::move(opt))) {}
Keeper::~Keeper() { stop(); }

void Keeper::tell(Told to) { p_->told.push_back(std::move(to)); }

void Keeper::set_rules(const Rules& r) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->rules = r;
    p_->dirty = true;
    p_->poke();
}

Keeper::Result Keeper::load(const std::string& id, When when, const Who& who, bool fresh) {
    Impl& k = *p_;
    std::optional<Level> l;
    if (id.empty()) {
        std::string last;
        {
            const std::lock_guard<std::mutex> lock(k.mu);
            if (const std::optional<Level>& x = k.at != Impl::At::Empty ? k.here : k.before) last = x->id;
        }
        if (!last.empty()) l = k.levels.find(last);
        if (!l || !l->ready) l = k.levels.usual();
        if (!l) return refused("model_not_found", "No model is on this computer yet.");
    } else {
        l = k.levels.find(id);
        if (!l) l = k.levels.named(id);
        if ((!l || !l->ready) && (who.kind == Who::Start || who.kind == Who::Update || who.kind == Who::Download)) {
            const std::lock_guard<std::mutex> lock(k.mu);
            k.awaited = {id, who, rule_now() + rule_time(kComes), k.last_order, false};
            Result r;
            r.is = Result::Begun;
            return r;
        }
        if (!l) {
            const std::string no = k.levels.meaning(id).no;
            return refused("model_not_found", no.empty() ? "There is no model '" + id + "' on this computer." : no);
        }
    }
    if (!l->ready) return refused("model_incomplete", l->problem.empty() ? l->title() + " is not complete." : l->problem);
    if (const Levels::Start s = k.levels.check(l->id); !s.err.empty()) {                                    // said before the one that is loaded has to go for it
        Result r = refused("invalid_settings", s.err);
        r.keys = s.keys;
        return r;
    }

    const std::lock_guard<std::mutex> lock(k.mu);
    if (k.stopping) return refused("server_stopping", kEnding);
    if (!k.holds.empty()) {                                   // it comes when the pause is over
        k.back = l, k.back_who = who;
        k.dirty = true;
        k.poke();
        Result r;
        r.is = Result::Waits, r.code = "paused";
        return r;
    }
    if (k.want.model && *k.want.model == *l && !(fresh && !k.want.fresh)) {
        if (k.serves_what_is_wanted()) return {};
        Result r;                                             // it is on its way
        r.is = Result::Begun, r.order = k.want.order;
        if (when == When::Now) k.want.when = when, k.poke();
        return r;
    }
    const bool in_the_way = k.at == Impl::At::Serving && !k.running.empty();
    Result r;
    if (in_the_way && when != When::Now) r = k.busy(when);
    else r.is = Result::Begun;
    if (r.is == Result::Busy) return r;
    r.order = k.wish(l, who, when == When::Ask ? When::Idle : when, fresh && k.at != Impl::At::Empty);
    k.dirty = true;
    return r;
}

Keeper::Result Keeper::unload(When when, const Who& who) {
    Impl& k = *p_;
    const std::lock_guard<std::mutex> lock(k.mu);
    if (!k.holds.empty()) {                                   // nothing comes back when the pause is over
        k.back.reset();
        k.dirty = true;
        k.poke();
        return {};
    }
    const bool in_the_way = k.at == Impl::At::Serving && !k.running.empty();
    Result r;
    if (in_the_way && when != When::Now) r = k.busy(when);
    else r.is = Result::Begun;
    if (r.is == Result::Busy) return r;
    const bool loads = k.at == Impl::At::Starting || (k.at != Impl::At::Serving && k.want.model);
    k.refuse_all(Impl::everybody, 503, "not_loaded", loads ? "Loading was stopped." : "The model was unloaded.");              // whoever came before this order; the next one loads it again
    if (!k.want.model) {                                      // it goes already, or nothing is there
        if (k.at == Impl::At::Empty) return {};
        if (when == When::Now) k.want.when = when, k.poke();
        r.order = k.want.order;
        return r;
    }
    r.order = k.wish({}, who, when == When::Ask ? When::Idle : when, false);
    k.want.stops = loads;
    if (k.at == Impl::At::Empty) {                            // it had not even begun
        k.cause = {who, wall_now(), 0.0, true};
        k.settle(k.want.order, {});
        r.is = Result::Done;
    }
    k.dirty = true;
    return r;
}

Keeper::Result Keeper::stop_loading() {
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->at == Impl::At::Serving || !p_->target()) return refused("nothing_loads", "No model is being loaded.");
    }
    return unload(When::Idle, {Who::You, ""});
}

Keeper::Result Keeper::pause(const std::string& by, const std::string& name, When when, std::optional<double> until) {
    Impl& k = *p_;
    const std::lock_guard<std::mutex> lock(k.mu);
    const bool in_the_way = k.at == Impl::At::Serving && !k.running.empty();
    Result r;
    if (in_the_way && when != When::Now) r = k.busy(when);
    else r.is = k.at == Impl::At::Empty ? Result::Done : Result::Begun;
    if (r.is == Result::Busy) return r;
    if (k.holds.empty()) {
        k.back = k.want.model;
        k.back_who = {Who::Pause, name};
        k.settle(k.want.order, refused("paused", "BFuzed was paused meanwhile."));
        k.want_nothing(k.want.who);
        k.hold_when = When::Idle;
        k.cancelled = false;
    }
    if (when == When::Now) k.hold_when = when;
    Impl::Hold& h = k.holds[by];
    k.timers.cancel(h.timer);
    h = {name, wall_now(), until, 0, ++k.last_hold};
    if (until) h.timer = k.timers.after(std::max(0.0, *until - wall_now()), [this, by] { resume(by); });
    k.refuse_all(Impl::everybody, 503, "paused", kPaused, until ? std::max(1, static_cast<int>(*until - wall_now())) : 60);
    // (the time of the clock stands with the name: it is nobody else's business either, and how long it is to last says enough)
    if (k.at == Impl::At::Empty) k.says.push_back(k.paused("", ""));                                        // (else the end of the model says it)
    k.dirty = true;
    k.poke();
    return r;
}

Keeper::Result Keeper::resume(const std::string& by, bool load) {
    Impl& k = *p_;
    const std::lock_guard<std::mutex> lock(k.mu);
    if (k.holds.empty() || (!by.empty() && !k.holds.count(by))) return {};
    std::string name;
    for (auto h = k.holds.begin(); h != k.holds.end();) {
        if (!by.empty() && h->first != by) {
            ++h;
            continue;
        }
        name = h->second.name;
        k.timers.cancel(h->second.timer);
        h = k.holds.erase(h);
    }
    k.dirty = true;
    k.poke();
    if (!k.holds.empty()) return {};
    k.says.emplace_back(false, "resumed");
    const std::optional<Level> back = load ? k.back : std::optional<Level>();
    k.back.reset();
    k.cancelled = false;
    k.timers.cancel(k.force_timer);
    if (!back) {
        k.want_nothing({Who::You, ""});
        k.cause = {{Who::You, ""}, wall_now()};
        return {};
    }
    Result r;
    const bool there = k.at == Impl::At::Serving && *k.here == *back;                                       // it had not gone yet
    r.order = k.wish(back, there ? k.cause.who : k.back_who.kind == Who::Pause ? Who{Who::Pause, name} : k.back_who, When::Idle, false);
    r.is = there ? Result::Done : Result::Begun;
    if (there) k.settle(r.order, {});
    return r;
}

bool Keeper::change_now() {
    Impl& k = *p_;
    const std::lock_guard<std::mutex> lock(k.mu);
    if (!k.change_waits()) return false;
    if (k.serves_what_is_wanted()) {                          // a request waits for another model
        const std::shared_ptr<Place::Inner> next = k.other();
        k.wish(next->wants, {Who::Request, next->a.client}, When::Now, false);
    } else {
        k.want.when = k.hold_when = When::Now;
    }
    k.dirty = true;
    k.poke();
    return true;
}

bool Keeper::cancel_change() {
    Impl& k = *p_;
    const std::lock_guard<std::mutex> lock(k.mu);
    if (!k.change_waits() || k.cancelled || k.stopping) return false;
    for (const auto& p : k.line) p->wants.reset();            // whoever waits for another model is answered by this one
    if (!k.serves_what_is_wanted()) {
        for (auto& [by, h] : k.holds) k.timers.cancel(h.timer);
        k.holds.clear();
        k.back.reset();
        k.settle(k.want.order, refused("replaced", "The change was cancelled."));
        k.want = {k.here, k.cause.who, When::Idle, false, wall_now(), 0, false};
    }
    k.closed = false;
    k.dirty = true;
    k.poke();
    return true;
}

void Keeper::keep(bool on) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    p_->kept = on && p_->at != Impl::At::Empty;
    p_->dirty = true;
    p_->poke();
}

void Keeper::changed(const std::string& id, std::vector<std::string> reload) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    if (!p_->here || p_->here->id != id || p_->at == Impl::At::Empty) return;
    p_->reload = std::move(reload);
    p_->dirty = true;
    p_->poke();
}

void Keeper::levels_changed() {
    p_->refresh();
    load_awaited();
}

void Keeper::free_vram(uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(p_->mu);
    const uint64_t before = p_->vram.value_or(0);
    if (p_->vram && std::max(before, bytes) - std::min(before, bytes) < kNoNews) return;
    p_->vram = bytes;
    p_->dirty = true;
    p_->poke();
}

// The model that is to be there from the start. The folders may still be looked through, or its drive comes a little later: then it is loaded when it is found, unless something else was wanted meanwhile.
void Keeper::load_awaited() {
    Impl& k = *p_;
    std::string name;
    {
        const std::lock_guard<std::mutex> lock(k.mu);
        if (k.awaited.name.empty() || k.stopping) return;
        if (k.last_order != k.awaited.after || rule_now() > k.awaited.until) return k.awaited.name.clear();
        name = k.awaited.name;
    }
    std::optional<Level> l = name == "last" ? k.levels.usual() : k.levels.find(name);
    if (!l && name != "last") l = k.levels.named(name);
    if (!l || !l->ready) {
        if (!k.levels.looked()) return;
        std::string here;
        if (!l) for (const Level& x : k.levels.all()) if (x.ready) here += (here.empty() ? "; here: " : ", ") + typed(x);
        const std::lock_guard<std::mutex> lock(k.mu);
        if (!k.awaited.told && name != "last" && k.awaited.who.kind != Who::Download) k.says.push_back({true, l ? typed(*l) + " not loaded: " : std::string("no model "), "", l ? l->problem : "'" + name + "' installed", here, l && !l->api.empty() ? std::function<void()>([api = l->api] { console::hint("try: bfuzed download " + api); }) : nullptr});
        k.awaited.told = true;
        k.poke();
        return;
    }
    Who who;
    {
        const std::lock_guard<std::mutex> lock(k.mu);
        if (k.awaited.name != name) return;
        k.awaited.name.clear();
        who = k.awaited.who;
    }
    if (const Result r = load(l->id, When::Idle, who); r.is == Result::Refused) console::warn("%s not loaded (%s): %s\n", console::ours(typed(*l)), console::ours(r.code), r.message.c_str());
}

Keeper::Result Keeper::wait(uint64_t order, Conn& who) {
    Impl& k = *p_;
    bool left = false;
    who.on_gone([&] {
        const std::lock_guard<std::mutex> lock(k.mu);
        left = true;
        k.settled.notify_all();
    });
    Result r;
    {
        Impl::Lock lock(k.mu);
        k.settled.wait_for(lock, std::chrono::duration<double>(kOneLoad), [&] { return left || (k.outcome.count(order) > 0 && !k.dirty && !k.telling) || order > k.last_order; });
        const auto at = k.outcome.find(order);
        r = at != k.outcome.end() ? at->second : refused("replaced", "Nobody has waited for it.");
    }
    who.on_gone({});
    return r;
}

Keeper::Status Keeper::status() const {
    const std::lock_guard<std::mutex> lock(p_->mu);
    return p_->status(true);
}

bool Keeper::ask_engine(const std::string& path, const std::string& json, int timeout_ms, Engine::Reply& r) {
    int port = 0;
    std::string key;
    {
        const std::lock_guard<std::mutex> lock(p_->mu);
        if (p_->at != Impl::At::Serving) return false;
        port = p_->engine->port(), key = p_->engine->key();
    }
    return ask_engine_at(port, key, path, json, timeout_ms, r);
}

// ---------------------------------------------------------------------------------------------------------------------
// Begin and end
// ---------------------------------------------------------------------------------------------------------------------

void Keeper::start() {
    Impl& k = *p_;
    k.refresh();
    std::string note, interrupted, at_start;
    if (!k.opt.state.empty()) {
        const Json j = read_own_json(k.opt.state, note);
        if (const Json* s = j.get("starting"); s && s->is_str()) interrupted = s->s;
    }
    {
        const std::lock_guard<std::mutex> lock(k.mu);
        at_start = k.rules.at_start;
        if (!k.thread.joinable()) k.thread = std::thread([&k] { k.run(); });
    }
    if (!interrupted.empty()) {                               // whatever happened then: not again, and not without somebody who sees it
        k.remember("");
        if (at_start.empty()) return;
        const std::optional<Level> l = k.levels.find(interrupted);
        console::warn("The last start ended while loading %s; it is not loaded automatically this time.\n", console::ours(l ? typed(*l) : interrupted));
        if (k.opt.interrupted) k.opt.interrupted(interrupted);
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(k.mu);
        k.awaited = {at_start, {Who::Start, ""}, rule_now() + rule_time(kComes), k.last_order, false};
    }
    load_awaited();
}

void Keeper::stop() {
    Impl& k = *p_;
    {
        const std::lock_guard<std::mutex> lock(k.mu);
        if (!k.stopping) {
            k.stopping = true;
            k.settle(k.want.order, refused("server_stopping", kEnding));
            k.refuse_all(Impl::everybody, 503, "server_stopping", kEnding, 30);
            for (auto& [by, h] : k.holds) k.timers.cancel(h.timer);
            k.poke();
        }
    }
    if (k.thread.joinable()) k.thread.join();
    const std::lock_guard<std::mutex> lock(k.mu);
    k.timers.cancel(k.idle_timer), k.timers.cancel(k.turn_timer), k.timers.cancel(k.force_timer);
}

// ---------------------------------------------------------------------------------------------------------------------
// The calls
// ---------------------------------------------------------------------------------------------------------------------

namespace {
bool read_when(Asked& a, When& when) {
    const std::string s = a.text("when");
    if (!s.empty() && s != "idle" && s != "now") return a.refuse(400, "invalid_value", "\"when\" is \"idle\" or \"now\".", "when"), false;
    when = s == "idle" ? When::Idle : s == "now" ? When::Now : When::Ask;
    return true;
}

int status_of(const std::string& code) { return code == "model_not_found" || code == "nothing_loads" ? 404 : code == "model_incomplete" || code == "invalid_settings" || code == "replaced" || code == "paused" ? 409 : 503; }

}  // namespace

std::vector<Route> Keeper::routes() {
    // What came of it. `done`, `under_way`: the words of the state then.
    const auto answer = [this](Asked& a, Result r, const char* done, const char* under_way, bool wait_for_it) {
        if (r.is == Result::Busy) return a.refuse(409, "busy", requests_text(static_cast<size_t>(r.running)) + (r.running == 1 ? " is running." : " are running."), {}, JsonObject()("running", r.running)("clients", r.clients));
        if (wait_for_it && r.order && (r.is == Result::Begun || r.is == Result::Waits)) r = wait(r.order, a.conn);
        if (r.is == Result::Refused) return a.refuse(status_of(r.code), r.code, r.message, {}, r.keys.empty() ? JsonObject() : JsonObject()("keys", Raw{r.keys}));
        if (r.is == Result::Waits) return a.reply(JsonObject()("state", r.code.empty() ? "waits" : r.code)("running", r.running), 202);
        a.reply(JsonObject()("state", r.is == Result::Done ? done : under_way), r.is == Result::Done ? 200 : 202);
    };
    const auto load_ = [this, answer](Asked& a, bool fresh) {
        When when;
        if (!read_when(a, when)) return;
        Who who{Who::You, ""};
        std::string id = a.text("model");
        if (id.empty()) id = a.param("model");
        const bool looked = p_->levels.looked(kFirstLook);
        if (!a.who.manages) {                                 // a program may name a model, as it may in a request, and nothing more
            const std::optional<Level> l = p_->levels.named(id, true);
            const std::lock_guard<std::mutex> lock(p_->mu);
            if (!l || !l->by_request || !p_->rules.load_on_request || (!p_->rules.may_change && p_->want.model)) return a.refuse(403, "forbidden", "Requests may not load this model.");
            id = l->id;
            who = {Who::Request, ""};
            when = When::Idle;
            fresh = false;
        } else if (settings && !settings(a, id)) {
            return;
        }
        const Result r = load(id, when, who, fresh);
        if (!looked && r.code == "model_not_found") return a.refuse(503, "looking", kLooking, {}, {}, 5);
        answer(a, r, "ready", "loading", a.flag("wait", !fresh));
    };
    return {
        {"POST", "/v1/load", Right::See, [load_](Asked& a) { load_(a, a.who.manages && a.flag("fresh")); }},
        {"POST", "/v1/reload", Right::Manage, [load_](Asked& a) { load_(a, true); }},
        {"POST", "/v1/load/stop", Right::Manage, [this, answer](Asked& a) { answer(a, stop_loading(), "unloaded", "unloading", false); }},
        {"POST", "/v1/unload", Right::Manage, [this, answer](Asked& a) {
            When when;
            if (read_when(a, when)) answer(a, unload(when, {Who::You, ""}), "unloaded", "unloading", a.flag("wait", true));
        }},
        {"POST", "/v1/pause", Right::Manage, [this, answer](Asked& a) {
            When when;
            if (!read_when(a, when)) return;
            const std::string by = a.text("by").empty() ? "you" : a.text("by");
            if (by != "you" && by != "game" && by != "shortcut") return a.refuse(400, "invalid_value", "\"by\" is \"you\", \"game\" or \"shortcut\".", "by");
            std::optional<double> until = a.number("until");
            if (const std::optional<double> seconds = a.number("for")) until = wall_now() + rule_time(*seconds);
            answer(a, pause(by, a.text("name"), when, until), "paused", "paused", false);
        }},
        {"POST", "/v1/resume", Right::Manage, [this, answer](Asked& a) { answer(a, resume(a.text("by"), a.flag("load", true)), "resumed", "loading", false); }},
        {"POST", "/v1/keep", Right::Manage, [this](Asked& a) { keep(a.flag("on", true)); }},
        {"POST", "/v1/change/now", Right::Manage, [this](Asked& a) { if (!change_now()) a.refuse(404, "nothing_waits", "Nothing waits any more."); }},
        {"POST", "/v1/change/cancel", Right::Manage, [this](Asked& a) { if (!cancel_change()) a.refuse(404, "nothing_waits", "Nothing waits any more."); }},
    };
}

}  // namespace bfuzed
