#include "server/clients_book.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <numeric>

#include "config/option_table.hpp"
#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr size_t kKept = 500, kRecent = 50, kPulse = 300;
constexpr double kEach = 0.25;                                // seconds between two pictures of a topic, unless the engine has sent one
constexpr double kFallen = 3.0;                               // so long what an engine did when it fell can still be asked for
constexpr double kSameEnd = 10.0;                             // the end of an engine and that of its requests are told by several threads: so far apart they still belong together
constexpr double kWaits = 0.3;                                // shorter waits are not shown as such: every request waits for a moment
constexpr double kNews = 3.0;                                 // so long the engine has to say how a request has ended after its answer has gone out; it comes within milliseconds
constexpr int kEnough = 16;                                   // tokens: fewer say nothing about a speed,
constexpr int kLongPrompt = 1000;                             // and fewer of a prompt nothing about the speed of reading: the start counts more
constexpr const char* kStopped = "The engine stopped.";

double num(const Json* j, double otherwise = 0.0) {
    double v = otherwise;
    json_number(j, v);
    return v;
}
int whole(const Json* j, int otherwise = 0) { return static_cast<int>(num(j, otherwise)); }
std::string text(const Json* j) { return j && j->is_str() ? j->s : std::string(); }
std::string grouped(double v) { return console::grouped(static_cast<long long>(v + 0.5)); }
Raw known(double v, int digits = 3) { return {v > 0.0 ? json_text(v, digits) : "null"}; }
Raw as_json(const Json& j) { return {j.type == Json::Null ? "null" : json_dumps(j)}; }
std::string family_of(const std::string& level) { return level.substr(0, level.find('/')); }

// "Paused on this computer." behind "Refused: ". Names keep their capital.
std::string inside(std::string s) {
    for (const char* const word : {"Paused ", "No ", "The ", "This ", "There ", "Loading "})
        if (s.compare(0, std::char_traits<char>::length(word), word) == 0) s[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[0])));
    return s;
}

// The first sentence, as it stands behind something else in a line of the terminal.
std::string in_short(const std::string& text) {
    std::string s = text.substr(0, text.find(". "));
    while (!s.empty() && s.back() == '.') s.pop_back();
    return s == "No model is on this computer yet" ? "no model installed" : inside(s);
}

// 0.052 -> "0.05 s", 1.04 -> "1.0 s", 134.2 -> "134 s"
std::string seconds_text(double seconds) {
    char s[32];
    std::snprintf(s, sizeof(s), "%.*f s", seconds < 0.995 ? 2 : seconds < 99.95 ? 1 : 0, seconds);
    return s;
}

// The word under which a request that was refused stands in the list of those who ask.
std::string reason_of(const std::string& code, const std::string& message) {
    if (code == "context_length_exceeded") return "too_long";
    if (code == "queue_full" || code == "vision_off" || code == "paused") return code;
    if (code == "request_too_large" || code == "too_large") return "too_large";
    if (code == "model_not_found") return "not_here";
    if (code == "not_loaded" || code == "model_load_failed" || code == "waited_too_long" || code == "server_stopping") return "not_loaded";
    if (message.find("image-url-host") != std::string::npos) return "picture_host";
    return "bad_request";
}

// "16:42", by the clock on the wall
std::string clock_text(double t) {
    const std::time_t at = static_cast<std::time_t>(t);
    std::tm a{};
#ifdef _WIN32
    localtime_s(&a, &at);
#else
    localtime_r(&at, &a);
#endif
    char s[8];
    std::strftime(s, sizeof(s), "%H:%M", &a);
    return s;
}

JsonObject go(const char* text, const std::string& to) { return JsonObject()("what", "go")("text", text)("to", to); }
JsonObject call(const char* text, const char* path, const std::string& body = "{}") { return JsonObject()("what", "call")("text", text)("path", path)("body", Raw{body}); }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Begin and end
// ---------------------------------------------------------------------------------------------------------------------

ClientsBook::ClientsBook(Board& board, Timers& timers, std::string file, double write_after, Around around)
    : board_(board), timers_(timers), file_(std::move(file)), write_after_(write_after), around_(std::move(around)) {
    for (Topic* t : {&work_, &recent_, &clients_})
        board_.on_wanted(t->name, [this, t](const std::string&, bool on) {
            {
                const std::lock_guard<std::mutex> lock(mu_);
                t->wanted = on, t->stale = true;
            }
            if (on) show(*t);
        });
    Board::Growing pulse;
    pulse.all = [this](uint64_t& newest) {
        const std::lock_guard<std::mutex> lock(mu_);
        newest = pulse_n_;
        JsonArray output, prefill, rests, failed;
        size_t i = 0;
        for (const Second& s : pulse_) {
            output(as_json(s.output)), prefill(as_json(s.prefill));
            if (s.rest > 0.0) rests(JsonArray()(i)(s.rest));
            if (s.failed) failed(i);
            ++i;
        }
        return JsonObject()("output", output)("prefill", prefill)("rests", rests)("failed", failed)("until", pulse_.empty() ? Raw{"null"} : Raw{json_text(pulse_.back().at)}).str();
    };
    pulse.more = [this](uint64_t behind, uint64_t& newest) {
        const std::lock_guard<std::mutex> lock(mu_);
        newest = pulse_n_;
        if (behind > pulse_n_ || pulse_n_ - behind > pulse_.size()) return std::string();
        JsonArray list;
        for (size_t i = pulse_.size() - static_cast<size_t>(pulse_n_ - behind); i < pulse_.size(); ++i) {
            const Second& s = pulse_[i];
            JsonObject o;
            o("output", as_json(s.output))("prefill", as_json(s.prefill))("at", s.at);
            if (s.rest > 0.0) o("rest", s.rest);
            if (s.failed) o("failed", s.failed);
            list(o);
        }
        return list.str();
    };
    board_.grows("pulse", std::move(pulse));
}

// It outlives the engine: how the last requests ended is told while everything else stops.
ClientsBook::~ClientsBook() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stopped_ = true;
        timers_.cancel(writes_), timers_.cancel(soon_);
        for (Topic* t : {&work_, &recent_, &clients_}) timers_.cancel(t->later);
        for (auto& [n, l] : live_) timers_.cancel(l.closes);
    }
    if (writer_.joinable()) writer_.join();
    write();
}

void ClientsBook::start() {
    if (file_.empty()) return;
    std::string note;
    const Json j = read_own_json(file_, note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    const Json* list = j.get("requests");
    if (!list) return;
    const std::lock_guard<std::mutex> lock(mu_);
    for (const Json& r : list->a)
        if (Past p = from_kept(r); p.n > last_) last_ = p.n, past_.push_back(std::move(p));
    while (past_.size() > kKept) past_.pop_front();
    tick();
    for (const Past& p : past_) seen_before(p);
}

void ClientsBook::keep(bool on) {
    const std::lock_guard<std::mutex> lock(mu_);
    keeps_ = on;
}

// ---------------------------------------------------------------------------------------------------------------------
// Told by the front
// ---------------------------------------------------------------------------------------------------------------------

uint64_t ClientsBook::come(Coming c) {
    uint64_t n = 0;
    bool first = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        first = live_.empty();
        n = ++last_;
        Live& l = live_[n];
        l.n = n;
        l.c = std::move(c);
        l.came = wall_now();
        l.since = rule_now();
        seen(l);
        show_soon();
    }
    if (first) tell_busy();
    changed(clients_);
    return n;
}

void ClientsBook::show_soon() {
    if (!work_.wanted || soon_ || stopped_) return;
    soon_ = timers_.after(kWaits, [this] {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            soon_ = 0;
        }
        changed(work_);
    });
}

void ClientsBook::others_changed() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (std::none_of(live_.begin(), live_.end(), [](const auto& l) { return l.second.passed < 0.0; })) return;
    }
    changed(work_);
}

// The first request may come while the last one is still being told about: what counts is how it is now, and nobody hears the same thing twice.
void ClientsBook::tell_busy() {
    if (!around_.busy) return;
    const std::lock_guard<std::mutex> one(busy_mu_);
    bool now = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        now = !live_.empty();
    }
    if (std::exchange(busy_, now) != now) around_.busy(now);
}

void ClientsBook::passes(uint64_t n, const Level& answers, bool as_asked) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        Live& l = at->second;
        l.model = answers.id;
        l.asked = as_asked ? std::string() : l.c.asked;
        l.passed = rule_now();
    }
    changed(work_);
}

void ClientsBook::waits_again(uint64_t n) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        fell(at->second);
        at->second.passed = -1.0, at->second.begun = false;
    }
    changed(work_);
}

ClientsBook::Past ClientsBook::past_of(const Live& l) const {
    Past p;
    p.n = l.n;
    p.client = l.c.client, p.api = l.c.api, p.device = l.c.device, p.test = l.c.test;
    p.asked = l.asked, p.model = l.model, p.preset = l.c.preset;
    p.ended = wall_now();
    p.seconds = rule_now() - l.since;
    p.waited = l.passed >= 0.0 ? l.passed - l.since : p.seconds;
    p.prompt = std::max(0, l.prompt), p.cached = l.cached;
    p.context = context_;
    if (const Json* rows = picture_.get("running"))           // what the engine has said of it last
        if (const Json* r = rows->get(("r" + std::to_string(l.n)).c_str())) {
            p.prompt = whole(r->get("prompt")), p.cached = whole(r->get("cached"));
            p.output = whole(r->get("output")), p.reasoning = whole(r->get("reasoning"));
            p.speed = num(r->get("speed"));
        }
    return p;
}

void ClientsBook::refused(uint64_t n, const std::string& code, const std::string& message, int status) {
    Past p;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        p = past_of(at->second);
        if (p.model.empty() && !at->second.c.asked.empty()) p.asked = at->second.c.asked;
    }
    p.end = "refused", p.code = code, p.error = message, p.status = status;
    end(n, std::move(p));
}

void ClientsBook::cancelled(uint64_t n) {
    Past p;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        p = past_of(at->second);
    }
    p.end = "cancelled";
    end(n, std::move(p));
}

void ClientsBook::left(uint64_t n) {
    Past p;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        if (at->second.passed >= 0.0) p.n = 0;
        else p = past_of(at->second);
    }
    if (!p.n) return close_later(n, "gone", "", "", 0);
    p.end = "gone";
    end(n, std::move(p));
}

void ClientsBook::answered(uint64_t n, int status) {
    if (status >= 500) close_later(n, "failed", "", "The engine has answered with an error.", status);
    else close_later(n, status >= 400 ? "refused" : "done", "", "", status);
}

void ClientsBook::cut_off(uint64_t n) {
    Past p;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;
        fell(at->second);
        p = past_of(at->second);
    }
    p.end = "failed", p.code = "engine_ended", p.error = kStopped;
    end(n, std::move(p));
}

void ClientsBook::close_later(uint64_t n, const std::string& how, const std::string& code, const std::string& message, int status) {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto at = live_.find(n);
    if (at == live_.end() || at->second.closes || stopped_) return;                                        // the engine has said it already: nearly always
    at->second.closes = timers_.after(kNews, [this, n, how, code, message, status] {
        Past p;
        {
            const std::lock_guard<std::mutex> again(mu_);
            const auto l = live_.find(n);
            if (l == live_.end()) return;
            l->second.closes = 0;
            p = past_of(l->second);
        }
        p.end = how, p.code = code, p.error = message, p.status = status;
        end(n, std::move(p));
    });
}

size_t ClientsBook::queued() const {
    const std::lock_guard<std::mutex> lock(mu_);
    size_t inside = 0, before = 0;
    for (const auto& [n, l] : live_) ++(l.passed >= 0.0 ? inside : before);
    const size_t at_once = static_cast<size_t>(std::max(1, parallel_));
    return before + (inside > at_once ? inside - at_once : 0);
}

std::string ClientsBook::words_of(const Live& l) const {
    const Json* const rows = picture_.get("running");
    const Json* const r = rows ? rows->get(("r" + std::to_string(l.n)).c_str()) : nullptr;
    const int prompt = r ? whole(r->get("prompt")) : std::max(0, l.prompt), read = r ? whole(r->get("read")) : l.cached, output = r ? whole(r->get("output")) : 0;
    if (!l.begun) return "waiting";
    if (!r) return prompt > 0 ? "running, prompt of " + grouped(prompt) + " tokens" : "running";                   // nobody looks, so the engine does not tell how far it is
    if (output > 0) return "generating, " + grouped(output) + " tokens";
    if (prompt <= 0 || read < 0) return "reading its prompt";
    return "reading its prompt, " + std::to_string(static_cast<int>(100.0 * std::min(read, prompt) / prompt)) + "% of " + grouped(prompt) + " tokens";
}

void ClientsBook::fell(const Live& l) {
    const double now = rule_now();
    std::erase_if(fallen_, [&](const auto& f) { return now - f.second.at > kFallen; });
    fallen_.try_emplace(l.n, Fallen{now, (l.c.test && l.c.client != "Benchmark" ? "The test question" : l.c.client.empty() ? "A program" : l.c.client) + ": " + words_of(l)});
}

std::vector<std::string> ClientsBook::running() const {
    const double now = rule_now();
    std::map<uint64_t, std::string> all;
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto& [n, f] : fallen_)
        if (now - f.at <= kFallen) all[n] = f.words;
    for (const auto& [n, l] : live_)
        if (l.passed >= 0.0) all.try_emplace(n, (l.c.test && l.c.client != "Benchmark" ? "The test question" : l.c.client.empty() ? "A program" : l.c.client) + ": " + words_of(l));
    std::vector<std::string> list;
    for (auto& [n, words] : all) list.push_back(std::move(words));
    return list;
}

// ---------------------------------------------------------------------------------------------------------------------
// Told by the keeper: the engine
// ---------------------------------------------------------------------------------------------------------------------

void ClientsBook::engine_ready(const Level& level) {
    const std::lock_guard<std::mutex> lock(mu_);
    model_ = level.id;
    picture_ = Json();
}

void ClientsBook::engine_gone() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [n, l] : live_)
            if (l.passed >= 0.0) fell(l);
        picture_ = Json();
        model_.clear();
    }
    changed(work_);
    write();
}

// It comes a moment after the requests have ended, or before the last of them has.
void ClientsBook::engine_error(const std::string& file) {
    if (file.empty()) return;
    bool any = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        engine_error_ = {rule_now(), file};
        for (auto p = past_.rbegin(); p != past_.rend() && wall_now() - p->ended < kSameEnd; ++p)
            if (p->code == "engine_ended" && p->file.empty()) p->file = file, any = true;
        unsaved_ = unsaved_ || any;
    }
    if (!any) return;
    changed(recent_);
    write_later();
}

void ClientsBook::report(const Json& j) {
    if (const Json* l = j.get("loaded")) {
        const std::lock_guard<std::mutex> lock(mu_);
        parallel_ = whole(l->get("parallel")), context_ = whole(l->get("context"));
    }
    if (const Json* b = j.get("begun")) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (const auto at = live_.find(static_cast<uint64_t>(num(b->get("id")))); at != live_.end())
                at->second.begun = true, at->second.prompt = whole(b->get("prompt")), at->second.cached = whole(b->get("cached")), count_crowd(), at->second.begun_at = crowd_at_, at->second.beside = crowd_;
        }
        changed(work_);
    }
    if (const Json* w = j.get("work")) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            picture_ = *w;
            work_.stale = true;
        }
        show(work_);                                          // (the engine sees to it that these are not too many)
    }
    if (const Json* seconds = j.get("pulse")) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            for (const Json& s : seconds->a) {
                const auto value = [&](const char* key) { const Json* v = s.get(key); return v ? *v : Json(); };
                pulse_.push_back({num(s.get("at")), value("output"), value("prefill"), num(s.get("rest")), whole(s.get("failed"))});
                ++pulse_n_;
            }
            while (pulse_.size() > kPulse) pulse_.pop_front();
        }
        board_.grown("pulse");
    }
    if (const Json* e = j.get("ended")) {
        const uint64_t n = static_cast<uint64_t>(num(e->get("id")));
        Past p;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            const auto at = live_.find(n);
            if (at == live_.end()) return;
            const Live& l = at->second;
            p = past_of(l);
            const double before = std::max(0.0, l.passed - l.since);                                       // in front of the engine: for a model, for its turn
            p.waited = before + num(e->get("waited"));
            p.prompt = whole(e->get("prompt")), p.cached = whole(e->get("cached")), p.output = whole(e->get("output")), p.reasoning = whole(e->get("reasoning"));
            p.prefill_seconds = num(e->get("prefill_seconds")), p.prefill = p.prompt - p.cached >= kLongPrompt ? num(e->get("prefill")) : 0.0, p.output_seconds = num(e->get("output_seconds")), p.speed = num(e->get("speed"));
            p.first = num(e->get("first"));
            if (p.first > 0.0) p.first += before;
            p.end = text(e->get("end")), p.error = text(e->get("error")), p.code = text(e->get("code")), p.status = whole(e->get("status"));
            p.drafted = whole(e->get("drafted")), p.kept = whole(e->get("kept"));
            if (const Json* r = e->get("ran")) p.ran = *r;
            if (const Json* d = e->get("draft")) p.draft = *d;
        }
        end(n, std::move(p));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// It has ended
// ---------------------------------------------------------------------------------------------------------------------

void ClientsBook::count_crowd() {
    const double now = rule_now();
    crowd_ += static_cast<double>(at_once_) * std::max(0.0, now - crowd_at_);
    crowd_at_ = now;
    at_once_ = static_cast<size_t>(std::count_if(live_.begin(), live_.end(), [](const auto& l) { return l.second.begun; }));
}

void ClientsBook::end(uint64_t n, Past p) {
    if (around_.by && !p.model.empty())                       // who has set what it did not bring itself: as it is now, because it can be another one tomorrow
        for (auto& [key, v] : p.ran.o) {
            if (v.type != Json::Obj || v.get("by")) continue;
            const auto [by, from] = !p.preset.empty() && around_.by_preset ? around_.by_preset(family_of(p.model), p.preset, key) : around_.by(family_of(p.model), key);
            if (by.empty()) continue;
            Json word;
            word.type = Json::Str;
            word.s = by;
            v.o.emplace_back("by", word);
            word.s = from;
            if (!from.empty()) v.o.emplace_back("from", word);
        }
    if (p.end == "failed" && p.code != "engine_ended" && around_.fault) p.file = around_.fault(p.model, p.error);    // (an engine that has stopped gets a file of its own: engine_error())
    bool last = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = live_.find(n);
        if (at == live_.end()) return;                        // somebody else was quicker
        timers_.cancel(at->second.closes);
        count_crowd();
        if (at->second.begun && crowd_at_ > at->second.begun_at) p.at_once = std::max(1.0, (crowd_ - at->second.beside) / (crowd_at_ - at->second.begun_at));
        live_.erase(at);
        count_crowd();
        last = live_.empty();
        const bool writes = p.output >= kEnough && p.speed > 0.0, reads = p.prefill > 0.0;
        if (!p.model.empty() && std::exchange(last_model_, p.model) != p.model) last_output_ = last_prefill_ = 0.0;                                // the figures of one model say nothing about another one
        if (writes) last_output_ = p.speed;
        if (reads) last_prefill_ = p.prefill;
        if (!p.test) {
            Best& b = best_[p.model];
            if (writes) b.output = std::max(b.output, p.speed);
            if (reads) b.prefill = std::max(b.prefill, p.prefill);
        }
        if (p.code == "engine_ended" && rule_now() - engine_error_.at < kSameEnd) p.file = engine_error_.file;
        past_.push_back(p);
        if (past_.size() > kKept) past_.pop_front();
        unsaved_ = true;
    }
    if (p.end == "refused" && !p.test) {
        const Refusal r = refusal_of(p);
        note_refusal(p.client, p.api, p.device, r.reason, r.text, r.keys);
    }
    if (around_.finished) {
        FinishedRequest f;
        f.ended = p.ended, f.model = p.model, f.client = p.client, f.api = p.api, f.end = p.end, f.test = p.test;
        f.prompt = static_cast<uint64_t>(std::max(0, p.prompt)), f.cached = static_cast<uint64_t>(std::max(0, p.cached)), f.output = static_cast<uint64_t>(std::max(0, p.output)), f.reasoning = static_cast<uint64_t>(std::max(0, p.reasoning));
        f.drafted = static_cast<uint64_t>(std::max(0, p.drafted)), f.kept = static_cast<uint64_t>(std::max(0, p.kept));
        f.waited = p.waited, f.prefill_seconds = p.prefill_seconds, f.output_seconds = p.output_seconds, f.at_once = p.at_once;
        around_.finished(f);
    }
    say(p);
    changed(work_), changed(recent_);
    write_later();
    if (last) tell_busy();
}

ClientsBook::Refusal ClientsBook::refusal_of(const Past& p) {
    Refusal r{reason_of(p.code, p.error), p.error, {}};
    JsonArray keys;
    if (r.reason == "too_long") {
        if (p.prompt > 0 && p.context > 0) r.text = grouped(p.prompt) + " tokens, but the context length is " + grouped(p.context) + ".";
        int next = 32768;
        while (next <= p.prompt + 1024 && next < (1 << 20)) next *= 2;
        if (p.prompt > 0 && !p.model.empty())
            keys(call(("Set " + (next < 1048576 ? std::to_string(next / 1024) + "K" : "1M")).c_str(), "/v1/settings", JsonObject()("model", family_of(p.model))("set", JsonObject()("max-seq", next)).str()));
        else keys(go("Context length", "#settings/max-seq"));
    } else if (r.reason == "queue_full") {
        if (const size_t is = r.text.find(" queued already"); is != std::string::npos) r.text = r.text.substr(0, r.text.find(' ')) + (r.text[0] == '1' && r.text[1] == ' ' ? " request was" : " requests were") + " queued already.";
        keys(go("Parallel requests", "#settings/parallel"));
    } else if (r.reason == "vision_off") {
        r.text = "The request holds an image, but Vision is off.";
        keys(go("Turn on", "#settings/vision"));
    } else if (r.reason == "picture_host") {
        r.text = "It named an image by its web address, and that host is not allowed for other devices.";
        keys(go("Allowed hosts", "#settings/image-url-host"));
    } else if (r.reason == "paused") {
        keys(call("Resume", "/v1/resume"));
    } else if (r.reason == "not_here") {
        keys(go("Models", "#models"));
    } else if (r.reason == "not_loaded" && p.code == "not_loaded") {
        keys(call("Load", "/v1/load", "{\"wait\":false}"));
    }
    r.keys = keys.str();
    return r;
}

// "#12 Open WebUI: prompt 12,345 (12,000 cached) at 8,200 tok/s, output 403 at 414 tok/s, first token 0.15 s, total 1.2 s". In the clean copy without the client, and a refusal by its reason alone: the words of
// one may repeat what stands in the request.
void ClientsBook::say(const Past& p) const {
    const std::string who = p.test && p.client != "Benchmark" ? std::string("Try it") : shown(p.client), whose = who.empty() ? "" : " " + who;
    const unsigned long long n = p.n;
    if (p.end == "refused") {
        std::string why = reason_of(p.code, p.error);
        std::replace(why.begin(), why.end(), '_', ' ');
        const std::string status = p.status > 0 ? std::to_string(p.status) + ", " : "refused, ", words = p.code == "model_not_found" && !p.asked.empty() ? "model '" + p.asked + "' not found" : in_short(refusal_of(p).text);
        return console::say("#%llu%s: %s\n", n, console::left_out(whose), console::instead(status + (words.empty() ? why : words), status + why));
    }
    if (p.end == "failed" && p.code == "engine_ended") return console::say("#%llu%s: cut off, the engine stopped\n", n, console::left_out(whose));                                   // the end of the engine is the error, and is told as one
    if (p.end == "failed") {
        const console::Together with_its_file;
        console::problem("#%llu%s: %d, %s\n", n, console::left_out(whose), p.status > 0 ? p.status : 500, console::reason(inside(p.error)));
        fault::offered(p.file);
        return;
    }
    const bool full = p.end != "cancelled" && p.end != "gone";
    std::string s = p.end == "cancelled" ? "cancelled" : p.end == "gone" ? "client disconnected" : "";
    const auto more = [&s](const std::string& piece) { s += (s.empty() ? "" : ", ") + piece; };
    const auto at = [](double speed) { return speed > 0.0 ? " at " + (speed < 100.0 ? json_text(speed, 1) : grouped(speed)) + " tok/s" : std::string(); };
    if (full || p.prompt > 0) more("prompt " + grouped(p.prompt) + (p.cached > 0 ? " (" + grouped(p.cached) + " cached)" : "") + (full ? at(p.prefill) : ""));
    if (p.output > 0) more("output " + grouped(p.output) + (full ? at(p.speed) : ""));
    if (full && p.first > 0.0) more("first token " + seconds_text(p.first));
    if (full) more("total " + seconds_text(p.seconds));
    if (p.end == "length" || p.end == "context") more(p.end == "length" ? "length limit" : "context full");
    console::say("#%llu%s: %s\n", n, console::left_out(whose), console::ours(s));
}

// ---------------------------------------------------------------------------------------------------------------------
// Who asks
// ---------------------------------------------------------------------------------------------------------------------

void ClientsBook::tick() {
    const int64_t now = static_cast<int64_t>(wall_now() / 60.0);
    if (now == minute_) return;
    const auto passed = [&](std::array<uint32_t, 60>& counts) {
        if (now < minute_ || now - minute_ >= 60) return counts.fill(0);                                   // (the clock on the wall was set back)
        for (int64_t m = minute_ + 1; m <= now; ++m) counts[static_cast<size_t>(m % 60)] = 0;
    };
    const auto none = [](const std::array<uint32_t, 60>& counts) { return std::all_of(counts.begin(), counts.end(), [](uint32_t c) { return c == 0; }); };
    for (auto s = seen_.begin(); s != seen_.end();) {
        passed(s->second.counts);
        for (auto& [reason, r] : s->second.refused) passed(r.counts);
        std::erase_if(s->second.refused, [&](const auto& r) { return none(r.second.counts); });
        s = none(s->second.counts) && s->second.refused.empty() ? seen_.erase(s) : std::next(s);
    }
    minute_ = now;
}

void ClientsBook::seen(const Live& l) {
    if (l.c.test) return;
    tick();
    Seen& s = seen_[l.c.client];
    s.api = l.c.api, s.device = l.c.device, s.last = l.came;
    ++s.counts[static_cast<size_t>(minute_ % 60)];
}

void ClientsBook::seen_before(const Past& p) {
    const int64_t minute = static_cast<int64_t>(p.ended / 60.0);
    if (p.test || minute > minute_ || minute_ - minute >= 60) return;
    Seen& s = seen_[p.client];
    s.api = p.api, s.device = p.device, s.last = p.ended - p.seconds;
    ++s.counts[static_cast<size_t>(minute % 60)];
    if (p.end != "refused") return;
    const Refusal why = refusal_of(p);
    Refusals& r = s.refused[why.reason];
    ++r.counts[static_cast<size_t>(minute % 60)];
    r.last = p.ended, r.text = why.text, r.keys = why.keys;
}

void ClientsBook::note_refusal(const std::string& client, const std::string& api, const std::string& device, const std::string& reason, const std::string& why, const std::string& keys) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        tick();
        if (seen_.size() > 200 && !seen_.count(client)) return;                                            // somebody makes up names
        Seen& s = seen_[client];
        if (s.api.empty()) s.api = api;
        if (s.device.empty()) s.device = device;
        Refusals& r = s.refused[reason];
        ++r.counts[static_cast<size_t>(minute_ % 60)];
        r.last = wall_now(), r.text = why, r.keys = keys;
    }
    changed(clients_);
}

void ClientsBook::turned_away(const HttpRequest& req, const Caller& who, const Denied& why, const std::string& client, const std::string& address) {
    if (why.reason.empty()) return;
    const std::string name = !client.empty() ? shown(client) : !who.device.empty() ? "A program on " + who.device : "A program", origin = req.header("origin");
    const auto secret = [](const char* text) { return JsonObject()("what", "secret")("text", text)("which", "key"); };
    std::string text = why.message;
    JsonArray keys;
    if (why.reason == "no_key") text = name + " sends no API key.", keys(secret("Copy the key"));
    else if (why.reason == "wrong_key") text = name + " sends a wrong API key.", keys(secret("Copy the key"));
    else if (why.reason == "too_many_tries") text = (who.device.empty() ? name : who.device) + " sent a wrong API key too often." + (why.retry_after > 0 ? " It can try again at " + clock_text(wall_now() + why.retry_after + 59.0) + "." : ""), keys(secret("Copy the key"));
    else if (why.reason == "website") {
        text = "The website " + origin + " may not use this server.";
        if (const std::string body = around_.allow_website ? around_.allow_website(origin) : std::string(); !body.empty()) keys(call("Allow this website", "/v1/server/access", body));
    } else if (why.reason == "name") {
        const std::string host = req.header("host");
        text = name + " asks for this server under the name " + host.substr(0, host.rfind(':')) + ", which it does not know.";
        if (const std::string body = around_.allow_website ? around_.allow_website("http://" + host) : std::string(); !body.empty()) keys(call("Allow this name", "/v1/server/access", body));
    } else if (why.reason == "https") {
        if (!address.empty()) keys(JsonObject()("what", "copy")("text", "Copy the address")("value", address));
    } else if (why.reason == "too_large") {
        keys(go("Raise the limit", "#settings/max-payload-mib"));
    } else if (why.reason == "closed") {
        text = name + " comes from outside, but the server is for this computer only.";
        keys(go("Network access", "#api/network"));
    }
    const std::string api = req.path.find("/messages") != std::string::npos ? "messages" : req.path.find("/responses") != std::string::npos ? "responses" : req.path.find("/embeddings") != std::string::npos ? "embeddings" : "chat";
    note_refusal(!client.empty() ? client : why.reason == "website" ? origin : who.device, api, who.device, why.reason, text, keys.str());
}

void ClientsBook::renamed() { changed(work_), changed(recent_), changed(clients_); }

// ---------------------------------------------------------------------------------------------------------------------
// The topics
// ---------------------------------------------------------------------------------------------------------------------

void ClientsBook::changed(Topic& t) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        t.stale = true;
        if (!t.wanted || t.later || stopped_) return;
        if (const double wait = t.told + kEach - rule_now(); wait > 0.0) {
            t.later = timers_.after(wait, [this, &t] {
                {
                    const std::lock_guard<std::mutex> again(mu_);
                    t.later = 0;
                }
                show(t);
            });
            return;
        }
    }
    show(t);
}

void ClientsBook::show(Topic& t) {
    const std::lock_guard<std::mutex> one(show_mu_);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!t.wanted || !t.stale || stopped_) return;
        t.stale = false;
        t.told = rule_now();
    }
    const bool work = &t == &work_;
    std::string all = work ? work_json(true) : &t == &recent_ ? recent_json() : clients_json(), others = work ? work_json(false) : std::string();
    if (others == all) others.clear();
    board_.put(t.name, std::move(all), std::move(others));
}

std::string ClientsBook::work_json(bool manages) {
    const Statistics::Today today = around_.today ? around_.today() : Statistics::Today();
    std::map<uint64_t, Live> live;
    Json picture;
    int parallel = 0;
    double last_output = 0.0, last_prefill = 0.0;
    Best best;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        live = live_, picture = picture_, parallel = parallel_;
        if (model_.empty() || model_ == last_model_) last_output = last_output_, last_prefill = last_prefill_;
        if (const auto b = best_.find(model_); b != best_.end()) best = b->second;
    }
    const auto whose = [&](JsonObject& o, const Live& l) {
        o("client", text_or_null(manages ? shown(l.c.client) : ""))("asked", text_or_null(manages ? l.asked : ""))("device", text_or_null(manages ? l.c.device : ""))("test", l.c.test)("api", l.c.api)("started", l.came);
    };
    JsonObject running, queued;
    const double now_is = rule_now();
    double writes = 0.0;                                      // the speeds of all that are shown, together
    bool soon = false, each_known = true, reads_long = false;
    for (const auto& [n, l] : live) {
        const std::string id = "r" + std::to_string(n);
        const Json *r = picture.get("running"), *q = picture.get("queued");
        r = r ? r->get(id.c_str()) : nullptr, q = q ? q->get(id.c_str()) : nullptr;
        JsonObject o;
        whose(o, l);
        const bool in_front = l.passed < 0.0, long_enough = now_is - (in_front ? l.since : l.passed) >= kWaits;
        soon = soon || (!long_enough && (in_front || q));
        if (in_front && !long_enough) continue;
        if (in_front || (q && !l.begun && long_enough)) {     // in front of the engine, or queued in it
            const auto [reason, why] = in_front && l.c.why ? l.c.why() : std::pair<std::string, std::string>();
            const std::string because = in_front ? reason : text(q->get("reason"));
            const std::string words = in_front ? why : because == "parallel" ? std::to_string(parallel) + (parallel == 1 ? " is running" : " are running") : because == "ram" ? "RAM" : "VRAM";
            if (because.empty()) continue;                    // it goes on at this very moment
            o("prompt", q ? as_json(*q->get("prompt")) : l.prompt >= 0 ? Raw{std::to_string(l.prompt)} : Raw{"null"})("reason", because)("text", words);
            queued(id, o);
            continue;
        }
        if (r) {
            for (const auto& [key, value] : r->o)
                if (key != "api" && key != "started") o(key, as_json(value));
            const double speed = num(r->get("speed"));
            const bool reads = text(r->get("phase")) == "prefill";
            writes += speed, each_known = each_known && (speed > 0.0 || reads);
            const bool is_long = whole(r->get("prompt")) - whole(r->get("cached")) >= kLongPrompt;
            reads_long = reads_long || (reads && is_long);
            if (!reads && is_long && num(r->get("prefill")) > 0.0) last_prefill = num(r->get("prefill"));                             // it writes: its own prompt is the last one that was read, not that of a request that has ended
        } else {                                              // it has only just begun: the engine's next picture says more
            o("phase", "prefill")("prompt", l.prompt >= 0 ? Raw{std::to_string(l.prompt)} : Raw{"null"})("cached", l.cached)("read", l.begun ? Raw{std::to_string(l.cached)} : Raw{"null"});
            o("output", 0)("reasoning", 0)("speed", nullptr)("left", nullptr)("can_answer", false);
        }
        running(id, o);
    }
    if (soon) {
        const std::lock_guard<std::mutex> lock(mu_);
        show_soon();
    }
    const Json* now = picture.get("speed");
    const bool runs = !running.empty();
    JsonObject speed;                                         // of the requests that stand there: they add up to it. While one of them has only just begun, that of the engine
    speed("output", runs && writes > 0.0 && each_known ? known(writes, 1) : runs && now && now->get("output") ? as_json(*now->get("output")) : Raw{"null"})("prefill", reads_long && now && now->get("prefill") ? as_json(*now->get("prefill")) : Raw{"null"});
    speed("last_output", known(last_output, 1))("last_prefill", known(last_prefill, 1))("best_output", known(best.output, 1))("best_prefill", known(best.prefill, 1));
    JsonObject o;
    o("parallel", parallel > 0 ? Raw{std::to_string(parallel)} : Raw{"null"})("today", JsonObject()("requests", today.requests)("output", today.output)("refused", today.refused));
    return o("running", running)("queued", queued)("speed", speed).str();
}

JsonObject ClientsBook::to_json(const Past& p) const {
    std::string text = p.end == "done" ? "Done." : p.end == "tool" ? "Tool call." : p.end == "gone" ? "The client closed the connection." : p.end == "cancelled" ? "Cancelled by you." : "";
    if (p.end == "context") text = p.context > 0 ? "The context is full: " + grouped(p.context) + " tokens." : "The context is full.";
    if (p.end == "refused") text = "Refused: " + inside(p.error);
    if (p.end == "failed") text = p.code == "engine_ended" ? "Cut off: the engine stopped." : "Failed: " + p.error;
    if (p.end == "length") {
        const Json* const most = p.ran.get("max-tokens");
        const double n = most ? num(most->get("value")) : 0.0;
        text = "Length limit" + (n > 0.0 ? ": Max tokens " + grouped(n) + (most->get("by") && most->get("by")->s == "client" ? " of the client." : ".") : ".");
    }
    JsonObject o;
    o("order", p.n)("client", text_or_null(shown(p.client)))("api", p.api)("asked", text_or_null(p.asked))("model", text_or_null(p.model))("ended", p.ended)("seconds", p.seconds)("waited", p.waited);
    o("prompt", p.prompt)("cached", p.cached)("prefill_seconds", known(p.prefill_seconds))("prefill", known(p.prefill, 1))("first", known(p.first));
    o("output", p.output)("reasoning", p.reasoning)("output_seconds", known(p.output_seconds))("speed", known(p.speed, 1));
    o("end", p.end)("text", text)("error", text_or_null(p.error))("file", text_or_null(p.file))("test", p.test)("device", text_or_null(p.device));
    if (p.end == "refused") o("reason", reason_of(p.code, p.error));
    return o;
}

std::string ClientsBook::recent_json() const {
    std::vector<Past> last;
    uint64_t order = 0;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        last.assign(past_.size() > kRecent ? past_.end() - static_cast<std::ptrdiff_t>(kRecent) : past_.begin(), past_.end());
        order = past_.empty() ? 0 : past_.back().n;
    }
    JsonObject requests;
    for (auto p = last.rbegin(); p != last.rend(); ++p) requests("r" + std::to_string(p->n), to_json(*p));
    return JsonObject()("order", order)("requests", requests).str();
}

std::string ClientsBook::clients_json() {
    std::map<std::string, Seen> all;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        tick();
        all = seen_;
    }
    const auto sum = [](const std::array<uint32_t, 60>& c) { return std::accumulate(c.begin(), c.end(), uint32_t{0}); };
    JsonObject seen;
    for (const auto& [client, s] : all) {
        const std::string name = shown(client);
        JsonObject refused;
        for (const auto& [reason, r] : s.refused) {
            const uint32_t n = sum(r.counts);
            refused(reason, JsonObject()("count", n)("last", r.last)("text", reason == "paused" ? "Refused while paused: " + std::to_string(n) + (n == 1 ? " request." : " requests.") : r.text)("keys", Raw{r.keys}));
        }
        seen(client, JsonObject()("name", name == client ? Raw{"null"} : Raw{json_text(name)})("last", s.last > 0.0 ? Raw{json_text(s.last)} : Raw{"null"})("requests", sum(s.counts))("device", text_or_null(s.device))("api", s.api)("refused", refused));
    }
    return JsonObject()("seen", seen).str();
}

// ---------------------------------------------------------------------------------------------------------------------
// Asked by routes
// ---------------------------------------------------------------------------------------------------------------------

void ClientsBook::list(Asked& a) const {
    const uint64_t before = std::strtoull(a.param("before").c_str(), nullptr, 10);
    const std::string client = a.param("client"), ends = "," + a.param("end") + ",", model = a.param("model"), most = a.param("limit");
    const bool by_client = a.req.query.find("client=") != std::string::npos;
    const size_t limit = most.empty() ? 100 : std::clamp<size_t>(std::strtoull(most.c_str(), nullptr, 10), 1, kKept);
    std::vector<Past> all;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        all.assign(past_.rbegin(), past_.rend());
    }
    JsonObject requests;
    size_t n = 0;
    bool more = false;
    for (const Past& p : all) {
        if ((before && p.n >= before) || (ends.size() > 2 && ends.find("," + p.end + ",") == std::string::npos) || (!model.empty() && p.model != model)) continue;
        if (by_client && (p.client.empty() ? "-" : shown(p.client)) != client) continue;
        if (n == limit) {
            more = true;
            break;
        }
        ++n;
        requests("r" + std::to_string(p.n), to_json(p));
    }
    a.reply(JsonObject()("requests", requests)("more", more));
}

void ClientsBook::one(Asked& a) const {
    std::optional<Past> found;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const Past& p : past_)
            if (a.rest == "r" + std::to_string(p.n)) found = p;
    }
    if (!found) return a.refuse(404, "unknown_request", "This request is not in the list any more.");
    const Past& p = *found;
    const config::Family family = config::family_of(family_of(p.model));
    JsonArray ran;
    const auto put = [&](const std::string& key, const Json& v) {
        const config::Option* const o = config::option(key);
        const Json* const value = v.get("value");
        if (!value) return;
        const std::string title = o ? o->title : key == "thinking-temperature" ? "Reasoning temperature" : key;
        const std::string by = text(v.get("by"));
        ran(JsonObject()("key", key)("title", title)("text", o ? config::value_text(*o, family, *value) : value->is_str() ? value->s : json_dumps(*value))("by", by.empty() ? "auto" : by)("from", text_or_null(text(v.get("from")))));
    };
    for (const config::Option& o : config::options())         // in the order of the settings
        if (const Json* v = p.ran.get(o.key)) put(o.key, *v);
    for (const auto& [key, v] : p.ran.o)
        if (!config::option(key)) put(key, v);
    JsonArray keys;
    if (p.end == "context" || (p.end == "refused" && reason_of(p.code, p.error) == "too_long")) keys(go("Raise it", "#settings/max-seq"));
    if (const Json* most = p.end == "length" ? p.ran.get("max-tokens") : nullptr; most && text(most->get("by")) != "client") keys(go("Change it", "#settings/max-tokens"));
    a.reply(to_json(p)("ran", ran)("draft", as_json(p.draft))("keys", keys));
}

bool ClientsBook::cancel(const std::string& id, uint64_t& in_engine) const {
    std::function<void()> f;
    in_engine = 0;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [n, l] : live_) {
            if (id != "r" + std::to_string(n)) continue;
            if (l.passed >= 0.0) in_engine = n;
            else f = l.c.cancel;
        }
    }
    if (f) f();
    return static_cast<bool>(f);
}

void ClientsBook::cancel_waiting() const {
    std::vector<std::function<void()>> all;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [n, l] : live_)
            if (l.passed < 0.0 && l.c.cancel) all.push_back(l.c.cancel);
    }
    for (const auto& f : all) f();
}

// ---------------------------------------------------------------------------------------------------------------------
// What is kept
// ---------------------------------------------------------------------------------------------------------------------

Json ClientsBook::to_kept(const Past& p) {
    Json j;
    std::string err;
    JsonObject o;
    o("n", p.n)("client", p.client)("api", p.api)("device", p.device)("asked", p.asked)("model", p.model)("test", p.test)("ended", p.ended)("seconds", p.seconds)("waited", p.waited);
    o("prefill_seconds", p.prefill_seconds)("prefill", p.prefill)("first", p.first)("output_seconds", p.output_seconds)("speed", p.speed);
    o("prompt", p.prompt)("cached", p.cached)("output", p.output)("reasoning", p.reasoning)("context", p.context)("end", p.end)("error", p.error)("code", p.code)("file", p.file)("ran", as_json(p.ran))("draft", as_json(p.draft));
    json_parse(o.str(), j, err);
    return j;
}

ClientsBook::Past ClientsBook::from_kept(const Json& j) {
    Past p;
    p.n = static_cast<uint64_t>(num(j.get("n")));
    p.client = text(j.get("client")), p.api = text(j.get("api")), p.device = text(j.get("device")), p.asked = text(j.get("asked")), p.model = text(j.get("model"));
    json_bool(j.get("test"), p.test);
    p.ended = num(j.get("ended")), p.seconds = num(j.get("seconds")), p.waited = num(j.get("waited")), p.prefill_seconds = num(j.get("prefill_seconds")), p.prefill = num(j.get("prefill"));
    p.first = num(j.get("first")), p.output_seconds = num(j.get("output_seconds")), p.speed = num(j.get("speed"));
    p.prompt = whole(j.get("prompt")), p.cached = whole(j.get("cached")), p.output = whole(j.get("output")), p.reasoning = whole(j.get("reasoning")), p.context = whole(j.get("context"));
    p.end = text(j.get("end")), p.error = text(j.get("error")), p.code = text(j.get("code")), p.file = text(j.get("file"));
    if (const Json* r = j.get("ran")) p.ran = *r;
    if (const Json* d = j.get("draft")) p.draft = *d;
    return p;
}

void ClientsBook::write_later() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (file_.empty() || !keeps_ || writes_ || stopped_) return;
    writes_ = timers_.after(write_after_, [this] {
        const std::lock_guard<std::mutex> again(mu_);
        writes_ = 0;
        if (stopped_) return;
        if (writer_.joinable()) writer_.join();               // (it ended minutes ago)
        writer_ = std::thread([this] { write(); });           // the drive may be slow, and others wait for the thread of the timers
    });
}

void ClientsBook::write() {
    std::deque<Past> all;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (file_.empty() || !keeps_ || !unsaved_) return;
        unsaved_ = false;
        all = past_;
    }
    std::string text = "{\"version\":1,\"requests\":[";
    for (size_t i = 0; i < all.size(); ++i) text += (i ? ",\n" : "\n") + json_dumps(to_kept(all[i]));
    std::string err;
    if (!write_whole(file_, text + "\n]}\n", err)) {
        console::detail("%s\n", console::reason(err));
        const std::lock_guard<std::mutex> lock(mu_);
        unsaved_ = true;
    }
}

}  // namespace bfuzed
