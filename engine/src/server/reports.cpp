#include "server/reports.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <utility>

#include "serve/api_json.hpp"
#include "server/secrets.hpp"
#include "server/timers.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace fs = std::filesystem;

namespace bfuzed {
namespace {
constexpr double kDay = 86400.0;
constexpr double kAskSoon = 7.0 * kDay, kAskAgain = 30.0 * kDay;                    // behind the first "Not now", and behind every other one
constexpr int kDaysBack = 7;                                  // summaries of finished days, and how long something waits
constexpr int kErrorsADay = 5;
constexpr size_t kList = 200, kMonths = 13, kErrorsKept = 400;

constexpr struct { const char* word; ReportKind kind; } kKinds[] = {{"summary", ReportKind::Summary}, {"log", ReportKind::Log}, {"fault", ReportKind::Fault}};
constexpr const char* kStates[] = {"waiting", "sent", "failed", "deleted"};

std::tm local(double time) {
    const std::time_t t = static_cast<std::time_t>(time);
    std::tm r{};
#ifdef _WIN32
    localtime_s(&r, &t);
#else
    localtime_r(&t, &r);
#endif
    return r;
}
std::string text_of(const std::tm& t, const char* form) {
    char b[32];
    return {b, std::strftime(b, sizeof(b), form, &t)};
}
std::string day_of(double time) { return text_of(local(time), "%Y-%m-%d"); }
std::string month_of(double time) { return text_of(local(time), "%Y-%m"); }
double midday(double time, int days) {                        // of the day so many later; midday, so that a day of 23 hours does not count for less than one
    std::tm t = local(time);
    t.tm_mday += days, t.tm_hour = 12, t.tm_min = t.tm_sec = 0, t.tm_isdst = -1;
    return static_cast<double>(std::mktime(&t));
}

fs::path path(const std::string& s) { return {std::u8string(s.begin(), s.end())}; }
std::string words(const Json* j) { return j && j->is_str() ? j->s : std::string(); }
double figure(const Json* j) {
    double v = 0.0;
    json_number(j, v);
    return v;
}
bool flag(const Json* j) {
    bool v = false;
    json_bool(j, v);
    return v;
}
SentReport::State as_of(const SentReport& r, double now) { return r.state == SentReport::Waiting && now - r.made > kDaysBack * kDay ? SentReport::Failed : r.state; }
bool has(const std::vector<std::string>& list, const std::string& what) { return std::find(list.begin(), list.end(), what) != list.end(); }

}  // namespace

const char* word(ReportKind k) { return kKinds[static_cast<int>(k)].word; }

Reports::Reports(Options opt) : opt_(std::move(opt)) {}

double Reports::now() const { return opt_.now ? opt_.now() : wall_now(); }

// ---------------------------------------------------------------------------------------------------------------------
// The file
// ---------------------------------------------------------------------------------------------------------------------

void Reports::read(std::string& note) {
    const Json j = read_own_json(opt_.file, note);
    const std::lock_guard<std::mutex> lock(mu_);
    if (j.type != Json::Obj) return;
    asked_ = figure(j.get("asked")), later_ = static_cast<int>(figure(j.get("later"))), never_ = flag(j.get("never")), seen_ = flag(j.get("seen"));
    if (const std::string c = words(j.get("choice")); !c.empty()) choice_ = c;
    const double t = now();                                   // (a yes of a day that is to come: the clock was set back since)
    since_ = std::min(t, figure(j.get("since"))), all_since_ = std::min(t, figure(j.get("all_since")));
    last_ = words(j.get("last")), failed_ = std::min(t, figure(j.get("failed"))), last_id_ = static_cast<long long>(figure(j.get("last_id")));
    const auto list = [&j](const char* name, std::vector<std::string>& to) {
        if (const Json* l = j.get(name))
            for (const Json& x : l->a)
                if (x.is_str()) to.push_back(x.s);
    };
    list("days", days_), list("errors", errors_);
    if (const Json* l = j.get("numbers"))
        for (const Json& x : l->a) numbers_.push_back({words(x.get("month")), words(x.get("value"))});
    if (const Json* t = j.get("today")) {
        faults_day_ = words(t->get("day"));
        if (const Json* went = t->get("went"))
            for (const auto& [about, n] : went->o) abouts_[about] = static_cast<int>(figure(&n));
    }
    if (const Json* l = j.get("sent"))
        for (const Json& x : l->a) {
            SentReport r;
            r.id = words(x.get("id")), r.day = words(x.get("day")), r.error = words(x.get("error")), r.number = words(x.get("number"));
            r.bytes = static_cast<size_t>(figure(x.get("bytes"))), r.made = figure(x.get("made")), r.by_hand = flag(x.get("by_hand"));
            for (const auto& k : kKinds)
                if (words(x.get("kind")) == k.word) r.kind = k.kind;
            for (int s = 0; s < 4; ++s)
                if (words(x.get("state")) == kStates[s]) r.state = static_cast<SentReport::State>(s);
            if (r.id.size() > 1 && r.id[0] == 'r' && r.id.find_first_not_of("0123456789", 1) == std::string::npos && r.day.size() == 10) sent_.push_back(std::move(r));
        }
}

void Reports::save() {
    tidy();
    JsonArray numbers, sent;
    for (const Number& n : numbers_) numbers(JsonObject()("month", n.month)("value", n.value));
    JsonObject went;
    for (const auto& [about, n] : abouts_) went(about, n);
    for (const SentReport& r : sent_)
        sent(JsonObject()("id", r.id)("day", r.day)("kind", word(r.kind))("state", kStates[r.state])("bytes", r.bytes)("error", text_or_null(r.error))("number", r.number)("made", r.made, 0)("by_hand", r.by_hand));
    JsonObject o;
    o("version", 1)("asked", asked_, 0)("later", later_)("never", never_)("seen", seen_)("choice", choice_)("since", since_, 0)("all_since", all_since_, 0)("numbers", numbers)("days", days_)("errors", errors_);
    o("today", JsonObject()("day", faults_day_)("went", went))("last", text_or_null(last_))("failed", failed_, 0)("last_id", last_id_)("sent", sent);
    std::string err;
    if (!write_whole(opt_.file, o.str() + "\n", err)) console::warn("%s\n", console::reason(err));
}

void Reports::tidy() {
    const double t = now();
    const std::string oldest = day_of(midday(t, -kDaysBack - 3));
    std::erase_if(days_, [&](const std::string& d) { return d < oldest; });
    if (errors_.size() > kErrorsKept) errors_.erase(errors_.begin(), errors_.end() - kErrorsKept);
    for (SentReport& r : sent_)
        if (as_of(r, t) != r.state) r.state = SentReport::Failed, done(r.kind, r.day, r.error);
    std::error_code ec;
    while (sent_.size() > kList) fs::remove(path(path_of(sent_.back())), ec), sent_.pop_back();
    if (numbers_.size() > kMonths) numbers_.resize(kMonths);
    std::tm year_ago = local(t);                              // this month and the twelve before it
    --year_ago.tm_year, year_ago.tm_mday = 1;
    const std::string first = text_of(year_ago, "%Y-%m");
    std::erase_if(numbers_, [&](const Number& n) { return n.month < first; });
}

void Reports::done(ReportKind kind, const std::string& day, const std::string& error) {
    if (kind == ReportKind::Summary && !has(days_, day)) days_.push_back(day);
    if (kind == ReportKind::Fault && !error.empty() && !has(errors_, error)) errors_.push_back(error);
}

// ---------------------------------------------------------------------------------------------------------------------
// What the user has said
// ---------------------------------------------------------------------------------------------------------------------

void Reports::answered(Answer a) {
    const std::lock_guard<std::mutex> lock(mu_);
    asked_ = now();
    later_ = a == Answer::Later ? later_ + 1 : 0;
    never_ = a == Answer::Never;
    save();
}
bool Reports::never() const { const std::lock_guard<std::mutex> lock(mu_); return never_; }
void Reports::set_never(bool on) {
    const std::lock_guard<std::mutex> lock(mu_);
    never_ = on;
    save();
}

bool Reports::ask(const std::string& choice) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const double since = now() - asked_;                      // (below zero: the clock stood wrong when he was asked)
    return choice == "off" && !never_ && (asked_ <= 0.0 || since >= (later_ > 1 ? kAskAgain : kAskSoon) || since < -kDay);
}

void Reports::chosen(const std::string& choice) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (choice == choice_) return;
    if (choice_ == "off") since_ = now();
    if (choice == "all") all_since_ = now();
    if (choice == "off") never_ = true;
    choice_ = choice;
    std::error_code ec;
    std::erase_if(sent_, [&](const SentReport& r) {           // it was never sent, and nobody wants it to be
        const bool gone = r.state == SentReport::Waiting && !r.by_hand && (choice == "off" || (choice == "faults" && r.kind != ReportKind::Fault));
        if (gone) fs::remove(path(path_of(r)), ec);
        return gone;
    });
    save();
}

bool Reports::seen() const { const std::lock_guard<std::mutex> lock(mu_); return seen_; }
void Reports::shown() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!std::exchange(seen_, true)) save();
}

// ---------------------------------------------------------------------------------------------------------------------
// What is to go
// ---------------------------------------------------------------------------------------------------------------------

bool Reports::goes(const SentReport& r, const std::string& choice) const {
    return as_of(r, now()) == SentReport::Waiting && (r.by_hand || choice == "all" || (choice == "faults" && r.kind == ReportKind::Fault));
}

std::vector<Reports::Due> Reports::due(const std::string& choice, const std::vector<Error>& errors, bool fresh_start) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const double t = now();
    const bool faults = choice == "faults" || choice == "all", all = choice == "all";
    std::vector<Due> due;
    if (!fresh_start && failed_ > 0.0 && t - failed_ < kDay) return due;
    for (auto r = sent_.rbegin(); r != sent_.rend(); ++r)     // those that wait, the oldest first
        if (goes(*r, choice)) due.push_back({r->kind, r->day, r->error, r->id});
    const auto on_the_list = [this](ReportKind kind, const std::string& day, const std::string& error) {
        return std::any_of(sent_.begin(), sent_.end(), [&](const SentReport& r) { return r.kind == kind && (kind == ReportKind::Fault ? r.error == error : r.day == day); });
    };
    if (faults) {
        std::vector<Error> fresh;
        for (const Error& e : errors)
            if (e.time >= since_ && t - e.time < kDaysBack * kDay && !has(errors_, e.id) && !on_the_list(ReportKind::Fault, "", e.id)) fresh.push_back(e);
        std::stable_sort(fresh.begin(), fresh.end(), [](const Error& a, const Error& b) { return a.time < b.time; });
        for (const Error& e : fresh) due.push_back({ReportKind::Fault, day_of(e.time), e.id, ""});
    }
    if (all)
        for (int back = kDaysBack; back > 0; --back)
            if (const std::string day = day_of(midday(t, -back)); day >= day_of(all_since_) && !has(days_, day) && !on_the_list(ReportKind::Summary, day, "")) due.push_back({ReportKind::Summary, day, "", ""});
    return due;
}

void Reports::nothing(ReportKind kind, const std::string& day, const std::string& error) {
    const std::lock_guard<std::mutex> lock(mu_);
    done(kind, day, error);
    save();
}

bool Reports::enough(const std::string& about) const {
    const std::lock_guard<std::mutex> lock(mu_);
    if (faults_day_ != day_of(now())) return false;
    int all = 0;
    for (const auto& [what, n] : abouts_) all += n;
    return all >= kErrorsADay || abouts_.count(about);
}

double Reports::until_tomorrow() const {
    const double t = now();
    std::tm next = local(t);
    ++next.tm_mday, next.tm_hour = next.tm_min = next.tm_sec = 0, next.tm_isdst = -1;
    return std::max(1.0, static_cast<double>(std::mktime(&next)) - t);
}

double Reports::until_again() const {
    const std::lock_guard<std::mutex> lock(mu_);
    const double left = failed_ > 0.0 ? failed_ + kDay - now() : 0.0;
    return left > 0.0 ? left : -1.0;
}

// ---------------------------------------------------------------------------------------------------------------------
// A report on its way
// ---------------------------------------------------------------------------------------------------------------------

std::string Reports::number() {
    const std::lock_guard<std::mutex> lock(mu_);
    const std::string month = month_of(now());
    for (const Number& n : numbers_)
        if (n.month == month) return n.value;
    if (candidate_.month != month) candidate_ = {month, opt_.number ? opt_.number() : secrets::random_hex(6)};
    return candidate_.value;
}

std::string Reports::today() const { return day_of(now()); }

std::string Reports::path_of(const SentReport& r) const { return opt_.folder + "/" + r.day + "_" + word(r.kind) + "_" + r.id + ".txt"; }

SentReport* Reports::at(const std::string& id) {
    const auto r = std::find_if(sent_.begin(), sent_.end(), [&](const SentReport& x) { return x.id == id; });
    return r == sent_.end() ? nullptr : &*r;
}

std::string Reports::begin(ReportKind kind, const std::string& day, const std::string& error, const std::string& about, const std::string& number, const std::string& text, bool by_hand, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    SentReport r;
    r.id = "r" + std::to_string(last_id_ + 1);
    r.kind = kind, r.day = day, r.error = error, r.number = number, r.bytes = text.size(), r.made = now(), r.by_hand = by_hand;
    if (!write_whole(path_of(r), text, err)) return {};
    ++last_id_;
    if (std::none_of(numbers_.begin(), numbers_.end(), [&](const Number& n) { return n.value == number; })) numbers_.insert(numbers_.begin(), {month_of(r.made), number});
    if (kind == ReportKind::Fault && !by_hand) {
        if (const std::string today = day_of(r.made); today != faults_day_) faults_day_ = today, abouts_.clear();
        ++abouts_[about];
    }
    if (kind == ReportKind::Fault) seen_ = seen_ || by_hand;
    sent_.insert(sent_.begin(), r);
    save();
    return r.id;
}

void Reports::failed() {
    const std::lock_guard<std::mutex> lock(mu_);
    failed_ = now();
    save();
}

void Reports::ended(const std::string& id, SentReport::State state) {
    const std::lock_guard<std::mutex> lock(mu_);
    SentReport* const r = at(id);
    if (!r) return;
    r->state = state;
    if (state == SentReport::Sent) last_ = day_of(now()), failed_ = 0.0;
    done(r->kind, r->day, r->error);
    save();
}

std::optional<SentReport> Reports::find(const std::string& id) const {
    const std::lock_guard<std::mutex> lock(mu_);
    SentReport* const r = const_cast<Reports*>(this)->at(id);
    return r ? std::optional(*r) : std::nullopt;
}

std::string Reports::sent_for(const std::string& error) const {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const SentReport& r : sent_)
        if (r.kind == ReportKind::Fault && r.error == error && r.state == SentReport::Sent) return r.id;
    return {};
}

std::string Reports::waiting_for(const std::string& error) const {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const SentReport& r : sent_)
        if (r.kind == ReportKind::Fault && r.error == error && as_of(r, now()) == SentReport::Waiting) return r.id;
    return {};
}

bool Reports::copy(const std::string& id, std::string& text) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const SentReport* const r = const_cast<Reports*>(this)->at(id);
    std::string err;
    return r && r->state != SentReport::Deleted && read_whole(path_of(*r), text, err) == FileRead::Yes;
}

std::string Reports::place(const std::string& id) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const SentReport* const r = const_cast<Reports*>(this)->at(id);
    if (!r || r->state == SentReport::Deleted) return {};
    const std::u8string s = path(path_of(*r)).make_preferred().u8string();
    return {s.begin(), s.end()};
}

// ---------------------------------------------------------------------------------------------------------------------
// Taking it back; the topic
// ---------------------------------------------------------------------------------------------------------------------

std::vector<std::string> Reports::numbers() const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> all;
    for (const Number& n : numbers_) all.push_back(n.value);
    return all;
}

void Reports::deleted() {
    const std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    for (SentReport& r : sent_) {
        fs::remove(path(path_of(r)), ec);
        if (r.state == SentReport::Waiting) done(r.kind, r.day, r.error);
        r.state = SentReport::Deleted, r.number.clear();
    }
    numbers_.clear(), candidate_ = {}, failed_ = 0.0;
    save();
}

std::string Reports::json(const std::string& choice, bool may_ask, const std::string& trouble) const {
    const bool asks = may_ask && ask(choice);
    const std::lock_guard<std::mutex> lock(mu_);
    const double t = now();
    JsonArray sent;
    int waiting = 0;
    for (const SentReport& r : sent_) {
        const SentReport::State state = as_of(r, t);
        waiting += state == SentReport::Waiting;
        sent(JsonObject()("id", r.id)("day", r.day)("kind", word(r.kind))("bytes", r.bytes)("state", kStates[state])("error", text_or_null(r.error)));
    }
    return JsonObject()("choice", choice)("ask", asks)("seen", seen_)("sent", sent)("waiting", waiting)("trouble", text_or_null(trouble))("last", text_or_null(last_)).str();
}

}  // namespace bfuzed
