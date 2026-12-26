#include "server/board.hpp"

#include <algorithm>
#include <chrono>
#include <random>
#include <utility>

#include "util/json_out.hpp"

namespace bfuzed {
namespace {
constexpr double kStillWanted = 3.0;                          // a page that is loaded again, or goes from one place to the next, finds its topics alive

const std::vector<TopicKind> kKinds = {
    // name        manage  live   grows
    {"server",     false, false, false}, {"engine",     false, false, false}, {"work",       false, true,  false}, {"pulse",      false, true,  true},
    {"memory",     false, true,  false}, {"readings",   false, true,  false}, {"page",       true,  false, false}, {"glance",     true,  false, false},
    {"notes",      true,  false, false}, {"recent",     true,  false, false}, {"clients",    true,  false, false}, {"library",    true,  false, false},
    {"catalog",    true,  false, false}, {"downloads",  true,  false, false}, {"settings",   true,  false, false}, {"start",      true,  false, false},
    {"update",     true,  false, false}, {"errors",     true,  false, false}, {"studio",     true,  false, false}, {"reports",    true,  false, false}, {"benchmark",  true,  false, false}, {"hardware",   true,  true,  false}, {"log",        true,  true,  true},
};

std::string new_run() {
    std::random_device rd;
    std::string s;
    for (int i = 0; i < 8; ++i) s += "0123456789abcdef"[rd() % 16];
    return s;
}

std::string base_of(const std::string& topic) { return topic.substr(0, topic.find(':')); }
bool is_of(const std::string& topic, const std::string& name) { return topic == name || base_of(topic) == name; }                // "settings:muse-30b" is of "settings", too

}  // namespace

const std::vector<TopicKind>& Board::kinds() { return kKinds; }

const TopicKind* Board::kind(std::string_view topic) {
    const size_t cut = topic.find(':');
    const std::string_view base = topic.substr(0, cut);
    if (cut != std::string_view::npos && base != "settings") return nullptr;
    for (const TopicKind& k : kKinds)
        if (base == k.name) return &k;
    return nullptr;
}

Board::Board(Timers& timers) : timers_(timers), run_(new_run()) {}

// ---------------------------------------------------------------------------------------------------------------------
// Whoever makes a topic
// ---------------------------------------------------------------------------------------------------------------------

void Board::put(const std::string& topic, std::string json, std::string for_others) {
    const std::lock_guard<std::mutex> lock(mu_);
    Topic& t = topics_[topic];
    if (const TopicKind* const k = kind(topic); k && k->live && !t.on) return;
    const bool same = t.json && *t.json == json && (t.others ? *t.others == for_others : for_others.empty());
    if (same) return;
    t.json = std::make_shared<const std::string>(std::move(json));
    t.others = for_others.empty() ? nullptr : std::make_shared<const std::string>(std::move(for_others));
    ++t.n;
    wake(topic);
}

std::string Board::get(const std::string& topic) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto at = topics_.find(topic);
    return at == topics_.end() || !at->second.json ? std::string() : *at->second.json;
}

bool Board::wanted(const std::string& topic) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto at = topics_.find(topic);
    return at != topics_.end() && at->second.on;
}

bool Board::made(const std::string& topic) const {
    const std::lock_guard<std::mutex> lock(mu_);
    if (std::any_of(owners_.begin(), owners_.end(), [&](const Owner& o) { return is_of(topic, o.topic); })) return true;
    const auto at = topics_.find(topic);
    return growing_.count(topic) || (at != topics_.end() && at->second.json);
}

void Board::on_wanted(const std::string& topic, std::function<void(const std::string&, bool)> f) {
    const std::lock_guard<std::mutex> lock(mu_);
    owners_.push_back({topic, std::move(f)});
}

void Board::on_change(const std::vector<std::string>& topics, std::function<void()> f) {
    const std::lock_guard<std::mutex> lock(mu_);
    hearers_.push_back({topics, std::move(f)});
}

void Board::grows(const std::string& topic, Growing from) {
    const std::lock_guard<std::mutex> lock(mu_);
    growing_[topic] = std::move(from);
}

void Board::grown(const std::string& topic) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (const auto at = topics_.find(topic); at != topics_.end() && at->second.readers > 0) wake(topic);
}

void Board::wake(const std::string& topic) {
    for (Reader* r : readers_)
        if (std::find(r->r_.topics.begin(), r->r_.topics.end(), topic) != r->r_.topics.end()) {
            if (std::find(r->fresh_.begin(), r->fresh_.end(), topic) == r->fresh_.end()) r->fresh_.push_back(topic);
            r->woken_.notify_one();
        }
    bool due = false;
    for (Hearer& h : hearers_)
        if (std::any_of(h.topics.begin(), h.topics.end(), [&](const std::string& name) { return is_of(topic, name); })) h.due = due = true;
    if (due && !std::exchange(telling_, true)) timers_.after(0.0, [this] { tell_hearers(); });
}

void Board::tell_hearers() {
    std::vector<const Hearer*> now;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        telling_ = false;
        for (Hearer& h : hearers_)
            if (std::exchange(h.due, false)) now.push_back(&h);
    }
    for (const Hearer* h : now) h->f();
}

// One at a time, and always with what is true now: so the last word an owner hears is the right one, however quickly readers come and go.
void Board::tell(const std::string& topic) {
    const std::lock_guard<std::mutex> one(tell_mu_);
    std::vector<const Owner*> makers;
    bool on = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        on = topics_[topic].on;
        for (const Owner& o : owners_)
            if (is_of(topic, o.topic)) makers.push_back(&o);
    }
    for (const Owner* o : makers) o->f(topic, on);
}

// ---------------------------------------------------------------------------------------------------------------------
// Whoever reads
// ---------------------------------------------------------------------------------------------------------------------

Board::Reader::Reader(Board& board, Reading what) : b_(board), r_(std::move(what)), has_(r_.have) {
    std::vector<std::string> begin;
    {
        const std::lock_guard<std::mutex> lock(b_.mu_);
        b_.readers_.push_back(this);
        for (const std::string& name : r_.topics) {
            Topic& t = b_.topics_[name];
            ++t.readers;
            b_.timers_.cancel(t.later);
            if (!t.on) t.on = true, begin.push_back(name);
            if (b_.growing_.count(name) || (t.json && b_.newer(*this, name, t))) fresh_.push_back(name);
        }
    }
    for (const std::string& name : begin) b_.tell(name);
}

Board::Reader::~Reader() {
    const std::lock_guard<std::mutex> lock(b_.mu_);
    std::erase(b_.readers_, this);
    for (const std::string& name : r_.topics) {
        Topic& t = b_.topics_[name];
        if (--t.readers > 0) continue;
        b_.timers_.cancel(t.later);
        t.later = b_.timers_.after(kStillWanted, [&b = b_, name] {
            {
                const std::lock_guard<std::mutex> again(b.mu_);
                Topic& t = b.topics_[name];
                if (t.readers > 0 || !t.on) return;
                t.on = false;
                if (const TopicKind* k = kind(name); k && k->live) t.json = t.others = nullptr;             // an old figure is worse than none
            }
            b.tell(name);
        });
    }
    b_.gone_.notify_all();
}

bool Board::newer(const Reader& r, const std::string& topic, const Topic& t) const {
    const auto at = r.has_.find(topic);
    return at == r.has_.end() || at->second != t.n;
}

Board::Woken Board::Reader::wait(double most) {
    std::unique_lock<std::mutex> lock(b_.mu_);
    const auto something = [this] { return over_ || bye_ || !fresh_.empty(); };
    if (most <= 0.0) woken_.wait(lock, something);
    else if (!woken_.wait_for(lock, std::chrono::duration<double>(most), something)) return Woken::Time;
    return over_ || (bye_ && fresh_.empty()) ? Woken::Over : Woken::News;
}

std::string Board::Reader::news() {
    struct Word { std::string topic; uint64_t n; std::shared_ptr<const std::string> json; };
    std::vector<Word> words;
    std::vector<std::pair<std::string, Growing>> grow;
    {
        const std::lock_guard<std::mutex> lock(b_.mu_);
        for (const std::string& name : std::exchange(fresh_, {})) {
            if (const auto g = b_.growing_.find(name); g != b_.growing_.end()) {
                grow.emplace_back(name, g->second);
                continue;
            }
            const Topic& t = b_.topics_[name];
            if (!t.json || !b_.newer(*this, name, t)) continue;
            has_[name] = t.n;
            words.push_back({name, t.n, t.others && !r_.manages ? t.others : t.json});
        }
    }
    std::string out;
    for (const Word& w : words) {
        out += "event: " + w.topic + "\ndata: {\"n\":" + std::to_string(w.n) + ",\"all\":";
        const auto own = r_.own.find(w.topic);
        if (own != r_.own.end() && w.json->size() > 2 && w.json->front() == '{') out += "{" + own->second + "," + w.json->substr(1);
        else out += *w.json;
        out += "}\n\n";
    }
    for (const auto& [name, from] : grow) {
        uint64_t newest = 0;
        const auto has = has_.find(name);
        std::string part = has == has_.end() ? std::string() : from.more(has->second, newest);
        if (!part.empty() && newest == has->second) continue;
        const bool whole = part.empty();
        if (whole) part = from.all(newest);
        has_[name] = newest;
        out += "event: " + name + "\ndata: {\"n\":" + std::to_string(newest) + (whole ? ",\"all\":" : ",\"add\":") + part + "}\n\n";
    }
    return out;
}

bool Board::Reader::complete() const {
    const std::lock_guard<std::mutex> lock(b_.mu_);
    return std::all_of(r_.topics.begin(), r_.topics.end(), [&](const std::string& name) { return b_.growing_.count(name) || b_.topics_.at(name).json; });
}

std::string Board::Reader::whole(const std::string& topic) const {
    std::unique_lock<std::mutex> lock(b_.mu_);
    if (const auto g = b_.growing_.find(topic); g != b_.growing_.end()) {
        const Growing from = g->second;
        lock.unlock();
        uint64_t newest = 0;
        return from.all(newest);
    }
    const auto at = b_.topics_.find(topic);
    if (at == b_.topics_.end() || !at->second.json) return {};
    return at->second.others && !r_.manages ? *at->second.others : *at->second.json;
}

void Board::Reader::leave() {
    const std::lock_guard<std::mutex> lock(b_.mu_);
    over_ = true;
    woken_.notify_one();
}

std::optional<Board::Farewell> Board::Reader::farewell() const {
    const std::lock_guard<std::mutex> lock(b_.mu_);
    return bye_;
}

void Board::let_go(const std::function<bool(const Reading&)>& whom, const Farewell& word, double patience) {
    std::unique_lock<std::mutex> lock(mu_);
    const auto meant = [&](const Reader* r) { return whom(r->r_); };
    for (Reader* r : readers_)
        if (meant(r)) r->bye_ = word, r->woken_.notify_one();
    gone_.wait_for(lock, std::chrono::duration<double>(patience), [&] { return std::none_of(readers_.begin(), readers_.end(), meant); });
}

}  // namespace bfuzed
