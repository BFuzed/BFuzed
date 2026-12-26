#include "server/download_fetch.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "server/download_part.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
using Seconds = std::chrono::duration<double>;
using Clock = std::chrono::steady_clock;

constexpr size_t kWindowEach = 64;                            // blocks of memory for each connection: 16 MB
constexpr size_t kFirst = 4, kMostAtOnce = 32;                // blocks in one request: at first, at the most
constexpr double kWorth = 0.6;                                // seconds that a request should take. More, and a pause throws away more, and the front waits longer; less, and the waiting for the first byte counts
constexpr double kLeastPace = 128e3;                          // bytes a second for which it is worth to have one connection more
constexpr uint64_t kGood = 1u << 20;                          // bytes after which a line that was troubled counts as good again
constexpr double kSilent = 6.0;                               // seconds without a byte on one connection while others hear something
constexpr double kLame = 6.0;                                 // times slower than the others
constexpr int kMostRefused = 6;

Clock::duration after(double seconds) { return std::chrono::duration_cast<Clock::duration>(Seconds(seconds)); }
double passed(Clock::time_point since, Clock::time_point now) { return Seconds(now - since).count(); }

bool hex_name(const std::string& s, size_t n) { return s.size() == n && s.find_first_not_of("0123456789abcdef") == std::string::npos; }

// The address of the hub that names the version instead of a branch: .../resolve/main/file -> .../resolve/<commit>/file. "" when it cannot be made, or names one already.
std::string pin(const std::string& url, const std::string& commit) {
    constexpr std::string_view mark = "/resolve/";
    const size_t at = url.find(mark);
    if (at == std::string::npos || !hex_name(commit, 40)) return "";
    const size_t begin = at + mark.size(), end = url.find('/', begin);
    if (end == std::string::npos || hex_name(url.substr(begin, end - begin), 40)) return "";
    return url.substr(0, begin) + commit + url.substr(end);
}

}  // namespace

void Meter::add(Clock::time_point now, uint64_t total) {
    if (points_.empty() || now - points_.back().at >= std::chrono::milliseconds(450)) points_.push_back({now, total});
    while (points_.size() > 2 && now - points_.front().at > std::chrono::seconds(40)) points_.pop_front();
}

double Meter::over(double seconds, Clock::time_point now) const {
    if (points_.size() < 2) return 0.0;
    auto first = points_.begin();
    while (first + 1 != points_.end() && passed(first->at, now) > seconds) ++first;
    const double time = passed(first->at, now);
    return time < 0.4 ? 0.0 : static_cast<double>(points_.back().total - first->total) / time;
}

void Throttle::set(uint64_t bytes_per_second) {
    const std::lock_guard<std::mutex> lock(mu_);
    rate_ = bytes_per_second;
    free_ = {};
}

double Throttle::take(size_t n) {
    const uint64_t rate = rate_;
    if (!rate) return 0.0;
    const std::lock_guard<std::mutex> lock(mu_);
    const auto now = Clock::now();
    free_ = std::max(free_, now) + after(static_cast<double>(n) / static_cast<double>(rate));
    return passed(now, free_);
}

bool Throttle::enter() {
    int n = taken_;
    while (n < seats_)
        if (taken_.compare_exchange_weak(n, n + 1)) return true;
    return false;
}

Fetch::Fetch(https::Session& session, Throttle& throttle, Source source, Receiver receiver) : session_(session), throttle_(throttle), source_(std::move(source)), to_(std::move(receiver)) {}
Fetch::~Fetch() = default;

size_t Fetch::block_bytes(uint32_t block) const { return static_cast<size_t>(std::min<uint64_t>(kBlock, source_.bytes - block * kBlock)); }
int Fetch::useful() const {
    const int most = std::max(1, std::min(allowed_, cap_));
    return pace_ > 0.0 ? std::clamp(static_cast<int>(pace_ / kLeastPace) + 1, std::min(3, most), most) : most;
}
size_t Fetch::window() const { return kWindowEach * static_cast<size_t>(std::max(1, std::min(allowed_, cap_))); }

// ---------------------------------------------------------------------------------------------------------------------
// From outside
// ---------------------------------------------------------------------------------------------------------------------

void Fetch::stop() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
        for (const auto& w : workers_) w->line->cancel();
    }
    news_.notify_all();
    front_.notify_all();
}

void Fetch::set_connections(int n) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        allowed_ = std::clamp(n, 1, kMostConnections);
    }
    news_.notify_all();
    front_.notify_all();
}

void Fetch::hold(bool on) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (hold_ && !on) meter_ = {};
        hold_ = on;
    }
    news_.notify_all();
    front_.notify_all();
}

void Fetch::try_now() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        line_.until = {};
        line_.ordered = false;
        for (const auto& w : workers_) w->not_before = {};
    }
    news_.notify_all();
}

Fetch::State Fetch::state() const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto now = Clock::now();
    State s;
    s.speed = meter_.over(8.0, now);
    s.steady = meter_.age(now) > 4.0 ? meter_.over(30.0, now) : 0.0;
    const bool told_to_wait = line_.ordered && now < line_.until && std::none_of(workers_.begin(), workers_.end(), [](const auto& w) { return w->busy; });
    if (line_.flows && !told_to_wait) return s;
    s.waits = line_.reason;
    s.detail = line_.detail;
    s.retry = std::max(0.0, passed(now, line_.until));
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// The thread that takes the blocks
// ---------------------------------------------------------------------------------------------------------------------

Fetch::End Fetch::run(std::vector<uint32_t> blocks) {
    std::unique_lock<std::mutex> lock(mu_);
    list_ = std::move(blocks);
    base_ = next_ = 0;
    holes_.clear();
    slots_.clear();
    over_ = false;
    End end = End::Complete;
    auto looked = Clock::now();
    pace_since_ = looked, pace_from_ = received_;
    meter_.add(looked, received_);
    while (base_ < list_.size()) {
        if (stop_) {
            end = End::Stopped;
            break;
        }
        if (failure_ != DownloadReason::None) {
            end = End::Failed;
            break;
        }
        // as many connections as are allowed and as there is work for
        const size_t wanted = std::min<size_t>(static_cast<size_t>(useful()), (list_.size() - base_ + kFirst - 1) / kFirst);
        while (workers_.size() < wanted) {
            workers_.push_back(std::make_unique<Worker>());
            Worker& w = *workers_.back();
            w.line = std::make_unique<https::Connection>(session_);
            w.thread = std::thread([this, i = workers_.size() - 1] { work(i); });
        }
        if (const auto now = Clock::now(); now - looked > std::chrono::milliseconds(500)) looked = now, look_around(now);
        if (tell_ || !pinned_.empty()) {
            const std::string pinned = std::exchange(pinned_, "");
            const bool tell = std::exchange(tell_, false);
            lock.unlock();
            if (!pinned.empty() && to_.address) to_.address(pinned);
            if (tell && to_.changed) to_.changed();
            lock.lock();
            continue;
        }
        if (!hold_ && !slots_.empty() && slots_[0].want && slots_[0].have == slots_[0].want) {
            Slot s = std::move(slots_[0]);
            slots_.pop_front();
            const uint32_t block = list_[base_++];
            news_.notify_all();                               // there is room for one more
            lock.unlock();
            const bool whole = crc32c(s.memory.get(), s.want) == s.crc;                         // as it was when it came
            const bool taken = whole && to_.take(block, s.memory.get(), s.want);
            lock.lock();
            if (spare_.size() < kWindowEach) spare_.push_back(std::move(s.memory));
            if (!whole) {                                     // the memory of this computer has changed it: once more
                slots_.emplace_front();
                --base_;
                holes_.emplace_back(base_, base_ + 1);
                news_.notify_all();
                continue;
            }
            if (!taken) {
                end = End::NotTaken;
                break;
            }
            continue;
        }
        lock.unlock();
        if (to_.idle) to_.idle();
        lock.lock();
        front_.wait_for(lock, std::chrono::milliseconds(500), [&] { return over() || tell_ || !pinned_.empty() || (!hold_ && !slots_.empty() && slots_[0].want && slots_[0].have == slots_[0].want); });
    }
    over_ = true;
    for (const auto& w : workers_) w->line->cancel();
    lock.unlock();
    news_.notify_all();
    for (const auto& w : workers_) w->thread.join();
    lock.lock();
    workers_.clear();
    slots_.clear();
    spare_.clear();
    const std::string pinned = std::exchange(pinned_, "");
    lock.unlock();
    if (!pinned.empty() && to_.address && end == End::Complete) to_.address(pinned);
    return end;
}

// Twice a second, also while there is always something to write: how fast it comes in, and which connections are of no use.
void Fetch::look_around(Clock::time_point now) {
    meter_.add(now, received_);
    drop_lame(now);
    if (const double time = passed(pace_since_, now); line_.flows && !hold_ && time >= 3.0) {
        pace_ = static_cast<double>(received_ - pace_from_) / time;
        pace_from_ = received_, pace_since_ = now;
    } else if (!line_.flows || hold_) {
        pace_from_ = received_, pace_since_ = now;
    }
}

// A connection can look healthy and bring nothing any more, or crawl while the others run: what it was asked for is asked for again on a new one. Whether it is the line shows in the others; and one that has
// brought nothing yet comes to its own end, because that tells what is wrong.
void Fetch::drop_lame(Clock::time_point now) {
    if (hold_ || throttle_.rate() || !line_.flows || whole_) return;
    std::vector<double> paces;
    for (const auto& w : workers_)
        if (w->pace > 0.0) paces.push_back(w->pace);
    std::nth_element(paces.begin(), paces.begin() + static_cast<std::ptrdiff_t>(paces.size() / 2), paces.end());
    const double usual = paces.size() < 3 ? 0.0 : paces[paces.size() / 2];
    for (const auto& w : workers_) {
        if (!w->busy || w->waits || w->dropped) continue;
        const double took = passed(w->began, now), pace = static_cast<double>(w->got) / std::max(0.1, took), left = static_cast<double>((w->end - w->i) * kBlock);
        const bool silent = passed(w->heard, now) > kSilent && std::any_of(workers_.begin(), workers_.end(), [&](const auto& o) {
            return o->busy ? o->got && passed(w->heard, o->heard) > 1.0 : passed(o->well, w->heard) < 10.0;                    // it has heard something since, or was well a moment before and has nothing to do
        });
        const bool crawls = w->got && took > 2.0 && pace * kLame < usual && left > 2.0 * std::max(1.0, pace);
        if (!silent && !crawls) continue;
        w->dropped = true;
        w->line->cancel();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A connection
// ---------------------------------------------------------------------------------------------------------------------

size_t Fetch::run_of(size_t i, size_t most) const {
    size_t end = i + 1;
    while (end < most && list_[end] == list_[end - 1] + 1) ++end;
    return end;
}

// Finds blocks for a connection that has nothing to do. mu_ is held.
bool Fetch::task(Worker& w) {
    if (whole_) {                                             // all that is missing, from the front on: what lies in the window comes again
        if (base_ >= list_.size()) return false;
        for (Slot& s : slots_) s.have = 0, s.crc = 0;
        holes_.clear();
        w.i = base_;
        w.end = next_ = list_.size();
        return true;
    }
    const size_t some = w.pace > 0 ? std::clamp<size_t>(static_cast<size_t>(w.pace * kWorth / static_cast<double>(kBlock)), 1, kMostAtOnce) : kFirst;
    if (!holes_.empty()) {                                    // the front may be waiting for it
        const auto hole = std::min_element(holes_.begin(), holes_.end());
        w.i = hole->first;
        w.end = run_of(w.i, std::min(hole->second, w.i + some));
        if (w.end >= hole->second) holes_.erase(hole);
        else hole->first = w.end;
        return true;
    }
    const size_t room = base_ + window();
    if (next_ < list_.size() && next_ < room) {
        w.i = next_;
        w.end = run_of(w.i, std::min({next_ + some, list_.size(), room}));
        next_ = w.end;
        return true;
    }
    // Everything is on its way, or the window is full because of one that is slow: takes half of what that one has not begun
    Worker* slow = nullptr;
    double longest = 2.0;
    const auto now = Clock::now();
    for (const auto& o : workers_) {
        if (!o->busy || o->end < o->i + 2 || passed(o->began, now) < 1.0) continue;
        const double pace = std::max(1.0, static_cast<double>(o->got) / passed(o->began, now));
        const double left = static_cast<double>((o->end - o->i) * kBlock) / pace;
        if (left > longest) longest = left, slow = o.get();
    }
    if (!slow) return false;
    const size_t half = (slow->end - slow->i) / 2;
    w.end = slow->end;
    w.i = slow->end - half;
    slow->end = w.i;
    return true;
}

void Fetch::give_back(Worker& w) {
    if (w.i < w.end) holes_.emplace_back(w.i, w.end);
    w.i = w.end = 0;
}

bool Fetch::may_ask(const Worker& w, size_t index, Clock::time_point now) const {
    if (static_cast<int>(index) >= useful() || now < w.not_before || hold_) return false;
    if (whole_ && std::any_of(workers_.begin(), workers_.end(), [](const auto& o) { return o->busy; })) return false;
    if (line_.ordered && now < line_.until) return false;
    if (line_.times && !line_.flows) return !line_.trying && now >= line_.until;
    return !address_.empty() || !asking_;
}

void Fetch::work(size_t index) {
    std::unique_lock<std::mutex> lock(mu_);
    Worker& w = *workers_[index];
    while (!over()) {
        const auto now = Clock::now();
        const bool may = may_ask(w, index, now), seat = may && throttle_.enter();
        if (!seat || !task(w)) {
            if (seat) throttle_.leave();
            auto until = now + (may && !seat ? std::chrono::milliseconds(50) : std::chrono::milliseconds(1000));                                      // whether somebody has become slow
            if (w.not_before > now) until = std::min(until, w.not_before);
            if (line_.until > now) until = std::min(until, line_.until);
            news_.wait_until(lock, until);
            continue;
        }
        const bool first = address_.empty(), tries = line_.times && !line_.flows;
        if (first) asking_ = true;
        if (tries) line_.trying = true;
        https::Request r;
        r.url = first ? source_.urls[url_] : address_;
        if (!first) r.led_from = source_.urls[url_];
        const uint64_t at = source_.from + list_[w.i] * kBlock + (w.i >= base_ && w.i - base_ < slots_.size() ? slots_[w.i - base_].have : 0);
        const uint64_t end = source_.from + list_[w.end - 1] * kBlock + block_bytes(list_[w.end - 1]);
        w.whole = whole_;
        r.from = w.whole ? 0 : at;
        r.to = end;
        w.skip = w.whole ? at : 0;
        w.busy = true, w.waits = w.dropped = false;
        w.verdict = Verdict::None;
        w.got = 0;
        w.began = w.heard = now;
        lock.unlock();
        https::Sink sink;
        sink.lead = [&](const https::Answer& a) { return same_file(w, a); };
        sink.begin = [&](const https::Answer& a) { return head(w, a, r, first); };
        sink.take = [&](const uint8_t* p, size_t n) { return data(w, p, n); };
        const https::Answer a = w.line->get(r, sink);
        throttle_.leave();
        lock.lock();
        w.busy = w.waits = false;
        const double took = std::max(0.001, passed(w.began, Clock::now()));
        if (w.got >= 64 * 1024) w.pace = static_cast<double>(w.got) / took;
        judge(w, a, r.url, first);
        if (first && address_.empty()) asking_ = false;
        if (tries) line_.trying = false;                      // however it has ended: somebody may try again
        if (line_.ordered) tell_ = true, front_.notify_one();                                   // perhaps it was the last one that still brought something
        news_.notify_all();
    }
}

// The hub tells what a file is before it leads to it: another SHA-256 or size, and nothing of it is fetched.
bool Fetch::same_file(Worker& w, const https::Answer& a) {
    const std::lock_guard<std::mutex> lock(mu_);
    w.heard = Clock::now();
    const std::string& mine = a.linked_etag.size() == 64 ? source_.sha256 : source_.git_id;
    if ((hex_name(a.linked_etag, a.linked_etag.size() == 64 ? 64 : 40) && !mine.empty() && a.linked_etag != mine) || (a.linked_size && !source_.from && a.linked_size != source_.bytes)) {
        w.verdict = Verdict::Changed;
        return false;
    }
    return !over();
}

// The head of an answer, before a byte of it is taken.
bool Fetch::head(Worker& w, const https::Answer& a, const https::Request& r, bool first) {
    const std::lock_guard<std::mutex> lock(mu_);
    w.heard = Clock::now();
    if (over()) return false;
    const auto say = [&](Verdict v) {
        w.verdict = v;
        return false;
    };
    const uint64_t end = source_.from + source_.bytes;
    if (a.status == 206) {
        if (a.from != r.from) return say(Verdict::WrongPlace);
        if (a.total && (source_.from ? a.total < end : a.total != end)) return say(Verdict::Changed);
    } else if (!(w.whole && a.length >= end) && !(r.from == 0 && a.length == r.to)) {
        return say(a.length >= end && end ? Verdict::NoRanges : Verdict::NotTheFile);
    }
    if (!a.etag.empty()) {
        if (etag_.empty()) etag_ = a.etag;
        else if (etag_ != a.etag) other_etag_ = true;
    }
    if (first && address_.empty()) {
        address_ = a.url;
        address_at_ = Clock::now();
        asking_ = false;
        pinned_ = pin(source_.urls[url_], a.commit);
        news_.notify_all();
        if (!pinned_.empty()) front_.notify_one();
    }
    return true;
}

bool Fetch::data(Worker& w, const uint8_t* p, size_t n) {
    const size_t all = n;
    Clock::duration waited{};
    std::unique_lock<std::mutex> lock(mu_);
    if (!line_.flows || line_.times) {                        // it comes again. Only when it goes on coming the tries begin anew
        if (!line_.flows) {
            line_.flows = true, line_.trying = false;
            line_.good = 0;
            meter_ = {};                                      // the time without a line says nothing about how fast it is now
            tell_ = true;
            front_.notify_one();
            news_.notify_all();
        }
        line_.good += n;
        if (line_.good >= kGood) line_.times = 0;
    }
    w.fails = 0;
    refused_ = 0;
    if (w.skip) {
        const size_t k = static_cast<size_t>(std::min<uint64_t>(w.skip, n));
        w.skip -= k, p += k, n -= k;
        w.heard = Clock::now();
        w.got += k;
    }
    while (n) {
        if (over()) {
            w.verdict = Verdict::Over;
            return false;
        }
        if (w.i >= w.end) {
            w.verdict = Verdict::CutShort;
            return false;
        }
        if (w.i >= base_ + window()) {
            if (!holes_.empty() && std::min_element(holes_.begin(), holes_.end())->first < w.i && waited > std::chrono::seconds(1)) {
                w.verdict = Verdict::Yield;                   // what everybody waits for is in nobody's hands: somebody has to let go of his own for it
                return false;
            }
            w.waits = true;
            const auto began = Clock::now();
            news_.wait_for(lock, std::chrono::milliseconds(500));
            waited += Clock::now() - began;
            w.waits = false;
            continue;
        }
        if (w.i - base_ >= slots_.size()) slots_.resize(w.i - base_ + 1);
        Slot& s = slots_[w.i - base_];
        if (!s.memory) {
            if (spare_.empty()) spare_.push_back(disk::pages(kBlock));
            s.memory = std::move(spare_.back());
            spare_.pop_back();
            s.have = 0, s.crc = 0;
            s.want = block_bytes(list_[w.i]);
            if (!s.memory) {
                s.want = 0;
                w.verdict = Verdict::NoMemory;
                return false;
            }
        }
        const size_t k = std::min(n, s.want - s.have);
        lock.unlock();                                        // the block belongs to this connection alone; a slot does not move while others come and go
        std::memcpy(s.memory.get() + s.have, p, k);
        const uint32_t crc = crc32c(p, k, s.crc);
        lock.lock();
        s.crc = crc;
        s.have += k;
        p += k, n -= k;
        w.got += k;
        received_ += k;
        if (s.have == s.want) {
            if (w.i == base_) front_.notify_one();
            ++w.i;
            if (w.whole && w.i < w.end) w.skip = (list_[w.i] - list_[w.i - 1] - 1) * kBlock;
            if (w.skip && n) {                                // (blocks that are not wanted lie between, in a file that only comes as a whole)
                const size_t j = static_cast<size_t>(std::min<uint64_t>(w.skip, n));
                w.skip -= j, p += j, n -= j;
            }
        }
    }
    if (const double wait = throttle_.take(all); wait > 0.0) {
        w.waits = true;
        const auto until = Clock::now() + after(wait);
        while (!over() && Clock::now() < until && throttle_.rate()) news_.wait_until(lock, until);
        w.waits = false;
    }
    w.heard = Clock::now();
    return true;
}

// What became of a request. mu_ is held.
void Fetch::judge(Worker& w, const https::Answer& a, const std::string& asked, bool first) {
    using https::Trouble;
    const bool complete = w.i >= w.end;
    const bool dropped = w.dropped;
    if (dropped && !over()) w.line->allow();
    if (over()) return;
    if (a.ok() && complete) {
        w.i = w.end = 0;
        w.well = Clock::now();
        if (cap_ < allowed_ && ++calm_ >= 2 * cap_) ++cap_, calm_ = 0;                          // perhaps it takes one more again
        return;
    }
    if (a.trouble == Trouble::Refused || a.trouble == Trouble::TooMuch) {
        switch (w.verdict) {
            case Verdict::CutShort: w.i = w.end = 0; return;                                    // others have the rest
            case Verdict::Changed: give_back(w); return next_url(DownloadReason::Changed, "the server has a file of " + std::to_string(a.linked_size ? a.linked_size : a.total) + " bytes, " + (a.linked_etag.empty() ? "" : "checksum " + a.linked_etag));
            case Verdict::Yield: return give_back(w);
            case Verdict::NoRanges:                           // one connection brings all that is missing, in order, when the others have ended
                give_back(w);
                if (std::exchange(whole_, true)) return;
                for (const auto& o : workers_)
                    if (o->busy) o->dropped = true, o->line->cancel();
                return;
            case Verdict::NotTheFile: return trouble(w, DownloadReason::Offline, "the network answered with a page of its own (" + std::to_string(a.length) + " bytes) instead of the file", -1.0);
            case Verdict::NoMemory: return trouble(w, DownloadReason::System, "no memory for a block", 5.0);
            case Verdict::WrongPlace: return trouble(w, DownloadReason::Server, "the server sent another part of the file than the one asked for", -1.0);
            default: return trouble(w, DownloadReason::Server, a.detail.empty() ? "the server sent something else than what was asked for" : a.detail, -1.0);
        }
    }
    if (dropped || a.trouble == Trouble::Cancelled) {
        give_back(w);                                         // at once, on a new connection
        return;
    }
    switch (a.trouble) {
        case Trouble::None: break;
        case Trouble::Address: return fail(DownloadReason::Address, a.detail);
        case Trouble::NoLibrary: return fail(DownloadReason::NoLibrary, a.detail);
        case Trouble::Certificate: return trouble(w, DownloadReason::Certificate, a.detail, -1.0);
        case Trouble::Proxy: return trouble(w, DownloadReason::Proxy, a.detail, -1.0);
        default: return trouble(w, a.status ? DownloadReason::Server : DownloadReason::Offline, a.detail, -1.0);
    }
    if (a.ok()) return trouble(w, DownloadReason::Server, "the connection ended before all had come", -1.0);
    const bool refused = a.status == 401 || a.status == 403 || a.status == 404 || a.status == 410 || a.status == 416;
    if (refused && (!first || a.url != asked)) {              // not the hub says so, but the place it led to: the address does not hold any more, and the hub knows a new one
        give_back(w);
        if (!first && address_ != asked) return;              // somebody has seen it already
        const bool young = first || passed(address_at_, Clock::now()) < 20.0;
        address_.clear();
        if (young && ++refused_ > kMostRefused) return fail(a.status == 404 || a.status == 410 ? DownloadReason::Gone : DownloadReason::Refused, a.detail);
        if (young && refused_ > 1) w.not_before = Clock::now() + after(0.5 * refused_);
        return;
    }
    if (a.status == 401 || a.status == 403) return give_back(w), next_url(DownloadReason::Refused, a.detail);
    if (a.status == 404 || a.status == 410) return give_back(w), next_url(DownloadReason::Gone, a.detail);
    if (a.status == 416) return give_back(w), next_url(DownloadReason::Changed, "the file on the server is shorter");
    if (a.status == 429 || (a.status == 503 && a.retry_after >= 0.0)) {
        if (!first && w.began > line_.since) cap_ = std::max(1, std::min(cap_, allowed_) / 2), calm_ = 0;                                             // it may mean the number of connections
        return trouble(w, DownloadReason::Limit, a.detail, a.retry_after);
    }
    trouble(w, DownloadReason::Server, a.detail, a.retry_after);
}

// A request that brought nothing, or not all. `wait`: seconds the server asks for, -1: it does not say. mu_ is held.
void Fetch::trouble(Worker& w, DownloadReason reason, std::string detail, double wait) {
    give_back(w);
    const auto now = Clock::now();
    if (line_.times && w.began < line_.since) return;         // it began before the others found out: what holds for them holds for it
    bool others = false;
    for (const auto& o : workers_) others = others || (o.get() != &w && o->got && passed(o->heard, now) < 3.0);
    if (wait >= 0.0) {                                        // the server's own word: for everybody
        line_.ordered = true;
        line_.reason = reason, line_.detail = std::move(detail);
        line_.since = now, line_.until = now + after(std::min(wait, 3600.0));
        line_.flows = line_.flows && others;
        line_.trying = false;
        tell_ = true;
        front_.notify_one();
        return;
    }
    if (others) {                                             // only this connection
        ++w.fails;
        w.not_before = now + after(std::min(8.0, 0.25 * std::pow(2.0, std::min(w.fails, 6))));
        return;
    }
    line_.ordered = false;
    static constexpr double steps[] = {0.0, 2.0, 5.0, 15.0, 30.0, 60.0};
    wait = reason == DownloadReason::Limit ? std::min(300.0, 10.0 * std::pow(2.0, std::min(line_.times, 5))) : steps[std::min(line_.times, 5)];
    ++line_.times;
    line_.good = 0;
    line_.trying = false;
    line_.since = now;
    line_.until = now + after(wait);
    if (wait > 0.0 || !line_.flows) {                         // the first try goes out at once, and nobody need hear of it
        line_.flows = false;
        line_.reason = reason;
        line_.detail = std::move(detail);
        tell_ = true;
        front_.notify_one();
    }
}

void Fetch::next_url(DownloadReason reason, std::string detail) {
    if (++url_ >= source_.urls.size()) return fail(reason, std::move(detail));
    address_.clear();
    refused_ = 0;
}

void Fetch::fail(DownloadReason reason, std::string detail) {
    if (failure_ != DownloadReason::None) return;
    failure_ = reason;
    detail_ = std::move(detail);
    front_.notify_one();
}

}  // namespace bfuzed
