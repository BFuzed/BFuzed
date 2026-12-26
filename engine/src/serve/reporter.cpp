#include "serve/reporter.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "memory/memory_now.hpp"
#include "util/json_out.hpp"
#include "util/run_log.hpp"

namespace bfuzed {
namespace {
constexpr std::chrono::seconds kDetails{1};                   // between two looks at the memory
constexpr std::chrono::milliseconds kLook{500};               // between two pictures of the work, while somebody looks,
constexpr std::chrono::milliseconds kMove{100};               // when a request has begun to do something else
constexpr double kSpan = 1.5;                                 // seconds over which the speed of now is measured,
constexpr double kSettled = 0.25;                             // and so many of generating at the least
constexpr double kMuch = 64.0 * 1048576.0, kLittle = 1048576.0;                              // bytes that are worth a word, whatever they are a part of; and those that never are, while it works

double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

Raw known(double v, int digits = 3) { return {v > 0.0 ? json_text(v, digits) : "null"}; }
Raw from_zero(double v, int digits = 3) { return {v >= 0.0 ? json_text(v, digits) : "null"}; }

const char* reason_name(AdmitBlock b) {
    switch (b) {
        case AdmitBlock::Vram: return "vram";
        case AdmitBlock::Ram: return "ram";
        default: return "parallel";
    }
}

std::string key_of(uint64_t number) { return "r" + std::to_string(number); }

}  // namespace

Reporter::Reporter(RequestBook& book, Metrics& metrics, std::function<ServerOptions()> options, Say say)
    : book_(book), metrics_(metrics), options_(std::move(options)), say_(say ? std::move(say) : [](const std::string& json) { runlog::report(json); }) {
    book_.on_news = [this] { wake(); };
    metrics_.on_details = [this] { wake(); };
    thread_ = std::thread([this] { run(); });
}

Reporter::~Reporter() {
    {
        const std::lock_guard<std::mutex> lock(m_);
        stop_ = true;
    }
    wake_.notify_one();
    thread_.join();
    book_.on_news = nullptr;
    metrics_.on_details = nullptr;
    tell_news();
    tell_seconds();
}

void Reporter::wake() {
    {
        const std::lock_guard<std::mutex> lock(m_);
        if (std::exchange(news_, true)) return;
    }
    wake_.notify_one();
}

void Reporter::look(bool on) {
    {
        const std::lock_guard<std::mutex> lock(m_);
        if (look_ == on) return;
        look_ = begins_ = on;
        news_ = true;
    }
    book_.watched(on);
    wake_.notify_one();
}

void Reporter::listens(int port) {
    MemoryRow m;
    HealthRow h;
    metrics_.details(m, h);
    JsonObject o;
    o("listens", port)("loaded", Raw{loaded_json()})("memory", Raw{memory_json()});
    say_(o.str());
}

void Reporter::ends() { say_("{\"ends\":true}"); }

void Reporter::run() {
    std::unique_lock<std::mutex> lock(m_);
    const auto something = [this] { return news_ || stop_; };
    while (!stop_) {
        if (live_) wake_.wait_until(lock, next_, something);
        else wake_.wait(lock, something);
        if (stop_) return;
        news_ = false;
        const bool look = look_, begins = std::exchange(begins_, false);
        lock.unlock();
        tell(look, begins);
        lock.lock();
    }
}

void Reporter::tell(bool look, bool begins) {
    tell_news();
    tell_health(look);
    if (!look) {
        live_ = false;
        samples_.clear();
        return;
    }
    if (!computer_ && book_.busy()) computer_ = std::make_unique<Computer>();                               // it loads the driver's library: before the clock is looked at
    const Clock::time_point now = Clock::now();
    const uint64_t moves = book_.moves();
    const bool busy = book_.busy(), due = begins || now >= told_ + (moves != moves_ ? kMove : kLook);
    if (due && (begins || busy || busy_)) {
        moves_ = moves;
        tell_work(now);
        told_ = now;
        busy_ = busy;
        if (!busy) over_ = now + std::chrono::milliseconds(1050);
        if (now >= detailed_ + kDetails) detailed_ = now, metrics_.want_details();                          // the engine thread makes them behind its next step
    }
    if (due) tell_seconds();
    if (due || !busy) tell_memory(!busy);
    // As long as there is work, and until its last second is over, it looks again by itself.
    live_ = busy || busy_ || now < over_;
    next_ = !busy && !busy_ ? over_ : told_ + (moves != moves_ ? kMove : kLook);
}

// ---------------------------------------------------------------------------------------------------------------- requests

void Reporter::tell_news() {
    const RequestBook::News news = book_.take_news();
    for (const RequestBook::Begun& b : news.begun) say_(JsonObject()("begun", JsonObject()("id", b.number)("prompt", b.prompt)("cached", b.cached)).str());
    for (const RequestBook::Ended& e : news.ended) {
        JsonObject o;
        o("id", e.number)("api", e.api)("ended", e.ended)("seconds", e.seconds)("waited", e.waited)("prompt", e.prompt)("cached", e.cached);
        o("prefill_seconds", known(e.prefill_seconds))("prefill", known(e.prefill, 1))("first", known(e.first));
        o("output", e.output)("reasoning", e.reasoning)("output_seconds", known(e.output_seconds))("speed", known(e.speed, 1));
        if (e.drafted) o("drafted", e.drafted)("kept", e.kept);
        o("end", e.end)("error", text_or_null(e.error))("code", text_or_null(e.code));
        if (e.status) o("status", e.status);
        if (!e.ran.empty()) o("ran", Raw{e.ran});
        say_(JsonObject()("ended", o).str());
    }
}

void Reporter::tell_work(Clock::time_point now) {
    const RequestBook::Picture p = book_.picture();
    const auto row = [](const RequestBook::Row& r) {
        JsonObject o;
        o("api", r.api)("started", r.started)("prompt", r.prompt);
        return o;
    };
    JsonObject running, queued, speed;
    double each = 0.0, reads = 0.0;                           // the speeds of all replies so far, that of a prompt: what is known before there are two pictures
    bool prefills = false, generates = false;
    for (const RequestBook::Row& r : p.running) {
        prefills = prefills || r.phase == RequestPhase::Prefill, generates = generates || r.phase != RequestPhase::Prefill;
        // Its speed is that of now, as the one of all together is, so that the rows add up to it: over the same time, or since its first token.
        std::deque<Written>& w = written_[r.number];
        while (w.size() > 1 && now - w[1].at >= std::chrono::duration<double>(kSpan)) w.pop_front();
        double writes = r.speed;
        if (!w.empty() && now - w.front().at >= kLook && r.speed > 0.0) writes = (r.output - w.front().output) / std::chrono::duration<double>(now - w.front().at).count();
        if (r.phase != RequestPhase::Prefill && r.output > 0) w.push_back({now, r.output});
        JsonObject o = row(r);
        o("phase", request_phase_name(r.phase))("cached", r.cached)("read", from_zero(r.read))("output", r.output)("reasoning", r.reasoning);
        o("speed", known(writes, 1))("prefill", known(r.prefill, 1))("left", from_zero(r.left))("can_answer", r.can_answer);
        each += r.speed, reads = std::max(reads, r.read_speed);
        running(key_of(r.number), o);
    }
    std::erase_if(written_, [&](const auto& w) { return std::none_of(p.running.begin(), p.running.end(), [&](const RequestBook::Row& r) { return r.number == w.first; }); });
    const char* const reason = reason_name(static_cast<AdmitBlock>(metrics_.queue_blocked.load()));
    for (const RequestBook::Row& r : p.queued) queued(key_of(r.number), row(r)("reason", reason));

    // The speed of now, of all requests together: over the last second and a half. Where nobody has said anything in that time it goes on as it was.
    while (samples_.size() > 1 && now - samples_[1].at >= std::chrono::duration<double>(kSpan)) samples_.pop_front();
    if (!samples_.empty()) {
        const RequestBook::Sums& a = samples_.front().sums;
        if (p.sums.output > a.output && p.sums.output_seconds - a.output_seconds >= kSettled) output_ = static_cast<double>(p.sums.output - a.output) / (p.sums.output_seconds - a.output_seconds);
        if (p.sums.prefill > a.prefill && p.sums.prefill_seconds > a.prefill_seconds) prefill_ = static_cast<double>(p.sums.prefill - a.prefill) / (p.sums.prefill_seconds - a.prefill_seconds);
    }
    samples_.push_back({now, p.sums});
    output_ = !generates ? 0.0 : output_ > 0.0 ? output_ : each;
    prefill_ = !prefills ? 0.0 : prefill_ > 0.0 ? prefill_ : reads;
    speed("output", known(output_, 1))("prefill", known(prefill_, 1));
    // How much the cards work, by the driver's own count: what Windows counts stands still for seconds while a card computes.
    JsonObject cards;
    if (!p.running.empty()) {
        if (!computer_) computer_ = std::make_unique<Computer>();
        for (const auto& [bus, percent] : computer_->busy()) cards(bus, percent);
    }
    say_(JsonObject()("work", JsonObject()("parallel", options_().slots)("running", running)("queued", queued)("speed", speed)("cards", cards)).str());
}

void Reporter::tell_seconds() {
    const std::vector<RequestBook::Second> seconds = book_.seconds(seconds_told_);
    if (seconds.empty()) return;
    JsonArray list;
    for (const RequestBook::Second& s : seconds) {
        JsonObject o;
        o("at", s.at)("output", from_zero(s.output, 1))("prefill", from_zero(s.prefill, 1));
        if (s.rest > 0.0) o("rest", s.rest);
        if (s.failed) o("failed", s.failed);
        list(o);
    }
    seconds_told_ = seconds.back().n;
    say_(JsonObject()("pulse", list).str());
}

// ---------------------------------------------------------------------------------------------------------------- the engine

std::string Reporter::loaded_json() const {
    const ServerOptions o = options_();
    JsonObject automatic;
    for (const auto& [option, value] : o.automatic) automatic(option, Raw{value});
    std::string why;
    return JsonObject()("context", o.max_seq)("parallel", o.slots)("kv", o.kv)("draft", text_or_null(o.drafter))("vision", static_cast<bool>(o.vision))("video", o.vision && o.vision->video_on(why))("lora", text_or_null(o.lora))("api_name", o.model_id)
        ("can_give_back", static_cast<bool>(o.vram_request))("auto", automatic).str();
}

std::string Reporter::memory_json() {
    MemoryRow m;
    HealthRow h;
    metrics_.details(m, h);
    const PortInfo port = metrics_.port();
    const uint64_t process = process_memory().private_ws;
    JsonObject cards;
    std::vector<double> all = {static_cast<double>(m.weights_ram), static_cast<double>(m.conversations_ram), static_cast<double>(port.prefix_ram_bytes), static_cast<double>(process),
                               static_cast<double>(m.weights_file), static_cast<double>(port.prefix_disk_bytes)};
    for (const MemoryRow::Card& c : m.cards) {
        cards(c.bus, JsonObject()("weights", c.weights)("kv", c.conversations)("process", c.process ? Raw{json_text(c.process)} : Raw{"null"}));
        for (const uint64_t v : {c.weights, c.conversations, c.process}) all.push_back(static_cast<double>(v));
    }
    {
        const std::lock_guard<std::mutex> lock(memory_m_);
        memory_told_ = std::move(all);
    }
    return JsonObject()("cards", cards)("ram", JsonObject()("weights", m.weights_ram)("kv", m.conversations_ram)("cache", port.prefix_ram_bytes)("process", process))
        ("disk", JsonObject()("weights", m.weights_file)("cache", port.prefix_disk_bytes)).str();
}

// When something of it has become larger or smaller by what is worth a word. `exact`: nothing runs, and what is told now stands there for a while.
void Reporter::tell_memory(bool exact) {
    std::vector<double> before;
    {
        const std::lock_guard<std::mutex> lock(memory_m_);
        before = memory_told_;
    }
    const std::string json = memory_json();
    bool changed = false;
    {
        const std::lock_guard<std::mutex> lock(memory_m_);
        changed = before.size() != memory_told_.size();
        for (size_t i = 0; i < before.size() && !changed; ++i) {
            const double by = std::abs(memory_told_[i] - before[i]);
            changed = by > kLittle && (exact || by > kMuch || by > before[i] / 100.0);
        }
        if (!changed) memory_told_ = before;
    }
    if (changed) say_("{\"memory\":" + json + "}");
}

void Reporter::tell_health(bool look) {
    MemoryRow m;
    HealthRow h;
    metrics_.details(m, h);
    const bool found = h.repaired != health_told_.repaired || h.damaged != health_told_.damaged, passed = h.passes != health_told_.passes || h.on != health_told_.on;
    if (!found && !(look && passed)) return;
    health_told_ = h;
    say_(JsonObject()("health", JsonObject()("on", h.on)("at", h.last_pass < 0.0 ? Raw{"null"} : Raw{json_text(wall() - h.last_pass)})("passes", h.passes)("repaired", h.repaired)("damaged", h.damaged)).str());
}

}  // namespace bfuzed
