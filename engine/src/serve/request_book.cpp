#include "serve/request_book.hpp"

#include <algorithm>
#include <cctype>
#include <utility>

#include "serve/job.hpp"

namespace bfuzed {
namespace {
double seconds_of(std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); }

constexpr uint64_t kOwn = 1'000'000'000;                      // from here on the engine counts requests that came without a number
constexpr double kSettled = 0.25;                             // seconds until the speed of a reply can be told

}  // namespace

const char* request_phase_name(RequestPhase p) {
    switch (p) {
        case RequestPhase::Queued: return "queued";
        case RequestPhase::Prefill: return "prefill";
        case RequestPhase::Reasoning: return "reasoning";
        case RequestPhase::Generating: return "generating";
        case RequestPhase::Tool: return "tool";
    }
    return "queued";
}

double RequestBook::wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------------------------------------------------------- a request tells how it goes on

void RequestBook::Card::started() {
    const std::lock_guard<std::mutex> lock(book->mu_);
    ++taken_n;
    if (gone || phase != RequestPhase::Queued) return;        // another choice of the same request
    phase = RequestPhase::Prefill;
    taken = read_at = Clock::now();
    counted = 0;
    book->runs(+1, 0, taken);
    book->moved();
}

void RequestBook::Card::waits() {
    const std::lock_guard<std::mutex> lock(book->mu_);
    if (gone || --taken_n > 0 || phase != RequestPhase::Prefill) return;
    phase = RequestPhase::Queued;
    reached = -1;
    book->runs(-1, 0, Clock::now());
}

void RequestBook::Card::read(int cached, int now_at) {
    const std::lock_guard<std::mutex> lock(book->mu_);
    if (gone) return;
    cached_ = std::max(cached_, cached);
    reached = std::max(reached, now_at);
    if (phase != RequestPhase::Prefill) return;
    book->begins(*this);
    if (reached > std::max(cached_, counted)) read_at = Clock::now(), book->count_prompt(*this, reached, read_at);
}

void RequestBook::Card::tokens(int more, int more_reasoning, RequestPhase now_in) {
    const std::lock_guard<std::mutex> lock(book->mu_);
    if (gone) return;
    last = Clock::now();
    if (!has_first) {                                         // the prompt has been read. The first tokens came with its last piece: they say nothing about the speed of the others
        has_first = true;
        first = last;
        book->begins(*this);
        book->count_prompt(*this, of.prompt, last);
        book->runs(phase == RequestPhase::Prefill ? -1 : 0, +1, last);
    } else {
        book->pass(last);
        const double time = seconds_of(last - book->output_since_);
        book->output_since_ = last;
        book->sums_.output += static_cast<uint64_t>(more), book->sums_.output_seconds += time;
        book->open_.output += static_cast<uint64_t>(more), book->open_.output_seconds += time;
    }
    output_ += more;
    reasoning_ += more_reasoning;
    if (std::exchange(phase, now_in) != now_in) book->moved();
}

void RequestBook::Card::left() {
    const std::lock_guard<std::mutex> lock(book->mu_);
    has_left = true;
}

void RequestBook::Card::given_back() {
    const std::lock_guard<std::mutex> lock(book->mu_);
    if (gone) return;
    if (phase == RequestPhase::Prefill) book->runs(-1, 0, Clock::now());
    gone = true;
    std::erase_if(book->live_, [&](const std::shared_ptr<Card>& x) { return x.get() == this; });
    book->busy_ = !book->live_.empty();
}

void RequestBook::Card::ended(const std::string& how, const std::string& why, int cached, uint64_t drafted, uint64_t kept) {
    const std::lock_guard<std::mutex> lock(book->mu_);
    if (gone) return;
    if (end.empty() || how == "failed" || how == "cancelled") end = how, error = why;
    cached_ = std::max(cached_, cached);
    drafted_ += drafted, kept_ += kept;
    if (--open > 0) return;
    book->close(*this);
}

void RequestBook::moved() {
    ++moves_;
    if (watched_ && on_news) on_news();
}

// ---------------------------------------------------------------------------------------------------------------- the sums, and the seconds of work

// From now on so many more prompts are read and so many more replies written, or fewer.
void RequestBook::runs(int prefilling, int generating, Clock::time_point now) {
    pass(now);
    if (!ticking_) {
        open_ = Open();
        open_.until = now + std::chrono::seconds(1);
        if (worked_) open_.rest = seconds_of(now - rests_since_);
        ticking_ = worked_ = true;
    }
    if (prefilling_ == 0) prefill_since_ = now, prefill_was_ = -1.0;
    if (generating_ == 0) output_since_ = now, output_was_ = -1.0;
    prefilling_ += prefilling, generating_ += generating;
    open_.prefilled = open_.prefilled || prefilling_ > 0;
    open_.generated = open_.generated || generating_ > 0;
    if (prefilling_ + generating_ == 0) rests_since_ = now;
}

// The prompt of this one has been read up to `until`. The time since anybody has said so last goes with it: so the speed of a second is right although the pieces do not end where it does.
void RequestBook::count_prompt(Card& c, int until, Clock::time_point now) {
    if (c.phase != RequestPhase::Prefill) return;
    pass(now);
    const int from = std::max(c.counted, std::min(c.cached_, c.of.prompt));
    until = std::max(from, std::min(until, c.of.prompt));
    const uint64_t more = static_cast<uint64_t>(until - from);
    const double time = seconds_of(now - prefill_since_);
    c.counted = until;
    prefill_since_ = now;
    sums_.prefill += more, sums_.prefill_seconds += time;
    open_.prefill += more, open_.prefill_seconds += time;
}

void RequestBook::pass(Clock::time_point now) {
    while (ticking_ && now >= open_.until) {
        // While somebody was at it all the time and nobody said how far, it went on as before.
        const auto speed = [](uint64_t tokens, double time, bool on, double& was) {
            if (tokens > 0 && time > 0.0) return was = static_cast<double>(tokens) / time;
            return on ? was : 0.0;
        };
        Second s;
        s.n = ++second_n_;
        s.at = wall() - seconds_of(now - open_.until);
        s.output = speed(open_.output, open_.output_seconds, open_.generated, output_was_);
        s.prefill = speed(open_.prefill, open_.prefill_seconds, open_.prefilled, prefill_was_);
        s.rest = open_.rest;
        s.failed = open_.failed;
        seconds_.push_back(s);
        if (seconds_.size() > kSeconds) seconds_.pop_front();
        const Clock::time_point until = open_.until + std::chrono::seconds(1);
        open_ = Open();
        open_.until = until;
        open_.prefilled = prefilling_ > 0;
        open_.generated = generating_ > 0;
        ticking_ = open_.prefilled || open_.generated;
    }
}

// ---------------------------------------------------------------------------------------------------------------- the book

std::shared_ptr<RequestBook::Card> RequestBook::arrive(Arrival a) {
    auto c = std::make_shared<Card>();
    c->book = this;
    c->of = std::move(a);
    c->at = wall();
    c->open = std::max(1, c->of.choices);
    c->came = c->taken = c->first = c->last = c->read_at = Clock::now();
    const std::lock_guard<std::mutex> lock(mu_);
    if (!c->of.number) c->of.number = kOwn + ++own_;
    live_.push_back(c);
    busy_ = true;
    return c;
}

void RequestBook::set_jobs(const std::shared_ptr<Card>& card, const std::vector<std::shared_ptr<Job>>& jobs, uint64_t since) {
    const std::lock_guard<std::mutex> lock(mu_);
    card->jobs.assign(jobs.begin(), jobs.end());
    if (calls_ != since)
        for (const std::shared_ptr<Job>& j : jobs) j->cancel = true;
}

void RequestBook::withdraw(const std::shared_ptr<Card>& card) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (card->gone) return;
    card->gone = true;
    live_.erase(std::remove(live_.begin(), live_.end(), card), live_.end());
    busy_ = !live_.empty();
}

void RequestBook::refused(const Arrival& a, const std::string& end, const std::string& code, const std::string& why, int status) {
    Ended e;
    e.number = a.number;
    e.id = a.id;
    e.api = a.api;
    e.ended = wall();
    e.prompt = a.prompt;
    e.end = end;
    e.code = code;
    e.error = why;
    e.status = status;
    e.ran = a.ran;
    const std::lock_guard<std::mutex> lock(mu_);
    if (!e.number) e.number = kOwn + ++own_;
    tell(std::move(e));
}

void RequestBook::begins(Card& c) {
    if (std::exchange(c.told, true) || !on_news) return;
    ++moves_;                                                 // how much of its prompt was there already is known now
    news_.begun.push_back({c.of.number, c.of.prompt, std::min(c.cached_, c.of.prompt)});
    on_news();
}

void RequestBook::close(Card& c) {
    const Clock::time_point now = Clock::now();
    const bool prompt_only = !c.has_first && c.phase == RequestPhase::Prefill && c.end == "done";          // embeddings
    if (prompt_only) begins(c), count_prompt(c, c.of.prompt, now), c.first = now;
    const bool prefills = c.phase == RequestPhase::Prefill;
    if (prefills || c.has_first) runs(prefills ? -1 : 0, c.has_first ? -1 : 0, now);
    c.gone = true;

    Ended e;
    e.number = c.of.number;
    e.id = c.of.id;
    e.api = c.of.api;
    e.ended = wall();
    e.seconds = seconds_of(now - c.came);
    e.waited = c.taken_n > 0 ? seconds_of(c.taken - c.came) : e.seconds;
    e.prompt = c.of.prompt;
    e.cached = std::min(c.cached_, c.of.prompt);
    e.output = c.output_;
    e.reasoning = c.reasoning_;
    e.drafted = c.drafted_, e.kept = c.kept_;
    if (c.has_first || prompt_only) {
        e.prefill_seconds = seconds_of(c.first - c.taken);
        if (e.prompt - e.cached >= kEnough && e.prefill_seconds > 0.0) e.prefill = (e.prompt - e.cached) / e.prefill_seconds;
    }
    if (c.has_first) {
        e.first = seconds_of(c.first - c.came);
        e.output_seconds = seconds_of(c.last - c.first);
        if (e.output >= kEnough && e.output_seconds > 0.0) e.speed = (e.output - 1) / e.output_seconds;
    }
    e.end = c.end == "cancelled" && c.has_left ? "gone" : c.end == "length" && c.of.to_the_end ? "context" : c.end;
    e.error = c.error;
    e.ran = c.of.ran;
    open_.failed += ticking_ && e.end == "failed";
    live_.erase(std::remove_if(live_.begin(), live_.end(), [&](const std::shared_ptr<Card>& x) { return x.get() == &c; }), live_.end());
    busy_ = !live_.empty();
    tell(std::move(e));
}

void RequestBook::tell(Ended e) {
    ++sums_.ended;
    if (!on_news) return;
    news_.ended.push_back(std::move(e));
    on_news();
}

RequestBook::News RequestBook::take_news() {
    const std::lock_guard<std::mutex> lock(mu_);
    return std::exchange(news_, News());
}

bool RequestBook::cancel(uint64_t number) {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto& c : live_) {
        if (c->of.number != number) continue;
        for (const auto& w : c->jobs)
            if (const std::shared_ptr<Job> j = w.lock()) j->cancel = true;
        return true;
    }
    return false;
}

bool RequestBook::cancel(const std::string& id) {
    uint64_t number = 0;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& c : live_)
            if (c->of.id == id) number = c->of.number;
    }
    return number && cancel(number);
}

int RequestBook::cancel_all() {
    const std::lock_guard<std::mutex> lock(mu_);
    ++calls_;
    for (const auto& c : live_)
        for (const auto& w : c->jobs)
            if (const std::shared_ptr<Job> j = w.lock()) j->cancel = true;
    return static_cast<int>(live_.size());
}

RequestBook::Picture RequestBook::picture() const {
    Picture p;
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto& c : live_) {
        Row r;
        r.number = c->of.number;
        r.id = c->of.id;
        r.api = c->of.api;
        r.phase = c->phase;
        r.started = c->at;
        r.prompt = c->of.prompt;
        r.cached = std::min(c->cached_, r.prompt);
        r.read = c->has_first ? r.prompt : std::min(c->reached, r.prompt);
        r.output = c->output_;
        r.reasoning = c->reasoning_;
        if (c->phase == RequestPhase::Prefill && r.read > r.cached)
            if (const double t = seconds_of(c->read_at - c->taken); t > 0.0) r.read_speed = (r.read - r.cached) / t, r.left = (r.prompt - r.read) / r.read_speed;
        if (c->has_first && r.prompt - r.cached >= kEnough)
            if (const double t = seconds_of(c->first - c->taken); t > 0.0) r.prefill = (r.prompt - r.cached) / t;
        if (c->has_first && c->output_ > 1)                   // (several tokens come at once: the first moments say nothing)
            if (const double t = seconds_of(c->last - c->first); t >= kSettled) r.speed = (c->output_ - 1) / t;
        r.can_answer = c->phase == RequestPhase::Reasoning;
        (c->phase == RequestPhase::Queued ? p.queued : p.running).push_back(std::move(r));
    }
    p.sums = sums_;
    return p;
}

std::vector<RequestBook::Second> RequestBook::seconds(uint64_t behind) {
    const std::lock_guard<std::mutex> lock(mu_);
    pass(Clock::now());
    std::vector<Second> out;
    for (const Second& s : seconds_)
        if (s.n > behind) out.push_back(s);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------- names

std::string client_name(const std::string& agent) {
    std::string low = agent;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static constexpr struct { const char* piece; const char* name; } kKnown[] = {
        {"claude-cli", "Claude Code"}, {"claude-code", "Claude Code"}, {"codex", "Codex"}, {"open webui", "Open WebUI"}, {"open-webui", "Open WebUI"}, {"openwebui", "Open WebUI"},
        {"continue", "Continue"}, {"cline", "Cline"}, {"roo-code", "Roo Code"}, {"kilocode", "Kilo Code"}, {"opencode", "OpenCode"}, {"ai-sdk", "AI SDK"}, {"aider", "Aider"}, {"librechat", "LibreChat"}, {"anythingllm", "AnythingLLM"},
        {"sillytavern", "SillyTavern"}, {"langchain", "LangChain"}, {"litellm", "LiteLLM"}, {"asyncopenai/python", "OpenAI Python"}, {"openai/python", "OpenAI Python"}, {"openai/js", "OpenAI JavaScript"},
        {"asyncanthropic/python", "Anthropic Python"}, {"anthropic/python", "Anthropic Python"}, {"anthropic/js", "Anthropic JavaScript"}, {"vscode", "VS Code"}, {"cursor", "Cursor"}, {"zed/", "Zed"},
        {"python-requests", "Python"}, {"python-httpx", "Python"}, {"python-urllib", "Python"}, {"aiohttp", "Python"}, {"curl/", "curl"}, {"powershell", "PowerShell"}, {"postman", "Postman"}, {"node", "Node.js"},
        {"go-http-client", "Go"}, {"okhttp", "OkHttp"}, {"firefox/", "Browser"}, {"chrome/", "Browser"}, {"safari/", "Browser"}};
    for (const auto& k : kKnown)
        if (low.find(k.piece) != std::string::npos) return k.name;
    // whatever stands in front of the version, as long as it can be shown
    std::string name = agent.substr(0, agent.find_first_of("/(;"));
    while (!name.empty() && name.back() == ' ') name.pop_back();
    if (name.size() > 40) name.resize(40);
    if (std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32 || c > 126; })) return {};
    return name;
}

}  // namespace bfuzed
