#include "server/benchmark_module.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <utility>

#include "serve/api_json.hpp"
#include "server/statistics.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr int kAbout = 20;                                    // seconds, as long as nothing is known
constexpr double kDisturbs = 20.0;                            // percent of the GPU: a desktop with a film in a window takes less
constexpr uint64_t kAlways = 1;                               // the number in the prompt whose reply is measured
constexpr const char* kPlace = "#settings/hardware";

double number_of(const Json* j, const char* key) {
    double v = 0.0;
    if (j) json_number(j->get(key), v);
    return v;
}

std::string text_of(const Json* j, const char* key) {
    const Json* const v = j ? j->get(key) : nullptr;
    return v && v->is_str() ? v->s : std::string();
}

// With what a model runs, out of the topic of its settings: those of the model, and of the memory it may take. Where the engine does not have a new value yet, it is the old one that was measured.
std::map<std::string, BenchmarkRun::Set> settings_in(const std::string& topic) {
    // Paths, names and texts say nothing about the speed. A size that Auto finds follows the memory that is free at that moment: it is told as Auto, else no two runs would be alike.
    constexpr const char* kSilent[] = {"folder", "file", "text", "long", "pairs", "state"};
    std::map<std::string, BenchmarkRun::Set> all;
    Json j;
    std::string err;
    if (!json_parse(topic, j, err)) return all;
    const Json* const items = j.get("items");
    if (!items || items->type != Json::Obj) return all;
    for (const auto& [key, i] : items->o) {
        const std::string scope = text_of(&i, "scope");
        if (scope != "model" && !(scope == "computer" && text_of(&i, "subject") == "memory")) continue;
        const std::string kind = text_of(&i, "kind");
        if (std::find(std::begin(kSilent), std::end(kSilent), kind) != std::end(kSilent)) continue;
        bool waits = false;
        json_bool(i.get("waits"), waits);
        std::string text = waits ? text_of(&i, "now_text") : text_of(&i, "text");
        if (text.empty()) text = kind == "size" ? "Auto" : text_of(i.get("auto"), "text");
        const std::string title = text_of(&i, "title");
        if (!title.empty() && !text.empty()) all[key] = {title, text};
    }
    return all;
}

}  // namespace

// The client of these requests: it keeps the answer, and may leave before it has come.
class BenchmarkModule::Ear : public Conn {
public:
    using Conn::send;
    ~Ear() override { if (late_.joinable()) late_.join(); }
    bool send(const char* data, size_t n) override {
        const std::lock_guard<std::mutex> lock(mu_);
        if (left_) return false;
        all_.append(data, n);
        return true;
    }
    bool peer_closed() override {
        const std::lock_guard<std::mutex> lock(mu_);
        return left_;
    }
    void on_gone(std::function<void()> gone) override {
        std::thread before;
        const std::lock_guard<std::mutex> one(call_mu_);      // (when it returns the one before is not running)
        {
            const std::lock_guard<std::mutex> lock(mu_);
            gone_ = std::move(gone);
            before = std::move(late_);
            if (left_ && gone_) late_ = std::thread(std::exchange(gone_, {}));
        }
        if (before.joinable()) before.join();
    }
    void leave() {
        const std::lock_guard<std::mutex> one(call_mu_);
        std::function<void()> gone;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            left_ = true;
            gone = std::exchange(gone_, {});
        }
        if (gone) gone();
    }
    std::string all() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return all_;
    }

private:
    std::mutex call_mu_;
    mutable std::mutex mu_;
    std::string all_;
    std::function<void()> gone_;
    std::thread late_;
    bool left_ = false;
};

BenchmarkModule::BenchmarkModule(Board& board, Notes& notes, const std::string& file) : board_(board), notes_(notes), runs_(file) {}

void BenchmarkModule::start() {
    std::string note;
    runs_.read(note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    board_.on_change({"engine"}, [this] { put(true); });
    put();
}

void BenchmarkModule::stop() {
    std::thread t;
    std::shared_ptr<Ear> ear;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        over_ = cancelled_ = true;
        ear = ear_;
        t = std::move(thread_);
    }
    if (ear) ear->leave();
    if (t.joinable()) t.join();
}

void BenchmarkModule::loaded(const std::string& level, double seconds) {
    const std::lock_guard<std::mutex> lock(mu_);
    loads_[level] = seconds;
}

void BenchmarkModule::engine_says(const Json& report) {
    const Json* const m = report.get("memory");
    if (!m) return;
    double on_cards = 0.0;
    if (const Json* cards = m->get("cards"))
        for (const auto& [bus, card] : cards->o) on_cards += number_of(&card, "weights");
    const double all = on_cards + number_of(m->get("ram"), "weights") + number_of(m->get("disk"), "weights");
    const std::lock_guard<std::mutex> lock(mu_);
    if (all > 0.0) in_vram_ = on_cards / all;
}

// ---------------------------------------------------------------------------------------------------------------------
// The topic
// ---------------------------------------------------------------------------------------------------------------------

std::string BenchmarkModule::json(const std::string& level) const {
    const std::vector<BenchmarkRun> all = runs_.of(level);
    const auto rows = [](const std::map<std::string, BenchmarkRow>& of) {
        JsonObject o;
        for (const char* step : kBenchmarkSteps)
            if (const auto r = of.find(step); r != of.end()) o(step, to_json(r->second));
        return o;
    };
    JsonObject runs;
    for (const BenchmarkRun& r : all)
        runs(r.id(), JsonObject()("at", r.at)("level", r.level.substr(r.level.find('/') + 1))("name", r.name)("loaded_seconds", r.loaded_seconds > 0.0 ? std::optional(r.loaded_seconds) : std::nullopt)("rows", rows(r.rows))(
            "different", different(r, all.front()))("disturbed", text_or_null(r.disturbed)));
    JsonObject o;
    if (now_) o("running", JsonObject()("step", text_or_null(now_->step))("left", now_->left)("rows", rows(now_->rows)));
    else o("running", nullptr);
    return o("id", text_or_null(level))("runs", runs).str();
}

void BenchmarkModule::put(bool only_new_level) {
    const std::lock_guard<std::mutex> one(put_mu_);           // before the question which level it is: the newest answer goes out last
    const std::optional<Level> level = engine().level;
    const std::string id = level ? level->id : "";
    std::string text;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (only_new_level && id == shown_) return;
        shown_ = id;
        text = json(id);
    }
    board_.put("benchmark", std::move(text));
}

// ---------------------------------------------------------------------------------------------------------------------
// A run
// ---------------------------------------------------------------------------------------------------------------------

bool BenchmarkModule::ask(const Level& level, const std::string& prompt, int most, BenchmarkRow& row, std::string& err) {
    HttpRequest q;
    q.method = "POST", q.path = q.target = "/v1/chat/completions", q.peer = "127.0.0.1";
    q.headers = {{"content-type", "application/json"}, {"x-title", "Benchmark"}, {"x-bfuzed-test", "1"}, {"x-bfuzed-alone", "1"}};
    q.body = JsonObject()("model", level.title())("messages", JsonArray()(JsonObject()("role", "user")("content", prompt)))("max_tokens", most)("seed", 1).str();
    const auto ear = std::make_shared<Ear>();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (cancelled_) return false;
        ear_ = ear;
    }
    const Caller who{true, true, true, "", ""};
    Asked a{q, *ear, who, q.path, "", "", Json(), false};
    chat(a);
    ear->on_gone({});
    {
        const std::lock_guard<std::mutex> lock(mu_);
        ear_.reset();
        if (cancelled_) return false;
    }
    const std::string all = ear->all();
    const size_t head = all.find("\r\n\r\n");
    const int status = all.size() > 12 ? std::atoi(all.c_str() + 9) : 0;
    Json j;
    if (head == std::string::npos || !json_parse(all.substr(head + 4), j, err)) return err = "The engine did not answer.", false;
    if (status != 200) {
        const Json* const e = j.get("error");
        const Json* const m = e ? e->get("message") : nullptr;
        return err = m && m->is_str() ? m->s : "The engine did not answer.", false;
    }
    const Json* const t = j.get("timings");
    row.prompt = static_cast<int>(number_of(t, "prompt_n") + number_of(t, "cache_n")), row.output = static_cast<int>(number_of(t, "predicted_n"));
    row.prefill = number_of(t, "prompt_per_second"), row.first = number_of(t, "prompt_ms") / 1000.0, row.speed = number_of(t, "predicted_per_second");
    if (row.prefill <= 0.0 || (most > 1 && row.speed <= 0.0)) return err = "The model wrote nothing.", false;
    return true;
}

void BenchmarkModule::run(const Level level, int context) {
    BenchmarkRun r;
    r.level = level.id, r.name = level.brief();
    const std::vector<BenchmarkRun> before = runs_.of(level.id);
    const auto last = [&](const char* step) { return before.empty() ? BenchmarkSize{} : before.front().rows.at(step).size; };
    const uint64_t number = static_cast<uint64_t>(wall_now() * 1000.0);

    // Two that nobody sees: a short one wakes the GPU and says about how fast this computer is; on a fast one a longer one behind it, because much of what an engine does for the first time takes longer than ever again.
    BenchmarkRow first;
    std::string err;
    bool good = ask(level, benchmark_prompt("chat", 100, number), 48, first, err);
    if (good && first.speed > 60.0) good = ask(level, benchmark_prompt("chat", 800, number), 256, first, err);
    if (good && others)
        if (const std::optional<double> busy = others(); busy && *busy >= kDisturbs) r.disturbed = "Another program used the GPU (" + std::to_string(static_cast<int>(std::lround(*busy))) + " %).";
    double prefill = first.prefill, speed = first.speed;
    for (size_t i = 0; good && i < std::size(kBenchmarkSteps); ++i) {
        const char* const step = kBenchmarkSteps[i];
        const BenchmarkSize size = benchmark_size(step, prefill, speed, context, last(step));
        double left = 0.0;
        for (size_t k = i; k < std::size(kBenchmarkSteps); ++k) left += benchmark_seconds(benchmark_size(kBenchmarkSteps[k], prefill, speed, context, last(kBenchmarkSteps[k])), prefill, speed);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            now_ = Now{step, std::max(1, static_cast<int>(std::ceil(left))), r.rows};
        }
        put();
        BenchmarkRow read, wrote;
        good = ask(level, benchmark_prompt(step, size.prompt, number + i + 1), 1, read, err) && ask(level, benchmark_prompt(step, size.prompt, kAlways), size.output, wrote, err);
        if (!good) break;
        prefill = read.prefill, speed = wrote.speed;
        r.rows[step] = {size, read.prompt, wrote.output, read.prefill, read.first, wrote.speed};
    }
    if (good) {
        r.at = wall_now();
        r.set = settings_in(board_.get("settings:" + level.family));
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (const auto s = loads_.find(level.id); s != loads_.end()) r.loaded_seconds = s->second;
            r.set["in-vram"] = {"Model in VRAM", std::to_string(static_cast<int>(std::floor(in_vram_ * 100.0 + 0.005))) + " %"};
        }
        const BenchmarkRow &chat_row = r.rows["chat"], &code = r.rows["code"], &longest = r.rows["long"];
        console::detail("Benchmark of %s: chat %.0f tokens/s, code %.0f, long prompt %.0f; prefill %s tokens/s with %s tokens.%s%s\n", console::ours(level.title()), chat_row.speed, code.speed, longest.speed,
                        console::ours(console::grouped(std::llround(longest.prefill))), console::ours(console::grouped(longest.prompt)), r.disturbed.empty() ? "" : " ", console::ours(r.disturbed));
        if (std::string trouble; !runs_.add(r, trouble)) console::warn("benchmark not saved: %s\n", console::reason(trouble));
    }
    bool silent;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        now_.reset();
        silent = cancelled_;
    }
    put();
    if (!good && !silent) notes_.tell("benchmark", "The benchmark was not finished. " + err, kPlace, {}, true);
    if (good && measured) measured();
}

void BenchmarkModule::begin(Asked& a) {
    bool over, runs;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        over = over_, runs = now_.has_value();
    }
    if (over) return a.refuse(503, "ending", "The server is ending.");
    if (runs) return a.reply(JsonObject()("state", "running"), 202);
    const Engine s = engine();
    const std::string when = a.text("when");
    if (!s.loaded || !s.level) return a.refuse(503, "not_loaded", "Load a model first: the benchmark measures the loaded one.");
    const int busy = s.requests;
    if (busy > 0 && when.empty())
        return a.refuse(409, "busy", busy == 1 ? "1 request is running." : std::to_string(busy) + " requests are running.", {}, JsonObject()("running", busy)("clients", clients ? clients() : std::vector<std::string>()));
    if (busy > 0 && when == "now" && cancel_all) cancel_all();
    Json topic;
    std::string err;
    json_parse(board_.get("engine"), topic, err);
    const int context = static_cast<int>(number_of(topic.get("loaded"), "context"));
    std::thread ended;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!now_ && !over_) {
            ended = std::move(thread_);                       // (that of the run before: it has nothing left to do)
            now_ = Now{"", kAbout, {}};
            cancelled_ = false;
        }
    }
    if (ended.joinable()) ended.join();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!thread_.joinable() && now_ && !over_) thread_ = std::thread([this, level = *s.level, context] { run(level, context); });
    }
    put();
    a.reply(JsonObject()("state", "running"), 202);
}

std::vector<Route> BenchmarkModule::routes() {
    return {{"POST", "/v1/benchmark", Right::Manage, [this](Asked& a) { begin(a); }},
            {"POST", "/v1/benchmark/cancel", Right::Manage, [this](Asked& a) {
                std::shared_ptr<Ear> ear;
                {
                    const std::lock_guard<std::mutex> lock(mu_);
                    if (now_) cancelled_ = true, ear = ear_;
                }
                if (ear) ear->leave();
                a.reply("{}");
            }},
            {"GET", "/v1/benchmark", Right::Manage, [this](Asked& a) {
                const std::string level = a.param("model");
                const std::optional<Level> now = engine().level;
                std::string text;
                {
                    const std::lock_guard<std::mutex> lock(mu_);
                    text = json(level.empty() && now ? now->id : level);
                }
                a.reply(text);
            }}};
}

}  // namespace bfuzed
