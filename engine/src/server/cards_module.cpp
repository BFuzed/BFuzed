#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <fstream>
#endif

#include "server/cards_module.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <utility>

#include "memory/memory_now.hpp"
#include "platform/computer.hpp"
#include "platform/helper.hpp"
#include "serve/api_json.hpp"
#include "util/console.hpp"
#ifdef _WIN32
#include "platform/cards.hpp"
#endif

namespace bfuzed {
namespace {
constexpr double kWorking = 1.0, kAtRest = 5.0;               // seconds between two looks
constexpr double kAfterChange = 0.5, kChanging = 3.0;          // an engine has come or gone: the memory follows within a moment, so for these three seconds it is looked at so often
constexpr double kSettles = 0.15;                              // and what was read before this time after it is not the truth any more
constexpr double kPatience = 0.1;                             // so long somebody who asks waits for a look
constexpr double kAnswer = 10.0;                              // the engine program tells of the cards in 30 ms; the first time after a start of the computer it is read from the drive
constexpr double kWord = 2.0;                                 // so long the engine's word of how much the cards work is that of now: it comes twice a second while requests run
constexpr size_t kHolders = 8;

double number_of(const Json& j, const char* key) {
    double v = 0.0;
    json_number(j.get(key), v);
    return v;
}
std::optional<double> maybe(const Json& j, const char* key) {
    double v = 0.0;
    return json_number(j.get(key), v) ? std::optional(v) : std::nullopt;
}
std::string text_of(const Json& j, const char* key) {
    const Json* x = j.get(key);
    return x && x->is_str() ? x->s : "";
}

bool ours(const std::string& program) {                       // the engine itself: the topic tells apart what it holds
    std::string s = program.substr(0, 6);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "bfuzed";
}

static void largest_first(std::vector<CardHolder>& all) {
    std::stable_sort(all.begin(), all.end(), [](const CardHolder& a, const CardHolder& b) { return a.bytes > b.bytes; });
}

}  // namespace

bool read_cards(const std::string& line, Cards& out) {
    Json j;
    std::string err;
    if (!json_parse(line, j, err) || j.type != Json::Obj || !j.get("cards")) return false;
    out = {};
    out.driver = text_of(j, "driver"), out.why = text_of(j, "why");
    for (const Json& x : j.get("cards")->a) {
        Card c;
        c.index = static_cast<int>(number_of(x, "index")), c.name = text_of(x, "name"), c.bus = text_of(x, "bus");
        json_bool(x.get("supported"), c.supported);
        c.total = static_cast<uint64_t>(number_of(x, "total"));
        c.used = x.get("free") && x.get("free")->type == Json::Num ? c.total - std::min(c.total, static_cast<uint64_t>(number_of(x, "free"))) : static_cast<uint64_t>(number_of(x, "used"));
        c.load = maybe(x, "load"), c.temperature = maybe(x, "temperature"), c.power = maybe(x, "power"), c.power_limit = maybe(x, "power_limit"), c.clock = maybe(x, "clock");
        c.pcie_in = maybe(x, "pcie_in"), c.pcie_out = maybe(x, "pcie_out");
        const std::string slowed = text_of(x, "slowed");
        c.slowed = slowed == "hot" ? "heat" : slowed;
        if (const Json* link = x.get("link"); link && number_of(*link, "best_width") > 0) c.link = "PCIe " + json_text(number_of(*link, "best_generation"), 0) + ".0 x" + json_text(number_of(*link, "best_width"), 0);
        out.cards.push_back(std::move(c));
    }
    if (const Json* others = j.get("others"))
        for (const Json& x : others->a)
            if (x.is_str()) out.others.push_back(x.s);
    if (const Json* holders = j.get("holders"))
        for (const Json& x : holders->a)
            if (const std::string name = text_of(x, "name"); !ours(name)) out.holders.push_back({static_cast<int>(number_of(x, "card")), name, static_cast<uint64_t>(number_of(x, "bytes")), text_of(x, "path")});
    largest_first(out.holders);
    return true;
}

namespace {
// The engine program as a source: it says a line a second for as long as somebody looks.
class EngineSource : public CardSource {
public:
    explicit EngineSource(std::string program) : program_(std::move(program)) {}
    void watch(bool on) override {
        if (!on) {
            helper_.reset();
            return;
        }
        if (helper_) return;
        helper_ = std::make_unique<Helper>([this](const std::string& line) {
            Cards c;
            if (!read_cards(line, c)) return;
            const std::lock_guard<std::mutex> lock(mu_);
            c.at = rule_now();
            last_ = std::move(c), ++lines_;
            news_.notify_all();
        });
        std::string err;
        if (!helper_->start(program_, {"--cards", "--every", "1"}, err)) {
            console::detail("The cards are not looked at: %s\n", console::reason(err));
            helper_.reset();
        }
    }
    Cards look() override {
        if (!helper_) {
            Cards c;
            const std::optional<std::string> said = ask_helper(program_, {"--cards"}, kAnswer);
            if (said) read_cards(*said, c);
            c.at = rule_now();
            return c;
        }
        std::unique_lock<std::mutex> lock(mu_);
        news_.wait_for(lock, std::chrono::milliseconds(1500), [this] { return lines_ != given_; });
        given_ = lines_;
        return last_;
    }

private:
    const std::string program_;
    std::unique_ptr<Helper> helper_;
    std::mutex mu_;
    std::condition_variable news_;
    Cards last_;
    uint64_t lines_ = 0, given_ = 0;
};

#ifdef _WIN32
class SystemSource : public CardSource {
public:
    void watch(bool) override {}
    Cards look() override {
        if (!cards_) cards_ = std::make_unique<SystemCards>(), cards_->now();                               // (the load is that since the call before)
        Cards out;
        int index = 0;
        for (const SystemCard& s : cards_->now()) {
            Card c;
            c.index = index, c.name = s.name, c.bus = s.bus, c.total = s.total, c.used = s.used, c.ram = s.ram, c.load = s.load, c.temperature = s.temperature, c.clock = s.clock, c.power = s.power_share;
            c.slowed = s.hot ? "heat" : "";
            for (const CardUser& u : cards_->users(s.bus))
                if (!ours(u.program)) out.holders.push_back({index, u.name, u.bytes, u.program});
            out.cards.push_back(std::move(c));
            ++index;
        }
        largest_first(out.holders);
        out.others = cards_->others();
        out.at = rule_now();
        return out;
    }

private:
    std::unique_ptr<SystemCards> cards_;
};
#endif

// Percent of all cores since the last call.
class Processor {
public:
    std::optional<double> load() {
        uint64_t busy = 0, all = 0;
#ifdef _WIN32
        FILETIME idle, kernel, user;
        if (!GetSystemTimes(&idle, &kernel, &user)) return {};
        const auto n = [](const FILETIME& t) { return static_cast<uint64_t>(t.dwHighDateTime) << 32 | t.dwLowDateTime; };
        all = n(kernel) + n(user), busy = all - n(idle);      // kernel holds idle
#else
        std::ifstream f("/proc/stat");
        std::string word;
        f >> word;
        uint64_t v = 0;
        for (int i = 0; i < 8 && f >> v; ++i) all += v, busy += i == 3 || i == 4 ? 0 : v;                   // idle, iowait
#endif
        const uint64_t a = all - std::exchange(all_, all), b = busy - std::exchange(busy_, busy);
        return a == 0 || a == all ? std::nullopt : std::optional(100.0 * static_cast<double>(b) / static_cast<double>(a));
    }

private:
    uint64_t busy_ = 0, all_ = 0;
};

}  // namespace

std::unique_ptr<CardSource> card_source(const std::string& engine_program) {
#ifdef _WIN32
    (void)engine_program;
    return std::make_unique<SystemSource>();
#else
    return std::make_unique<EngineSource>(engine_program);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------

struct CardsModule::Shared {
    std::mutex mu;
    std::condition_variable news;                             // a look is done, somebody wants one, it is over
    std::unique_ptr<CardSource> source;                       // of the thread that looks
    bool wanted = false, asked = false, runs = false, over = false, busy = false, working = false;          // busy: the thread uses the module
    Cards last;
    Cards all;                                                // by the engine program's word: which of them it runs on, their limits, the driver
    bool known = false;
    Processor processor;
    // what the engine has said
    Json memory, health, works;                               // works: percent of each card by its bus, by the driver's own count
    double works_at = -1e9;                                   // when it said so (rule clock)
    bool engine = false;
    bool comes = false, first = false;                        // a load has begun, and the engine has not said yet what it holds; what others hold has to be read once more, because the last look is long ago
    std::map<std::string, double> others;                     // bytes that everybody else holds: of each card by its bus, and "" the RAM. While a model loads, what goes beyond is its own
    std::string main_bus;                                     // the card that the engine works on first
    double changed = -1e9;                                    // an engine has come or gone (rule clock)

    bool quick() const { return rule_now() < changed + kChanging; }
    void change() { changed = rule_now(), asked = true, news.notify_all(); }
};

CardsModule::CardsModule(Board& board, Timers& timers, std::string engine_program) : board_(board), timers_(timers), program_(std::move(engine_program)), s_(std::make_shared<Shared>()) {
    s_->source = card_source(program_);
    // whoever looks at the levels wants to know what fits, and that follows the memory
    for (const char* topic : {"memory", "readings", "library"}) board_.on_wanted(topic, [this](const std::string&, bool) { wanted(board_.wanted("memory") || board_.wanted("readings") || board_.wanted("library")); });
}
CardsModule::~CardsModule() { stop(); }

void CardsModule::start() { look_at_all(); }

void CardsModule::stop() {
    std::unique_lock<std::mutex> lock(s_->mu);
    s_->over = true;
    s_->news.notify_all();
    s_->news.wait(lock, [this] { return !s_->busy; });        // (one that hangs in the driver does not touch this any more)
    s_->news.wait_for(lock, std::chrono::milliseconds(300), [this] { return !s_->runs; });
}

void CardsModule::wanted(bool on) {
    const std::lock_guard<std::mutex> lock(s_->mu);
    s_->wanted = on;
    s_->news.notify_all();
    if (on && !s_->runs && !s_->over) s_->runs = true, std::thread([this] { tick(); }).detach();
}

void CardsModule::tick() {
    const std::shared_ptr<Shared> s = s_;                     // `this` may be gone when a look comes back
    std::unique_lock<std::mutex> lock(s->mu);
    while (!s->over && (s->wanted || s->asked || s->quick())) {
        const bool watch = s->wanted || s->quick();
        s->asked = false;
        lock.unlock();
        s->source->watch(watch);
        Cards c = s->source->look();
        lock.lock();
        if (s->over) break;
        if (c.at < s->changed + kSettles) {                   // read before, or while the memory was still being given back
            s->asked = true;
            s->news.wait_for(lock, std::chrono::duration<double>(kSettles), [&] { return s->over; });
            continue;
        }
        for (Card& card : c.cards)                            // Windows tells the power as a share of what the card may take
            for (const Card& k : s->all.cards)
                if (same_bus(k.bus, card.bus)) {
                    card.supported = k.supported;
                    if (!card.power_limit) card.power_limit = k.power_limit, card.power = card.power && k.power_limit ? std::optional(*card.power * *k.power_limit / 100.0) : std::nullopt;
                }
        if (!s->all.cards.empty() && c.driver.empty()) c.driver = s->all.driver;
        if (c.cards.empty() && c.why.empty()) c.why = s->all.why;
        if (c.others.empty()) c.others = s->all.others;
        for (Card& card : c.cards)
            if (!card.power_limit) card.power.reset();
        if (s->engine && rule_now() < s->works_at + kWord)    // what Windows counts stands still for seconds while a card computes
            for (Card& card : c.cards)
                for (const auto& [bus, percent] : s->works.o)
                    if (double v = 0.0; same_bus(bus, card.bus) && json_number(&percent, v)) card.load = v;
        s->last = c;
        s->busy = true;
        s->news.notify_all();
        lock.unlock();
        put(c);
        for (const auto& f : lookers_) f(c);
        lock.lock();
        s->busy = false;
        s->news.notify_all();
        if (s->wanted || s->quick()) s->news.wait_for(lock, std::chrono::duration<double>(s->quick() ? kAfterChange : s->working ? kWorking : kAtRest), [&, w = s->working] { return s->over || (!s->wanted && !s->quick()) || s->asked || s->working != w; });
    }
    lock.unlock();
    if (s->source) s->source->watch(false);
    lock.lock();
    s->runs = false;
    s->news.notify_all();
}

Cards CardsModule::now(double age) {
    std::unique_lock<std::mutex> lock(s_->mu);
    const double from = rule_now();
    if (s_->over || (s_->last.at > s_->changed + kSettles && s_->last.at > 0.0 && from - s_->last.at <= age)) return s_->last;
    s_->asked = true;
    s_->news.notify_all();
    if (!s_->runs) s_->runs = true, std::thread([this] { tick(); }).detach();
    s_->news.wait_for(lock, std::chrono::duration<double>(kPatience), [&] { return s_->over || s_->last.at >= from; });
    return s_->last;
}

std::optional<Cards> CardsModule::all() const {
    const std::lock_guard<std::mutex> lock(s_->mu);
    return s_->known ? std::optional(s_->all) : std::nullopt;
}

uint64_t CardsModule::held(const std::string& bus) const {
    const std::lock_guard<std::mutex> lock(s_->mu);
    if (!s_->engine) return 0;
    double bytes = 0.0;
    const auto add = [&](const Json& x) { bytes += std::max(number_of(x, "process"), number_of(x, "weights") + number_of(x, "kv") + number_of(x, "cache")); };
    if (const Json* ram = s_->memory.get("ram"); ram && bus.empty()) add(*ram);
    if (const Json* cards = s_->memory.get("cards"); cards && !bus.empty())
        for (const auto& [b, x] : cards->o)
            if (same_bus(b, bus)) add(x);
    return static_cast<uint64_t>(bytes);
}

uint64_t CardsModule::ours(const std::string& bus) const {
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (!s_->engine) {
            const auto o = s_->others.find(bus);
            if ((!s_->comes && !s_->quick()) || s_->first || o == s_->others.end()) return 0;
            double used = static_cast<double>(host_total_now()) - static_cast<double>(host_available_now());
            if (!bus.empty()) {
                used = 0.0;
                for (const Card& k : s_->last.cards)
                    if (same_bus(k.bus, bus)) used = static_cast<double>(k.used);
            }
            return static_cast<uint64_t>(std::max(0.0, used - o->second));
        }
    }
    return held(bus);
}

void CardsModule::look_at_all() {
    std::thread([s = s_, this] {
        Cards c;
        const std::optional<std::string> said = ask_helper(program_, {"--cards"}, kAnswer);
        if (!said || !read_cards(*said, c)) return;
        {
            const std::lock_guard<std::mutex> lock(s->mu);
            if (s->over) return;
            s->all = c, s->known = true, s->busy = true;
            if (s->last.at == 0.0) s->last = c, s->last.at = rule_now();
        }
        for (const auto& f : hearers_) f();
        const std::lock_guard<std::mutex> lock(s->mu);
        s->busy = false;
        s->news.notify_all();
    }).detach();
}

// ---------------------------------------------------------------------------------------------------------------------
// What the engine and the keeper tell
// ---------------------------------------------------------------------------------------------------------------------

void CardsModule::engine_says(const Json& report) {
    const std::lock_guard<std::mutex> lock(s_->mu);
    if (const Json* m = report.get("memory")) {
        s_->memory = *m, s_->comes = s_->first = false;
        if (!std::exchange(s_->engine, true)) begin_looking();
        if (const Json* cards = m->get("cards"); cards && !cards->o.empty()) s_->main_bus = cards->o.front().first;
        s_->asked = true;
        s_->news.notify_all();
    }
    if (const Json* h = report.get("health")) s_->health = *h, s_->asked = true, s_->news.notify_all();
    if (const Json* w = report.get("work"))
        if (const Json* cards = w->get("cards"); cards && !cards->o.empty()) s_->works = *cards, s_->works_at = rule_now();
}

void CardsModule::engine_gone() {
    const std::lock_guard<std::mutex> lock(s_->mu);
    s_->engine = s_->comes = s_->first = false;
    s_->memory = s_->health = Json();
    begin_looking();
}

void CardsModule::engine_comes() {
    const std::lock_guard<std::mutex> lock(s_->mu);
    if (s_->engine || std::exchange(s_->comes, true)) return;
    s_->first = rule_now() - s_->last.at > kAtRest + 1.0;     // it takes the engine some tenths of a second to come to the card: this look is there before
    ask();
}

void CardsModule::no_engine() {
    const std::lock_guard<std::mutex> lock(s_->mu);
    s_->comes = s_->first = false;
}

void CardsModule::look() {
    const std::lock_guard<std::mutex> lock(s_->mu);
    ask();
}

// The lock is held: one look, whoever wants it.
void CardsModule::ask() {
    s_->asked = true;
    s_->news.notify_all();
    if (!s_->runs && !s_->over) s_->runs = true, std::thread([this] { tick(); }).detach();
}

// The lock is held: an engine has come or gone, and somebody has to see what became of the memory.
void CardsModule::begin_looking() {
    s_->change();
    ask();
}

void CardsModule::working(bool on) {
    const std::lock_guard<std::mutex> lock(s_->mu);
    if (std::exchange(s_->working, on) != on) s_->news.notify_all();
}

// ---------------------------------------------------------------------------------------------------------------------
// The topics
// ---------------------------------------------------------------------------------------------------------------------

void CardsModule::put(const Cards& c) {
    Json memory, health;
    bool engine = false, moving = false, first = false;
    std::string main_bus;
    std::map<std::string, double> others;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        memory = s_->memory, health = s_->health, engine = s_->engine, moving = s_->comes || s_->working || s_->quick(), first = std::exchange(s_->first, false), main_bus = s_->main_bus, others = s_->others;
    }
    const uint64_t ram_total = host_total_now(), ram_free = host_available_now();
    const bool coming = !engine && moving && !first;                    // a model is being loaded and has not told anything yet, or one has just gone and the driver still takes its memory back
    const auto held_on = [&](const std::string& bus) -> const Json* {
        const Json* cards = memory.get("cards");
        if (engine && cards)
            for (const auto& [b, x] : cards->o)
                if (same_bus(b, bus)) return &x;
        return nullptr;
    };
    const auto n = [](double v) { return Raw{json_text(std::max(0.0, v), 0)}; };

    const Card* main = nullptr;
    for (const Card& k : c.cards)
        if (!main_bus.empty() && same_bus(k.bus, main_bus)) main = &k;
    for (const Card& k : c.cards)
        if (!main && k.supported) main = &k;
    JsonObject cards, readings;
    int second = 1;
    for (const Card& k : c.cards) {
        const Json* const held = held_on(k.bus);
        const double used = static_cast<double>(k.used), weights = held ? number_of(*held, "weights") : 0.0, kv = held ? number_of(*held, "kv") : 0.0;
        const double process = held ? std::max(number_of(*held, "process"), weights + kv) : 0.0;
        JsonObject parts;
        if (coming && others.count(k.bus)) {
            const double fresh = std::max(0.0, used - others[k.bus]);
            parts("weights", n(fresh))("kv", 0)("buffers", 0)("others", n(used - fresh));
        } else {
            others[k.bus] = std::max(0.0, used - process);
            parts("weights", n(weights))("kv", n(kv))("buffers", n(process - weights - kv))("others", n(used - process));
        }
        const bool is_main = &k == main, is_second = !is_main && held;
        const JsonObject one = JsonObject()("order", is_main ? 0 : second++)("name", k.name)("role", is_main ? "main" : is_second ? "second" : "unused")("total", k.total)("used", k.used)("free", k.free())
                                           ("reserved", held ? n(number_of(*held, "reserved")) : Raw{"0"})("supported", k.supported)("parts", parts);
        cards(std::to_string(k.index), one);
        readings(std::to_string(k.index), JsonObject()("load", k.load ? Raw{json_text(*k.load, 0)} : Raw{"null"})("temperature", k.temperature ? Raw{json_text(*k.temperature, 0)} : Raw{"null"})
                                                      ("power", k.power ? Raw{json_text(*k.power, 0)} : Raw{"null"})("power_limit", k.power_limit ? Raw{json_text(*k.power_limit, 0)} : Raw{"null"})
                                                      ("clock", k.clock ? Raw{json_text(*k.clock, 0)} : Raw{"null"})("pcie_in", k.pcie_in)("pcie_out", k.pcie_out)("slowed", text_or_null(k.slowed)));
    }
    const Json none, *const r = engine ? memory.get("ram") : nullptr, &ram = r ? *r : none;
    const double used = static_cast<double>(ram_total - std::min(ram_free, ram_total)), weights = number_of(ram, "weights"), kv = number_of(ram, "kv"), cache = number_of(ram, "cache");
    const double process = std::max(number_of(ram, "process"), weights + kv + cache);
    JsonObject parts;
    if (coming && others.count("")) {
        const double fresh = std::max(0.0, used - others[""]);
        parts("weights", n(fresh))("kv", 0)("cache", 0)("buffers", 0)("others", n(used - fresh));
    } else {
        others[""] = std::max(0.0, used - process);
        parts("weights", n(weights))("kv", n(kv))("cache", n(cache))("buffers", n(process - weights - kv - cache))("others", n(used - process));
    }
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        s_->others = others;
    }
    const Json* const drive = engine ? memory.get("disk") : nullptr;
    std::error_code ec;
    const std::string folder = models_folder ? models_folder() : std::string();
    const std::filesystem::space_info room = folder.empty() ? std::filesystem::space_info() : std::filesystem::space(std::filesystem::path(reinterpret_cast<const char8_t*>(folder.c_str())), ec);
    struct Holds { std::string name, path; uint64_t bytes = 0; int most = 0; JsonObject cards; };           // one program, on all cards together
    std::vector<Holds> list;
    for (const CardHolder& h : c.holders) {                   // (the largest first: so the first card is the one where it holds most)
        auto at = std::find_if(list.begin(), list.end(), [&](const Holds& x) { return x.name == h.name; });
        if (at == list.end()) at = list.insert(at, {h.name, h.path, 0, h.card, {}});
        at->bytes += h.bytes, at->cards(std::to_string(h.card), h.bytes);
    }
    std::stable_sort(list.begin(), list.end(), [](const Holds& a, const Holds& b) { return a.bytes > b.bytes; });
    JsonObject holders;
    for (size_t i = 0; i < std::min(list.size(), kHolders); ++i)
        holders(list[i].name, JsonObject()("card", std::to_string(list[i].most))("bytes", list[i].bytes)("cards", list[i].cards)("path", text_or_null(list[i].path))("order", i));
    bool gives = false;
    if (engine) json_bool(memory.get("can_give_back"), gives);
    const std::string why_not = engine ? text_of(memory, "why_not") : "No model is loaded.";
    const auto topic = [&](bool all) {
        return JsonObject()("cards", cards)("ram", JsonObject()("total", ram_total)("free", ram_free)("parts", parts))
                           ("disk", JsonObject()("free", folder.empty() || ec ? Raw{"null"} : Raw{std::to_string(room.available)})("weights", n(drive ? number_of(*drive, "weights") : 0.0))("cache", n(drive ? number_of(*drive, "cache") : 0.0)))
                           ("holders", all ? holders : JsonObject())("can_give_back", gives)("why_not", gives ? Raw{"null"} : text_or_null(why_not))("why", text_or_null(c.cards.empty() ? c.why : "")).str();
    };
    board_.put("memory", topic(true), topic(false));
    const std::optional<double> cpu = s_->processor.load();
    board_.put("readings", JsonObject()("cards", readings)("cpu", cpu ? Raw{json_text(*cpu, 0)} : Raw{"null"})("verified", health.type == Json::Obj ? Raw{json_dumps(health)} : Raw{"null"})("why_not", text_or_null(c.cards.empty() ? c.why : "")).str());
}

std::vector<Route> CardsModule::routes() {
    return {{"POST", "/v1/hardware/look", Right::Manage, [this](Asked& a) { look_at_all(); a.reply("{}", 202); }}};
}

}  // namespace bfuzed
