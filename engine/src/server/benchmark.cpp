#include "server/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <utility>

#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
constexpr size_t kKept = 10;                                  // runs of each level

// ---------------------------------------------------------------------------------------------------------------------
// The texts
// ---------------------------------------------------------------------------------------------------------------------

class Dice {                                                  // always the same row of numbers
public:
    explicit Dice(uint64_t seed) : x_(seed * 0x9E3779B97F4A7C15ull | 1) {}
    size_t operator()(size_t below) {
        x_ ^= x_ << 13, x_ ^= x_ >> 7, x_ ^= x_ << 17;
        return static_cast<size_t>((x_ >> 11) % below);
    }
    template <class T, size_t N> const T& operator()(const T (&list)[N]) { return list[(*this)(N)]; }

private:
    uint64_t x_;
};

constexpr const char* kWho[] = {"the harbour master", "Nora", "the old miller", "a surveyor from the coast", "the night nurse", "Elias", "the ferry captain", "the schoolteacher", "her younger brother", "the beekeeper",
                                "a travelling glazier", "the stationmaster", "the baker's widow", "one of the students", "the lighthouse keeper", "the mayor's clerk"};
constexpr const char* kDid[] = {"counted", "repaired", "described", "carried home", "sold", "measured", "borrowed", "painted", "lost", "found", "noted down", "weighed", "exchanged", "inspected", "covered", "returned"};
constexpr const char* kWhat[] = {"twelve sacks of barley", "the broken weather vane", "a map of the northern marshes", "the last of the winter apples", "three letters without a sender", "the new bell rope", "a crate of copper wire",
                                 "the register of births", "an unfinished boat", "the keys of the granary", "a box of seeds", "the telescope", "forty metres of rope", "the minutes of the meeting", "a clock that ran backwards",
                                 "the toll money"};
constexpr const char* kWhere[] = {"behind the chapel", "in the upper street", "near the salt pans", "on the road to Veld", "under the railway bridge", "in the cellar of the town hall", "at the edge of the forest", "by the old lock",
                                  "above the quarry", "in the reading room", "beside the orchard wall", "at the second ferry landing"};
constexpr const char* kWhen[] = {"before sunrise", "on market day", "during the long rain", "a week after the flood", "late in the evening", "while the others slept", "on the first cold morning", "as soon as the road was open",
                                 "in the second week of March", "when the wind had turned"};
constexpr const char* kWhy[] = {"because nobody else had offered to", "although the doctor had advised against it", "so that the council could decide at last", "and said nothing about it to anyone", "since the price had fallen again",
                                "which surprised even those who knew the story", "as the contract demanded", "in spite of the missing signature", "and asked for a receipt", "because the water was still rising", "to settle an old bet",
                                "until somebody rang the bell"};

std::string begun(std::string s) {                            // with a capital
    if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 'a' + 'A');
    return s;
}
std::string digits(size_t n) { return std::to_string(n); }

std::string sentence(Dice& d) {
    switch (d(7)) {
        case 0: return begun(d(kWhen)) + ", " + d(kWho) + " " + d(kDid) + " " + d(kWhat) + " " + d(kWhere) + ".";
        case 1: return begun(d(kWho)) + " " + d(kDid) + " " + d(kWhat) + " " + d(kWhere) + " " + d(kWhy) + ".";
        case 2: return begun(d(kWho)) + " " + d(kDid) + " " + d(kWhat) + ", and " + d(kWho) + " " + d(kDid) + " " + d(kWhat) + " " + d(kWhen) + ".";
        case 3: return "It was " + digits(1 + d(12)) + " o'clock when " + d(kWho) + " " + d(kDid) + " " + d(kWhat) + " " + d(kWhere) + ".";
        case 4: return std::string("Nobody could explain why ") + d(kWho) + " had " + d(kDid) + " " + d(kWhat) + " " + d(kWhen) + ".";
        case 5: return "The bill came to " + digits(3 + d(400)) + " crowns, " + d(kWhy) + ".";
        default: return "In the diary stand " + digits(2 + d(90)) + " visitors, " + digits(1 + d(30)) + " of them from the islands, and the word " + (d(2) ? "rain" : "wind") + ".";
    }
}

std::string story(size_t bytes, uint64_t seed) {
    Dice d(seed);
    std::string s;
    for (int chapter = 1; s.size() < bytes; ++chapter) {
        s += "\n\nChapter " + std::to_string(chapter) + ": " + begun(d(kWhat)) + "\n\n";
        for (size_t i = 0, n = 9 + d(6); i < n && s.size() < bytes; ++i) s += (i ? " " : "") + sentence(d);
    }
    return s;
}

constexpr const char* kDo[] = {"collect", "filter", "merge", "group", "rank", "sum", "split", "check", "order", "count", "match", "trim"};
constexpr const char* kThing[] = {"orders", "invoices", "parcels", "readings", "tickets", "shipments", "accounts", "stations", "batches", "payments", "visits", "samples"};
constexpr const char* kOf[] = {"weight", "amount", "priority", "distance", "duration", "score", "quantity", "level"};
constexpr const char* kBy[] = {"region", "customer", "day", "status", "carrier", "category", "owner", "source"};

std::string function(Dice& d, int n) {
    const std::string thing = d(kThing), of = d(kOf), by = d(kBy), name = std::string(d(kDo)) + "_" + thing + "_by_" + by + "_" + std::to_string(n), limit = digits(1 + d(250));
    switch (d(4)) {
        case 0:
            return "def " + name + "(" + thing + ", limit=" + limit + "):\n    result = {}\n    for item in " + thing + ":\n        if item." + of + " > limit:\n            result.setdefault(item." + by + ", []).append(item)\n    return result\n";
        case 1:
            return "def " + name + "(" + thing + ", factor=" + limit + "):\n    total = 0\n    for index, item in enumerate(" + thing + "):\n        if item." + by + " is None:\n            continue\n        total += item." + of +
                   " * factor + index\n    return total\n";
        case 2:
            return "def " + name + "(" + thing + ", first=" + limit + "):\n    ranked = sorted(" + thing + ", key=lambda item: (item." + of + ", item." + by + "), reverse=True)\n    return [item for item in ranked[:first] if item." + of +
                   " is not None]\n";
        default:
            return "def " + name + "(" + thing + ", allowed):\n    good, bad = [], []\n    for item in " + thing + ":\n        (good if item." + by + " in allowed and item." + of + " <= " + limit + " else bad).append(item)\n    return good, bad\n";
    }
}

std::string module(size_t bytes, uint64_t seed) {
    Dice d(seed);
    std::string s;
    for (int n = 1; s.size() < bytes; ++n) s += (n > 1 ? "\n\n" : "") + function(d, n);
    return s;
}

// The largest that is allowed, or the one of the run before when that is about as good.
int fitting(std::initializer_list<int> sizes, double allowed, int last) {
    if (last > 0 && last <= 1.5 * allowed && allowed <= 3.0 * last && std::find(sizes.begin(), sizes.end(), last) != sizes.end()) return last;
    int best = *std::min_element(sizes.begin(), sizes.end());
    for (const int s : sizes)
        if (s <= allowed) best = std::max(best, s);
    return best;
}

}  // namespace

BenchmarkSize benchmark_size(std::string_view step, double prefill, double output, int context, BenchmarkSize last) {
    BenchmarkSize s;
    const bool is_long = step == "long";
    s.output = is_long ? fitting({512, 256, 128, 64}, 2.0 * output, last.output) : fitting({1024, 512, 256, 128, 64}, 4.0 * output, last.output);
    if (step == "chat") s.prompt = 800;
    else if (step == "code") s.prompt = fitting({4000, 2000, 1000}, 2.0 * prefill, last.prompt);
    else s.prompt = fitting({24000, 12000, 6000, 3000, 1500}, 5.0 * prefill, last.prompt);
    if (context > 0) {                                        // a prompt is a little longer or shorter than it was meant to be
        s.output = std::min(s.output, std::max(16, context / 4));
        while (s.prompt > 100 && s.prompt + s.prompt / 4 + s.output > context) s.prompt /= 2;
    }
    return s;
}

double benchmark_seconds(BenchmarkSize s, double prefill, double output) { return (prefill > 0.0 ? 2.0 * s.prompt / prefill : 0.0) + (output > 0.0 ? s.output / output : 0.0); }

std::string benchmark_prompt(std::string_view step, int tokens, uint64_t number) {
    const std::string first = "Number " + std::to_string(number) + ".\n\n";
    const size_t n = static_cast<size_t>(std::max(tokens, 50));
    if (step == "code")
        return first + "Here is a module in Python. Add type hints, a docstring and a guard against empty input to every function, and write out the whole module again.\n\n```python\n" + module(n * 3, 7) + "```\n";
    if (step == "long") return first + "This is the chronicle of a small town. Read it to the end." + story(n * 4, 11) + "\n\nWrite down what was sold, lost and found, chapter by chapter, in a table, and then what kind of town this is.\n";
    return first + "These notes come from the diary of a small town:" + story(n * 4, 3) + "\n\nWrite a story of about a thousand words that explains how all of this belongs together.\n";
}

// ---------------------------------------------------------------------------------------------------------------------
// The runs
// ---------------------------------------------------------------------------------------------------------------------

std::string BenchmarkRun::id() const { return "r" + std::to_string(static_cast<long long>(at)); }

JsonObject to_json(const BenchmarkRow& r) { return JsonObject()("prefill", r.prefill, 1)("first", r.first, 3)("output", r.speed, 1); }

std::vector<std::string> different(const BenchmarkRun& run, const BenchmarkRun& than) {
    std::vector<std::string> all;
    for (const auto& [key, s] : run.set) {
        const auto other = than.set.find(key);                // (what only one of them knows comes from another version of the program)
        if (other != than.set.end() && other->second.text != s.text) all.push_back(s.title + " " + s.text + " instead of " + other->second.text);
    }
    if (const auto a = run.rows.find("long"), b = than.rows.find("long"); a != run.rows.end() && b != than.rows.end() && a->second.size.prompt != b->second.size.prompt)
        all.push_back("Long prompt of " + console::grouped(a->second.size.prompt) + " tokens instead of " + console::grouped(b->second.size.prompt));
    return all;
}

void BenchmarkRuns::read(std::string& note) {
    const Json j = read_own_json(file_, note);
    const Json* const list = j.get("runs");
    if (!list || list->type != Json::Arr) return;
    const auto text = [](const Json& x, const char* name) { const Json* v = x.get(name); return v && v->is_str() ? v->s : std::string(); };
    const auto number = [](const Json& x, const char* name) { double v = 0.0; json_number(x.get(name), v); return v; };
    std::vector<BenchmarkRun> runs;
    for (const Json& x : list->a) {
        BenchmarkRun r;
        r.at = number(x, "at"), r.level = text(x, "level"), r.name = text(x, "name"), r.loaded_seconds = number(x, "loaded_seconds"), r.disturbed = text(x, "disturbed");
        if (const Json* rows = x.get("rows"))
            for (const auto& [step, v] : rows->o) {
                BenchmarkRow& w = r.rows[step];
                w.size = {static_cast<int>(number(v, "size")), static_cast<int>(number(v, "most"))};
                w.prompt = static_cast<int>(number(v, "prompt")), w.output = static_cast<int>(number(v, "output"));
                w.prefill = number(v, "prefill"), w.first = number(v, "first"), w.speed = number(v, "speed");
            }
        if (const Json* set = x.get("set"))
            for (const auto& [key, v] : set->o) r.set[key] = {text(v, "title"), text(v, "text")};
        if (!r.level.empty() && r.at > 0.0 && r.rows.size() == std::size(kBenchmarkSteps)) runs.push_back(std::move(r));
    }
    std::stable_sort(runs.begin(), runs.end(), [](const BenchmarkRun& a, const BenchmarkRun& b) { return a.at > b.at; });
    const std::lock_guard<std::mutex> lock(mu_);
    runs_ = std::move(runs);
}

bool BenchmarkRuns::add(BenchmarkRun r, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    size_t n = 0;
    runs_.insert(runs_.begin(), std::move(r));
    const std::string level = runs_.front().level;
    std::erase_if(runs_, [&](const BenchmarkRun& x) { return x.level == level && ++n > kKept; });
    JsonArray list;
    for (const BenchmarkRun& x : runs_) {
        JsonObject rows, set;
        for (const auto& [step, w] : x.rows)
            rows(step, JsonObject()("size", w.size.prompt)("most", w.size.output)("prompt", w.prompt)("output", w.output)("prefill", w.prefill, 1)("first", w.first, 4)("speed", w.speed, 1));
        for (const auto& [key, s] : x.set) set(key, JsonObject()("title", s.title)("text", s.text));
        list(JsonObject()("at", x.at)("level", x.level)("name", x.name)("loaded_seconds", x.loaded_seconds, 1)("rows", rows)("set", set)("disturbed", text_or_null(x.disturbed)));
    }
    return write_whole(file_, JsonObject()("version", 1)("runs", list).str() + "\n", err);
}

std::vector<BenchmarkRun> BenchmarkRuns::of(const std::string& level) const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<BenchmarkRun> all;
    std::copy_if(runs_.begin(), runs_.end(), std::back_inserter(all), [&](const BenchmarkRun& r) { return r.level == level; });
    return all;
}

double BenchmarkRuns::speed(const std::string& level) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const BenchmarkRun* best = nullptr;
    for (const BenchmarkRun& r : runs_)
        if (r.level == level && (!best || (!best->disturbed.empty() && r.disturbed.empty()))) best = &r;
    return best ? best->rows.at("chat").speed : 0.0;
}

}  // namespace bfuzed
