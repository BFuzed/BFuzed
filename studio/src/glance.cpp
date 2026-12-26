#include "glance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <map>

namespace bfuzed::studio {
namespace {
constexpr size_t kLight = 300;                                // seconds of work that are kept

State state_of(const std::string& word, int running) {
    static const std::map<std::string, State> all = {{"none", State::None}, {"unloaded", State::Unloaded}, {"loading", State::Loading}, {"ready", State::Ready}, {"working", State::Working},
                                                     {"unloading", State::Unloading}, {"paused", State::Paused}, {"failed", State::Failed}, {"updating", State::Updating}};
    const auto it = all.find(word);
    if (it == all.end()) return State::Starting;
    return it->second == State::Ready && running > 0 ? State::Working : it->second;
}

// The members of an object in the order that they name themselves ("order"), else as they stand.
std::vector<std::pair<std::string, const Json*>> in_order(const Json* j) {
    std::vector<std::pair<std::string, const Json*>> r;
    if (!j || !j->is(Json::Type::Object)) return r;
    for (const auto& [name, value] : j->members) r.emplace_back(name, &value);
    std::stable_sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return number_at(a.second, "order") < number_at(b.second, "order"); });
    return r;
}

std::vector<float> numbers(const Json* j) {
    std::vector<float> r;
    if (j && j->is(Json::Type::Array))
        for (const Json& x : j->items) r.push_back(static_cast<float>(x.as_double()));
    return r;
}

Parts parts_of(const Json* p) { return {number_at(p, "weights"), number_at(p, "kv"), number_at(p, "buffers"), number_at(p, "cache"), number_at(p, "others")}; }

// So many places. Exactly between two figures the browser takes the larger one, printf the even one: between two tenths lie only quarters, between two hundredths only eighths.
std::string fixed(double v, int places) {
    if (const double m = v * (places == 1 ? 4 : 8); m == std::floor(m) && std::fmod(m, 2) == 1) v = std::nextafter(v, v + 1);
    char b[48];
    std::snprintf(b, sizeof(b), "%.*f", places, v);
    return b;
}

}  // namespace

const Json* at(const Json* j, std::string_view key) {
    const Json* const v = j ? j->get(key) : nullptr;
    return v && !v->is(Json::Type::Null) ? v : nullptr;
}
std::string text_at(const Json* j, std::string_view key) {
    const Json* const v = at(j, key);
    return v && v->is(Json::Type::String) ? v->s : "";
}
std::optional<double> maybe_at(const Json* j, std::string_view key) {
    const Json* const v = at(j, key);
    return v && v->is(Json::Type::Number) ? std::optional<double>(v->as_double()) : std::nullopt;
}
double number_at(const Json* j, std::string_view key, double otherwise) { return maybe_at(j, key).value_or(otherwise); }
bool yes_at(const Json* j, std::string_view key, bool otherwise) {
    const Json* const v = at(j, key);
    return v && v->is(Json::Type::Bool) ? v->b : otherwise;
}

bool Glance::able(std::string_view what) const { return std::find(can.begin(), can.end(), what) != can.end(); }

Glance read_glance(const Json& j) {
    Glance g;
    g.running = static_cast<int>(number_at(&j, "running"));
    g.queued = static_cast<int>(number_at(&j, "queued"));
    g.state = state_of(text_at(&j, "state"), g.running);
    const Json* const model = at(&j, "model");
    g.name = text_at(model, "name");
    g.number = text_at(model, "number");
    g.lossless = yes_at(model, "lossless");
    g.why = text_at(&j, "why");
    g.then = text_at(&j, "then");
    g.percent = maybe_at(at(&j, "loading"), "percent");
    g.left = maybe_at(at(&j, "loading"), "left");
    g.change = text_at(at(&j, "change"), "text");
    g.change_to = text_at(at(&j, "change"), "to");
    for (const auto& [by, hold] : in_order(at(&j, "holds"))) {
        g.holds += (g.holds.empty() ? "" : " ") + by;
        if (by == "game") g.game = text_at(hold, "name");
        g.until = std::max(g.until, number_at(hold, "until"));
    }
    if (const Json* const can = at(&j, "can"))
        for (const Json& x : can->items) g.can.push_back(x.s);
    g.free_vram = maybe_at(&j, "free_vram");
    for (const auto& [id, m] : in_order(at(&j, "models"))) g.levels.push_back({id, text_at(m, "name"), text_at(m, "number"), yes_at(m, "loaded"), maybe_at(m, "seconds")});
    if (const Json* const presets = at(&j, "presets"))
        for (const Json& x : presets->items) g.presets.push_back(x.s);
    g.preset = text_at(&j, "preset");
    g.modified = yes_at(&j, "modified");
    if (const Json* const d = at(&j, "downloads")) g.downloads = {static_cast<int>(number_at(d, "count")), maybe_at(d, "percent"), maybe_at(d, "left"), text_at(d, "text")};
    if (const Json* const u = at(&j, "update"); !text_at(u, "version").empty()) g.update = text_at(u, "text");
    g.errors = static_cast<int>(number_at(&j, "errors"));
    for (const auto& [id, n] : in_order(at(&j, "notices"))) {
        Notice x{id, text_at(n, "text"), text_at(n, "to"), {}, yes_at(n, "silent")};
        if (const Json* const keys = at(n, "keys"))
            for (const Json& k : keys->items) x.keys.push_back({text_at(&k, "what"), text_at(&k, "text"), text_at(&k, "to"), text_at(&k, "path"), at(&k, "body") ? at(&k, "body")->dump() : "{}"});
        g.notices.push_back(std::move(x));
    }
    g.theme = text_at(&j, "theme");
    return g;
}

void Figures::work(const Json& j) {
    const Json* const speed = at(&j, "speed");
    output = maybe_at(speed, "output");
    prefill = maybe_at(speed, "prefill");
    last_output = maybe_at(speed, "last_output");
    last_prefill = maybe_at(speed, "last_prefill");
    parallel = static_cast<int>(number_at(&j, "parallel"));
    const Json* const t = at(&j, "today");
    today = {t != nullptr, number_at(t, "requests"), number_at(t, "output"), number_at(t, "refused")};
    running.clear();
    const auto add = [this](const Json* all, bool waits) {    // the oldest first
        const size_t from = running.size();
        if (all && all->is(Json::Type::Object))
            for (const auto& [id, r] : all->members)
                running.push_back({id, text_at(&r, "client"), waits ? "queued" : text_at(&r, "phase"), text_at(&r, "text"), yes_at(&r, "test"), waits ? std::nullopt : maybe_at(&r, "speed"), maybe_at(&r, "read"), maybe_at(&r, "prompt"),
                                   maybe_at(&r, "output"), number_at(&r, "started")});
        std::stable_sort(running.begin() + static_cast<ptrdiff_t>(from), running.end(), [](const Request& a, const Request& b) { return a.started < b.started; });
        return static_cast<int>(running.size() - from);
    };
    add(at(&j, "running"), false);
    queued = add(at(&j, "queued"), true);
}

std::string Figures::who(const std::string& client, bool test) const {
    if (test || client.empty()) return !client.empty() ? client : test ? "Try it" : "Unnamed";
    const auto it = names.find(client);
    return it == names.end() ? client : it->second;
}

std::optional<double> Figures::speed_of(const Request& r) const {
    if (r.phase != "prefill") return r.speed;
    return std::count_if(running.begin(), running.end(), [](const Request& o) { return o.phase == "prefill"; }) == 1 ? prefill : std::nullopt;
}

std::optional<double> Figures::free_vram() const {
    if (cards.empty()) return std::nullopt;
    double all = 0;
    for (const Card& c : cards) all += c.free;
    return all;
}

void Figures::clients(const Json& j) {
    names.clear();
    if (const Json* const seen = at(&j, "seen"); seen && seen->is(Json::Type::Object))
        for (const auto& [id, c] : seen->members)
            if (const std::string name = text_at(&c, "name"); !name.empty()) names[id] = name;
}

void Figures::engine(const Json& j) {
    const Json* const n = at(&j, "next");
    next = text_at(n, "kind");
    next_at = number_at(n, "at");
    next_after = number_at(n, "after");
    failed_at = number_at(at(&j, "failed"), "at");
    const Json* const l = at(&j, "loaded");
    loaded = {number_at(l, "at"), number_at(l, "context"), text_at(l, "draft"), yes_at(l, "vision")};
}

void Figures::ended(const Json& j) {
    recent.clear();
    auto all = in_order(at(&j, "requests"));
    std::reverse(all.begin(), all.end());                     // they count upwards: the newest has the highest number
    for (const auto& [id, r] : all) {
        if (recent.size() == 5) break;
        recent.push_back({id, text_at(r, "client"), text_at(r, "end"), text_at(r, "reason"), yes_at(r, "test"), number_at(r, "ended"), maybe_at(r, "prompt"), maybe_at(r, "output"), maybe_at(r, "speed"), maybe_at(r, "first")});
    }
}

void Figures::downloads(const Json& j) {
    download = {};
    coming.clear();
    download.speed = number_at(&j, "speed");
    for (const auto& [id, d] : in_order(at(&j, "items"))) {
        const std::string state = text_at(d, "state");
        if (state == "done") continue;
        download.done += number_at(d, "done");
        download.bytes += number_at(d, "bytes");
        const Json* const m = at(d, "model");
        const std::string name = m ? text_at(m, "name") + " " + text_at(m, "number") : text_at(d, "title");
        if (download.name.empty() || state == "running") download.name = name;
        if (state != "failed") coming.push_back({name, state, number_at(d, "done"), number_at(d, "bytes"), maybe_at(d, "left")});
    }
}

void Figures::memory(const Json& j) {
    std::vector<Card> now;
    unused.clear();
    for (const auto& [id, c] : in_order(at(&j, "cards"))) {
        if (text_at(c, "role") == "unused") {
            unused.push_back(text_at(c, "name"));
            continue;
        }
        Card x;
        static_cast<Parts&>(x) = parts_of(at(c, "parts"));
        x.index = id;
        x.name = text_at(c, "name");
        x.total = number_at(c, "total");
        x.used = number_at(c, "used");
        x.free = number_at(c, "free");
        now.push_back(std::move(x));
    }
    cards = std::move(now);
    read_cards();
    const Json* const r = at(&j, "ram");
    static_cast<Parts&>(ram) = parts_of(at(r, "parts"));
    ram.total = number_at(r, "total");
    ram.free = number_at(r, "free");
    const Json* const d = at(&j, "disk");
    disk = {number_at(d, "weights"), maybe_at(d, "cache")};
}

void Figures::readings(const Json& j) {
    read_ = j;
    read_cards();
    cpu = maybe_at(&j, "cpu");
    const Json* const v = at(&j, "verified");
    verified = {v != nullptr, yes_at(v, "on"), at(v, "at") != nullptr, static_cast<int>(number_at(v, "passes")), static_cast<int>(number_at(v, "repaired")), static_cast<int>(number_at(v, "damaged"))};
}

// The two topics come one after the other, and each may bring other cards than the one before: they belong together by the number of the card.
void Figures::read_cards() {
    const Json* const all = at(&read_, "cards");
    for (Card& x : cards) {
        const Json* const c = at(all, x.index);
        x.load = maybe_at(c, "load");
        x.temperature = maybe_at(c, "temperature");
        x.power = maybe_at(c, "power");
        x.limit = maybe_at(c, "power_limit");
        x.clock = maybe_at(c, "clock");
        x.in = maybe_at(c, "pcie_in");
        x.out = maybe_at(c, "pcie_out");
        x.slowed = text_at(c, "slowed") == "heat";
    }
}

void Figures::pulse(const Json& message) {
    if (const Json* const all = at(&message, "all")) {
        light = numbers(at(all, "output"));
        flash = numbers(at(all, "prefill"));
        flash.resize(light.size());
    }
    if (const Json* const add = at(&message, "add"))
        for (const Json& x : add->items) light.push_back(static_cast<float>(number_at(&x, "output"))), flash.push_back(static_cast<float>(number_at(&x, "prefill")));
    if (light.size() > kLight) light.erase(light.begin(), light.end() - kLight), flash.erase(flash.begin(), flash.end() - kLight);
}

// (halves go up, as in the browser; printf takes the even one)
std::string int_text(double v) {
    std::string s = std::to_string(static_cast<long long>(std::floor(std::abs(v) + .5)));
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return s;
}
std::string speed_text(double v) { return v >= 10 ? int_text(v) : fixed(std::max(0.0, v), 1); }

std::string size_text(double b) {
    if (b >= 99.95e9) return int_text(b / 1e9) + " GB";
    if (b >= .95e9) return fixed(b / 1e9, 1) + " GB";
    if (b >= 1e6) return int_text(b / 1e6) + " MB";
    if (b >= 1e3) return int_text(b / 1e3) + " KB";
    return b <= 0 ? "0" : int_text(b) + " bytes";
}

std::string span_text(double seconds) {
    const double s = std::max(0.0, seconds);
    if (s > 0 && s < .995) return fixed(s, 2) + " s";
    if (s < 9.95) return fixed(s, 1) + " s";
    if (s < 90) return int_text(s) + " s";
    if (s < 3570) return int_text(s / 60) + " min";
    if (s >= 48 * 3600) return std::to_string(static_cast<long long>(s / 86400)) + " days";
    const long long m = std::llround(s / 60);
    return std::to_string(m / 60) + " h" + (m % 60 ? " " + std::to_string(m % 60) + " min" : "");
}
std::string about_text(double seconds) { return seconds < 1 ? "1 s" : seconds < 90 ? int_text(std::ceil(seconds)) + " s" : span_text(seconds); }

std::string tokens_text(double n) { return n >= 1048576 ? std::to_string(static_cast<long long>(n / 1048576)) + "M" : n >= 1024 ? std::to_string(static_cast<long long>(n / 1024)) + "K" : int_text(n); }
std::string percent_text(double part) { return std::to_string(part >= 1 ? 100 : std::min(99, static_cast<int>(std::floor(part * 100)))) + " %"; }

std::string clock_text(double t) {
    const std::time_t s = static_cast<std::time_t>(t);
    std::tm l{};
    localtime_s(&l, &s);
    char b[16];
    std::snprintf(b, sizeof(b), "%02d:%02d", l.tm_hour, l.tm_min);
    return b;
}

std::string when_text(double t) {
    static constexpr const char* kMonths[] = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"};
    const std::time_t s = static_cast<std::time_t>(t), now = std::time(nullptr);
    std::tm a{}, b{};
    localtime_s(&a, &s);
    localtime_s(&b, &now);
    const auto day = [](std::tm d) { d.tm_hour = 12, d.tm_min = d.tm_sec = 0, d.tm_isdst = -1; return std::mktime(&d) / 3600; };
    const double ago = std::round(static_cast<double>(day(b) - day(a)) / 24);
    return (ago == 0 ? std::string() : ago == 1 ? "yesterday " : std::to_string(a.tm_mday) + " " + kMonths[a.tm_mon] + (a.tm_year == b.tm_year ? "" : " " + std::to_string(a.tm_year + 1900)) + " ") + clock_text(t);
}

std::string left_text(double seconds) {
    const long s = std::lround(std::max(1.0, seconds));
    return s < 90 ? std::to_string(s) + " s" : s < 90 * 60 ? std::to_string((s + 30) / 60) + " min" : std::to_string((s + 1800) / 3600) + " h";
}

std::string gb_text(double bytes) {
    const double v = bytes / (1 << 30);
    if (v >= 99.95) return int_text(v);
    if (v < .095 && v != 0) return fixed(v, 2);
    std::string s = fixed(v, 1);
    if ((v >= 10 || v == 0) && s.size() > 2 && s.compare(s.size() - 2, 2, ".0") == 0) s.resize(s.size() - 2);
    return s;
}

}  // namespace bfuzed::studio
