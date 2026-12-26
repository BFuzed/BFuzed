#include "mini_words.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <vector>

namespace bfuzed::studio {
namespace {
using Bar = MiniSays::Bar;
using Ring = MiniSays::Ring;
using Row = MiniSays::Row;

std::string count(int n, const char* what) { return std::to_string(n) + " " + what; }

// "Paused for Cyberpunk 2077 at 20:14." below the word "Paused" is "For Cyberpunk 2077 at 20:14."
std::string without(const std::string& word, const std::string& sentence) {
    if (sentence.rfind(word + " ", 0) != 0) return sentence;
    std::string s = sentence.substr(word.size() + 1);
    if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 'a' + 'A');
    return s;
}

// What a request does: its prompt is read, it writes, it waits.
std::string phase_text(const Request& r) {
    if (r.phase == "queued") return "queued";
    if (r.phase == "prefill") return "prefill" + (r.read && r.prompt && *r.prompt > 0 ? " " + percent_text(std::min(*r.read / *r.prompt, .99)) : std::string());
    return r.output && *r.output > 0 ? int_text(*r.output) + (*r.output == 1 ? " token" : " tokens") : r.phase == "tool" ? "tool call" : r.phase;
}

std::string end_text(const Figures::Ended& e) {               // as web/places/activity/words.js has them
    static const std::map<std::string, const char*> words = {{"tool", "tool call"}, {"length", "length limit"}, {"context", "context full"}, {"gone", "cancelled"}};
    static const std::map<std::string, const char*> refused = {{"paused", "paused"}, {"not_loaded", "no model"}, {"not_here", "model not here"}, {"too_long", "too long"}, {"too_large", "too large"}, {"queue_full", "queue full"}, {"vision_off", "vision is off"},
                                                               {"no_key", "no API key"}, {"wrong_key", "wrong API key"}, {"website", "website"}, {"picture_host", "host of the picture"}, {"bad_request", "bad request"}};
    if (e.end == "refused") {
        const auto why = refused.find(e.reason);
        return why == refused.end() ? "refused" : std::string("refused: ") + why->second;
    }
    const auto it = words.find(e.end);
    return it == words.end() ? e.end : it->second;
}

// "12.4": GB a second over PCIe; what is less than half a tenth is nothing
constexpr double kSomeFlow = .05e9;
std::string one_place(double v) {
    const double tenths = std::floor(v * 10 + .5);
    return int_text(std::floor(tenths / 10)) + "." + std::to_string(static_cast<int>(std::fmod(tenths, 10)));
}
std::string flow_text(double bytes) { return bytes < kSomeFlow ? "0" : one_place(bytes / 1e9); }
std::string gb(double bytes) { return one_place(bytes / (1 << 30)); }                                 // "25.0": it keeps its width, whatever is taken

// "5090" out of "RTX 5090", "4070 Ti S" out of "RTX 4070 Ti SUPER", "6000 Ada" out of "RTX 6000 Ada Generation": the steel end of a bar has no room for more
std::string short_name(const std::string& name) {
    size_t from = name.find_first_of("0123456789");
    if (from == std::string::npos) return name;
    while (from > 0 && name[from - 1] != ' ') --from;
    size_t to = std::min(name.find(' ', from), name.size());
    std::string s = name.substr(from, to - from);
    for (const auto& [word, brief] : {std::pair{" Ti", " Ti"}, {" SUPER", " S"}, {" Ada", " Ada"}}) {
        const size_t n = std::strlen(word);
        if (name.compare(to, n, word) == 0 && (to + n == name.size() || name[to + n] == ' ')) s += brief, to += n;
    }
    return s;
}

int cores_here() {                                            // of the processor, without their second threads
    static const int all = [] {
        DWORD size = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
        std::vector<char> room(size);
        auto* const first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(room.data());
        if (!size || !GetLogicalProcessorInformationEx(RelationProcessorCore, first, &size)) return 0;
        int n = 0;
        for (DWORD at = 0; at < size; at += reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(room.data() + at)->Size) ++n;
        return n;
    }();
    return all;
}

}  // namespace

double Rest::of(const std::string& what, double v, double by, double least) {
    const auto [it, first] = shown_.try_emplace(what, v);
    if (!calm_) return it->second = v;
    if (first || std::abs(v - it->second) >= least) it->second = std::round(v / by) * by;
    return it->second;
}

MiniWords mini_words(const Glance& g, const Figures& f, const Around& a, MiniForm form, Rest& rest, double as_of) {
    constexpr double kGiB = 1 << 30, kFullHeat = 90, kNearHeat = 85, kFullPower = 600;               // degrees at which a card slows down, and shortly before; watts of a card that does not say its limit
    MiniWords w;
    MiniSays& s = w.says;
    s.state = g.state;
    s.dim = as_of > 0 || !a.server;
    const bool large = form == MiniForm::Large, small_ = form == MiniForm::Small;
    std::string figure, unit, beside, right, model = g.model();
    std::vector<std::string> say;
    const auto key = [&](const char* text, Act act, bool main = false, std::string with = {}) {
        s.key = widen(text);
        s.main = main;
        w.act = act;
        w.with = std::move(with);
    };
    const auto second = [&](const std::optional<double>& v, const char* what) {
        if (v) s.second = widen(speed_text(*v)), s.second_unit = widen(what);
    };

    // ---- how full: VRAM of each card, RAM. While nothing runs a figure stands still until the reading is a step away from it
    rest.begin(g.state == State::Ready || g.state == State::Unloaded || g.state == State::Paused || g.state == State::Failed || g.state == State::None);
    const auto held = [&rest](const std::string& what, double bytes) { return rest.of(what, bytes, kGiB / 10, kGiB / 10); };
    const auto percent = [](double part, double all) { return int_text(100 * part / all) + " %"; };
    const auto bar = [&](const std::string& id, const std::string& name, const Parts& p, double all, double taken) {
        Bar b;
        b.name = widen(name);
        b.parts = p;
        b.all = all;
        if (all <= 0) return b;
        taken = held(id + "used", taken);
        b.sum = widen(gb(taken) + " / " + gb(all));
        b.full = taken / all > .95;
        b.percent = widen(percent(taken, all));
        return b;
    };
    // what others take and what is free trembles; what is less than half a tenth is left out, but for what must be there
    const auto name_part = [&](Bar& b, const std::string& id, const wchar_t* word, double bytes, MiniSays::Part part, bool always = false) {
        if (part >= MiniSays::Others) bytes = held(id + (part == MiniSays::Others ? "others" : "free"), bytes);
        if (large && b.all > 0 && (always || bytes >= kGiB / 20)) b.named.push_back({word, widen(gb(bytes)), part});
    };
    double used = 0, total = 0;
    for (const Card& c : f.cards) {
        used += c.used, total += c.total;
        if (small_) continue;
        Bar b = bar(c.index, f.cards.size() > 1 ? short_name(c.name) : "VRAM", c, c.total, c.used);
        name_part(b, c.index, L"Weights", c.weights, MiniSays::Weights);
        name_part(b, c.index, L"KV cache", c.kv, MiniSays::Kv);
        name_part(b, c.index, L"Buffers", c.buffers, MiniSays::Buffers);
        name_part(b, c.index, L"Others", c.others, MiniSays::Others);
        if (c.weights + c.kv + c.buffers <= 0) name_part(b, c.index, L"Free", c.total - c.used, MiniSays::Free, true);
        s.cards.push_back(std::move(b));
    }
    if (small_ && total > 0) {                                // one bar for all of them
        Parts all;
        for (const Card& c : f.cards) all.weights += c.weights, all.kv += c.kv, all.buffers += c.buffers, all.others += c.others;
        s.cards.push_back(bar("all", "VRAM", all, total, used));
        const double taken = f.ram.total - f.ram.free;
        const auto tiny = [&](const wchar_t* word, const std::string& figure_, double share, MiniSays::Tone tone) { s.rings.push_back({widen(figure_), L"", word, L"", static_cast<float>(std::clamp(share, 0., 1.)), -1, tone}); };
        if (!s.dim) {
            const double v = held("used", used);
            tiny(L"VRAM", int_text(100 * v / total), v / total, MiniSays::Plain);
            if (f.ram.total > 0) tiny(L"RAM", int_text(100 * held("ramused", taken) / f.ram.total), taken / f.ram.total, f.ram.free < 1.5 * kGiB ? MiniSays::Bad : f.ram.free < 4 * kGiB ? MiniSays::Warns : MiniSays::Plain);
        }
    }
    if (s.cards.empty()) s.cards.push_back(bar("", "VRAM", {}, 0, 0));                                // nobody has said anything of it yet: its place is there
    const Parts of_ram = {f.ram.weights + f.ram.kv + f.ram.buffers, 0, 0, f.ram.cache, f.ram.others};
    s.ram = bar("ram", "RAM", of_ram, f.ram.total, f.ram.total - f.ram.free);
    name_part(s.ram, "ram", L"BFuzed", of_ram.weights, MiniSays::Weights, of_ram.weights > 0 && (g.state == State::Ready || g.state == State::Working));
    name_part(s.ram, "ram", L"Cache", of_ram.cache, MiniSays::Cache);
    name_part(s.ram, "ram", L"Others", of_ram.others, MiniSays::Others);
    name_part(s.ram, "ram", L"Free", f.ram.free, MiniSays::Free, true);
    if (s.ram.all > 0 && !s.dim) s.ram.tone = f.ram.free < 1.5 * kGiB ? MiniSays::Bad : f.ram.free < 4 * kGiB ? MiniSays::Warns : MiniSays::Plain;

    // ---- shares of a limit: the cards that work, the processor
    const auto step = [&rest](const std::string& what, double v, double by) { return rest.of(what, v, by, by); };
    const auto degrees = [&rest](const std::string& what, double v) { return rest.of(what, v, 1, 2); };
    double heat = 0;
    bool slowed = false;
    for (const Card& c : f.cards) heat = std::max(heat, c.temperature.value_or(0)), slowed = slowed || c.slowed;
    if (small_ && heat > 0 && !s.dim) {
        const double v = degrees("heat", heat);
        s.rings.push_back({widen(int_text(v) + "\xC2\xB0"), L"", L"", L"", static_cast<float>(std::min(1., v / kFullHeat)), -1, slowed ? MiniSays::Bad : v >= kNearHeat ? MiniSays::Warns : MiniSays::Plain});
    }
    const bool measured = !s.dim && std::any_of(f.cards.begin(), f.cards.end(), [](const Card& c) { return c.load || c.temperature || c.power; });
    if (!small_ && !measured) {                                  // nobody reads them now: their places stand
        for (const wchar_t* const word : {L"GPU", L"Temp", L"Power"}) s.rings.push_back({.word = word});
        if (large) s.rings.push_back({.word = L"CPU"});
    } else if (!small_) {
        // one card: its figure, and its limit below; two: the higher figure, and both below
        const auto ring = [&](const wchar_t* word, const wchar_t* unit_, const std::function<std::optional<double>(const Card&)>& of, const std::function<double(const Card&)>& full, const std::function<std::string(const Card&)>& below, const char* after) {
            Ring r;
            r.word = word;
            r.unit = unit_;
            double most = -1, sum = 0;
            std::string both;
            for (size_t i = 0; i < std::min<size_t>(2, f.cards.size()); ++i) {
                const Card& c = f.cards[i];
                const std::optional<double> v = of(c);
                if (!v) continue;
                (i ? r.second : r.at) = static_cast<float>(std::clamp(*v / full(c), 0., 1.));
                most = std::max(most, *v), sum += *v;
                both += (both.empty() ? "" : " and ") + int_text(*v);
            }
            if (most < 0) return;
            r.figure = widen(int_text(r.unit == L"W" ? sum : most)) + (unit_ == std::wstring(L"\u00B0") ? unit_ : L"");
            if (unit_ == std::wstring(L"\u00B0")) r.unit.clear();
            r.below = widen(r.second < 0 ? below(f.cards[0]) : both + after);
            s.rings.push_back(std::move(r));
        };
        ring(L"GPU", L"%", [&](const Card& c) { return c.load ? std::optional(step(c.index + "load", *c.load, 5)) : std::nullopt; }, [](const Card&) { return 100.; },
             [&](const Card& c) { return c.clock ? int_text(step(c.index + "clock", *c.clock, 50)) + " MHz" : std::string(); }, " %");
        ring(L"Temp", L"\u00B0", [&](const Card& c) { return c.temperature ? std::optional(degrees(c.index + "heat", *c.temperature)) : std::nullopt; }, [=](const Card&) { return kFullHeat; }, [](const Card&) { return std::string("max 90"); }, "\xC2\xB0");
        if (!s.rings.empty() && s.rings.back().word == L"Temp") {
            s.rings.back().tone = slowed ? MiniSays::Bad : heat >= kNearHeat ? MiniSays::Warns : MiniSays::Plain;
            if (slowed) s.rings.back().below = L"slowed by heat";
        }
        ring(L"Power", L"W", [&](const Card& c) { return c.power ? std::optional(step(c.index + "power", *c.power, 5)) : std::nullopt; }, [=](const Card& c) { return c.limit.value_or(kFullPower); },
             [](const Card& c) { return c.limit ? "of " + int_text(*c.limit) + " W" : std::string(); }, " W");
        if (large && f.cpu) {
            const double v = step("cpu", *f.cpu, 5);
            s.rings.push_back({widen(int_text(v)), L"%", L"CPU", cores_here() ? widen(std::to_string(cores_here()) + " cores") : L"", static_cast<float>(std::clamp(v / 100, 0., 1.))});
        }
    }

    // ---- the engine
    const bool model_there = a.server && (g.state == State::Ready || g.state == State::Working || g.state == State::Loading || g.state == State::Unloading);
    const std::string free = [&] {
        const std::optional<double> v = f.free_vram() ? f.free_vram() : g.free_vram;
        return v ? gb(held("free", *v)) + " GB free" : std::string();
    }();
    if (!small_) s.light = f.light, s.flash = f.flash;
    const int runs = std::max(0, static_cast<int>(f.running.size()) - f.queued);
    const std::string together = (f.parallel > 0 ? std::to_string(runs) + " of " + std::to_string(f.parallel) : count(std::max(1, runs), "running")) + (f.queued ? ", " + count(f.queued, "queued") : "");
    if (!a.server) {
        s.state = g.state == State::Ended ? State::Ended : State::Starting;
        figure = s.state == State::Ended ? "Not running" : a.leaves.empty() ? "Starting" : "Updating";
        if (s.state == State::Ended) {
            say = {a.trouble.empty() ? "The server was stopped." : a.trouble};
            key("Start", Act::StartServer, true);
        } else if (!a.leaves.empty()) {
            say = {a.leaves};
        }
        model.clear();
    } else if (g.downloads.count && (g.state == State::None || g.state == State::Unloaded)) {        // no model is loaded: what one waits for is the download
        s.downloading = true;
        s.done = static_cast<float>(g.downloads.percent.value_or(0) / 100);
        figure = g.downloads.percent ? std::to_string(static_cast<int>(*g.downloads.percent)) + " %" : "Downloading";
        if (g.downloads.percent) unit = std::string("Downloading") + (g.downloads.left && !small_ ? ", " + left_text(*g.downloads.left) + " left" : "");
        if (g.downloads.left) right = left_text(*g.downloads.left) + " left";
        model = g.downloads.count > 1 ? count(g.downloads.count, "downloads") : f.download.name.empty() ? g.downloads.text : f.download.name;
        if (f.download.bytes > 0) beside = size_text(f.download.done) + " of " + size_text(f.download.bytes);
        if (f.download.speed > 0) beside += (beside.empty() ? "" : ", ") + size_text(f.download.speed) + "/s";
        key("Pause", Act::PauseDownloads);
    } else {
        switch (g.state) {
            case State::Working: {                            // (the same figures as in the engine of the Dashboard, web/places/dashboard/engine.js)
                const std::optional<double> output = f.output ? f.output : f.last_output, prefill = f.prefill ? f.prefill : f.last_prefill;
                if (!(f.output && *f.output > 0) && f.prefill && *f.prefill > 0) figure = speed_text(*f.prefill), unit = "tokens/s prefill", s.brief = L"prefill", second(f.last_output, "tokens/s");
                else if (output) figure = speed_text(*output), unit = "tokens/s", second(prefill, "prefill");
                else figure = "Working";
                beside = together;
                key("Unload", Act::Unload);
                break;
            }
            case State::Ready:
                figure = "Ready";
                if (f.last_output) s.last_figure = widen("last " + speed_text(*f.last_output) + " tokens/s");
                if (f.parallel > 0) beside = runs || f.queued ? together : std::to_string(f.parallel) + " parallel";
                second(f.last_prefill, "prefill");
                key("Unload", Act::Unload);
                break;
            case State::Loading:
            case State::Updating: {
                const char* const word = g.state == State::Loading ? "Loading" : "Updating";
                s.done = static_cast<float>(g.percent.value_or(0) / 100);
                figure = g.percent ? std::to_string(static_cast<int>(*g.percent)) + " %" : word;
                if (g.percent) unit = word + (g.left ? ", " + left_text(*g.left) + " left" : std::string());
                right = " ";                                  // small: the figure and its unit need the room
                if (f.queued) beside = count(f.queued, "queued");
                if (g.state == State::Loading) key("Stop", Act::StopLoading);
                break;
            }
            case State::Unloading: figure = "Unloading"; break;
            case State::Unloaded:
                figure = "Unloaded";
                right = free;
                say = {g.then};
                key("Load", Act::Load, true);
                break;
            case State::Paused:
                figure = "Paused";
                right = free;
                say = {without("Paused", g.why), !g.game.empty() ? g.then : (g.until > 0 ? "Until " + clock_text(g.until) + ". " : std::string()) + "Requests are refused."};
                key("Resume", Act::Resume, true);
                break;
            case State::Failed:
                figure = "Failed";
                if (f.failed_at > 0) right = "at " + clock_text(f.failed_at);
                say = {g.why};
                key("Load again", Act::Load, true);
                break;
            case State::None:
                figure = "No model";
                right = free;
                say = {g.then.empty() ? "Download one, or add one from the disk." : g.then};
                key("Models", Act::Open, true, "#models");
                break;
            default: figure = "Starting"; break;
        }
        if (s.last_figure.empty() && right != " ") s.last_figure = widen(right);
        if (model_there && g.state != State::Loading && f.parallel > 0) s.lamps = {f.parallel, std::min(runs, f.parallel), f.queued};
        if (model_there && f.loaded.context > 0) s.context = widen(tokens_text(f.loaded.context) + " context");
        if (model_there && g.lossless) s.lossless = L"lossless";
    }
    if (!g.change.empty() && a.server) say = {g.change};      // what waits for running requests is more important than what there is

    // ---- large: the requests, and in quiet print what has no limit
    if (large) {
        const bool up = model_there && g.state != State::Loading;
        for (const Request& r : f.running) {
            const bool waits = r.phase == "queued", reads = r.phase == "prefill";
            const std::optional<double> v = waits ? std::nullopt : f.speed_of(r);
            s.rows.push_back({waits ? Row::Waits : Row::Runs, widen(f.who(r.client, r.test)), widen(phase_text(r)), v ? widen(speed_text(*v)) : L"", waits ? 0.f : reads ? (r.read && r.prompt && *r.prompt > 0 ? static_cast<float>(std::min(1., *r.read / *r.prompt)) : 0.f) : 1.f});
        }
        for (const Figures::Coming& d : f.coming)
            s.rows.push_back({Row::Download, widen(d.name), widen(d.bytes > 0 ? percent_text(std::min(d.done / d.bytes, .99)) : ""), widen(d.state == "paused" ? "paused" : d.left ? left_text(*d.left) : ""), d.bytes > 0 ? static_cast<float>(d.done / d.bytes) : 0.f});
        if (s.rows.size() > kMiniRows) {
            s.more = widen(count(static_cast<int>(s.rows.size() - kMiniRows + 1), "more"));
            s.rows.resize(kMiniRows - 1);
        } else {
            for (const Figures::Ended& e : f.recent)
                if (s.rows.size() < kMiniRows) s.rows.push_back({Row::Past, widen(f.who(e.client, e.test)), widen(e.end == "done" && e.output.value_or(0) > 0 ? int_text(*e.output) + (*e.output == 1 ? " token" : " tokens") : end_text(e)), widen(when_text(e.at)), 0});
        }
        const auto put = [&s](int line, const wchar_t* word, const std::string& figure_ = {}) { s.quiet[line].emplace_back(word, widen(figure_)); };
        if (a.server) {
            if (const auto last = std::find_if(f.recent.begin(), f.recent.end(), [](const Figures::Ended& e) { return e.first.has_value(); }); last != f.recent.end()) put(0, L"First token", span_text(*last->first));
            double in = 0, out = 0;
            for (const Card& c : f.cards) in += c.in.value_or(0), out += c.out.value_or(0);
            if (up && f.disk.weights > 0) put(0, L"From disk", size_text(f.disk.weights));
            if (up && (in >= kSomeFlow || out >= kSomeFlow)) put(0, L"PCIe", "\xE2\x86\x93" + flow_text(in) + " \xE2\x86\x91" + flow_text(out) + " GB/s");          // at work the bus, at rest what is kept
            else if (f.disk.cache && *f.disk.cache > 0) put(0, L"Disk cache", size_text(*f.disk.cache));
            if (up && f.verified.on && f.verified.begun && !f.verified.damaged) put(0, L"Verified");
            if (up && f.next == "idle_at" && f.next_at > 0) put(1, L"Unloads", "at " + clock_text(f.next_at));
            else if (up && f.next == "idle_after" && f.next_after > 0) put(1, L"Unloads", "after " + span_text(f.next_after) + " idle");
            else if (up && f.next == "stays") put(1, L"Stays loaded");
            if (f.today.known) put(1, L"Today", int_text(f.today.requests) + (f.today.requests == 1 ? " request" : " requests"));
            s.wrong = f.verified.damaged ? L"Weights damaged" : g.errors ? widen(g.errors == 1 ? "1 new error" : count(g.errors, "new errors")) : L"";
        } else if (as_of > 0) {
            put(0, L"Figures from", when_text(as_of));
        }
    }

    say.erase(std::remove(say.begin(), say.end(), std::string()), say.end());
    if (!small_)
        for (const std::string& x : say) s.say.push_back(widen(x));
    s.figure = widen(figure);
    s.unit = widen(unit);
    s.beside = widen(beside);
    s.model = widen(model);
    s.right = widen(right);

    // for a screen reader: all that is seen first, in one sentence
    std::string all = "BFuzed: " + figure + (unit.empty() ? "" : " " + unit);
    for (const std::string& x : {model, g.state == State::Working || g.state == State::Ready ? together + (f.parallel > 0 ? " parallel" : "") : say.empty() ? std::string() : say[0], total > 0 ? "VRAM " + percent(used, total) + ", " + gb(used) + " of " + gb(total) + " GB" : std::string(),
                                 s.ram.all > 0 ? "RAM " + narrow(s.ram.percent) + ", " + gb(f.ram.total - f.ram.free) + " of " + gb(f.ram.total) + " GB" : std::string()})
        if (!x.empty()) all += ", " + x;
    for (const Ring& r : s.rings)
        if (!r.figure.empty()) all += ", " + narrow(r.word) + " " + narrow(r.figure) + (r.unit.empty() ? "" : " ") + narrow(r.unit);
    w.summary = widen(all);
    return w;
}

}  // namespace bfuzed::studio
