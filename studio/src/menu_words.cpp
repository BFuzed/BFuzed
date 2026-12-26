#include "menu_words.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace bfuzed::studio {
namespace {
Item line() { return {.kind = Item::Line}; }
Item entry(const std::string& text, Act act, std::string with = {}, Item::Weight weight = Item::Plain) { return {.text = widen(text), .act = act, .with = std::move(with), .weight = weight}; }
Item ticked(Item i, bool yes) {
    i.ticked = yes;
    return i;
}

// "Change model": what is downloaded, the one used last first, a tick at the loaded one.
Item levels(const Glance& g, const char* title) {
    Item i = entry(title, Act::None);
    for (const Level& l : g.levels) {
        Item x = ticked(entry(l.name + " " + l.number, Act::LoadLevel, l.id), l.loaded);
        if (l.seconds && !l.loaded) x.right = widen(std::to_string(std::max(1L, std::lround(*l.seconds))) + " s");
        i.more.push_back(std::move(x));
    }
    if (!i.more.empty()) i.more.push_back(line());
    i.more.push_back(entry("All models", Act::Open, "#models"));
    return i;
}

Item presets(const Glance& g) {
    const std::string now = g.preset.empty() ? "Auto" : g.preset;
    Item i = entry("Preset: " + now + (g.modified ? ", modified" : ""), Act::None);
    for (const std::string& p : g.presets.empty() ? std::vector<std::string>{"Auto"} : g.presets) i.more.push_back(ticked(entry(p, Act::Preset, p), p == now));
    i.more.push_back(line());
    i.more.push_back(entry("All presets", Act::Open, "#settings/presets"));
    return i;
}

Item pause(const Around& a) {
    Item i = entry("Pause", Act::None);
    i.more = {entry("For 1 hour", Act::Pause, "3600"), entry("For 3 hours", Act::Pause, "10800"), entry("Until I resume", Act::Pause, "")};
    std::string keys = a.shortcut;
    std::replace(keys.begin(), keys.end(), '+', ' ');
    i.more.back().right = widen(keys);
    return i;
}

void mini_items(std::vector<Item>& m, const Options& o) {
    m.push_back(line());
    m.push_back(ticked(entry("Always on top", Act::MiniTop, o.mini_top ? "off" : "on"), o.mini_top));
    Item size = entry("Size", Act::None);
    for (const char* s : {"Small", "Medium", "Large"}) {
        std::string w = s;
        w[0] = static_cast<char>(w[0] - 'A' + 'a');
        size.more.push_back(ticked(entry(s, Act::MiniSize, w), o.mini_size == w));
    }
    m.push_back(std::move(size));
    Item opacity = entry("Opacity", Act::None);
    for (const int p : {100, 85, 70, 50}) opacity.more.push_back(ticked(entry(std::to_string(p) + " %", Act::MiniOpacity, std::to_string(p)), o.mini_opacity == p));
    m.push_back(std::move(opacity));
    m.push_back(ticked(entry("Hide over full-screen apps", Act::MiniFullScreen, o.mini_steps_aside ? "off" : "on"), o.mini_steps_aside));
    m.push_back(ticked(entry("Click-through", Act::MiniThrough, o.mini_through ? "off" : "on"), o.mini_through));
    m.push_back(entry("Close mini window", Act::MiniClose));
}

}  // namespace

std::string requests_text(int n) { return std::to_string(n) + (n == 1 ? " request is running." : " requests are running."); }

std::string busy_text(int requests, const std::string& what) {
    static const std::map<std::string, const char*> can = {{"load", "The model can be changed"}, {"unload", "The model can be unloaded"}, {"pause", "BFuzed can be paused"}, {"quit", "BFuzed can end"}};
    return requests_text(requests) + " " + can.at(what) + (requests == 1 ? " when it has finished." : " when they have finished.");
}

std::string stay_text(const std::string& what, const std::string& model) {
    if (what == "load") return "Stay with " + (model.empty() ? "this model" : model);
    return what == "unload" ? "Keep it loaded" : what == "pause" ? "Do not pause" : "Keep it as it is";
}

std::string word_of(const Glance& g) {
    if (g.state == State::Paused && !g.game.empty()) return "Paused for " + g.game;
    static const std::map<State, const char*> words = {{State::Ended, "Not running"}, {State::Starting, "Starting"}, {State::None, "No model yet"}, {State::Unloaded, "Unloaded"}, {State::Loading, "Loading"}, {State::Ready, "Ready"},
                                                       {State::Working, "Working"}, {State::Unloading, "Unloading"}, {State::Paused, "Paused"}, {State::Failed, "Failed"}, {State::Updating, "Updating"}};
    return words.at(g.state);
}

Head menu_head(const Glance& g, const Figures& f, const Around& a) {
    Head h;
    h.state = g.state;
    h.done = static_cast<float>(g.percent.value_or(0) / 100);
    if (!a.server) {
        h.title = L"BFuzed";
        h.line = g.state == State::Starting ? L"Starting" : g.state == State::Updating ? L"Updating" : L"The server is not running";
        h.why = widen(!a.leaves.empty() ? a.leaves : a.stopped ? "" : a.trouble);
        return h;
    }
    h.title = widen(g.name.empty() ? "BFuzed" : g.model());
    std::string line = g.state == State::Paused ? "Paused" : word_of(g);                              // (for which game: that stands in the reason)
    if (g.state == State::Working && f.output) line += ", " + speed_text(*f.output) + " tokens/s";
    else if (g.state == State::Working && f.prefill) line += ", " + speed_text(*f.prefill) + " tokens/s prefill";
    else if (g.state == State::Loading && g.percent) line += ", " + std::to_string(std::lround(*g.percent)) + " %";
    const bool held = g.state == State::Ready || g.state == State::Working || g.state == State::Loading || g.state == State::Unloading;
    if (held && !f.cards.empty() && f.cards[0].total > 0) {
        h.card = f.cards[0];
        h.memory = widen(gb_text(h.card.used) + " of " + gb_text(h.card.total) + " GB VRAM");
    } else if (g.state == State::Failed && f.failed_at > 0) {
        line += " at " + clock_text(f.failed_at);
    } else if ((g.state == State::Unloaded || g.state == State::Paused) && g.free_vram) {
        line += ", " + gb_text(*g.free_vram) + " GB VRAM free";
    }
    h.line = widen(line);
    h.why = widen(!g.change.empty() ? g.change : g.why + (g.why.empty() || g.then.empty() ? "" : " ") + g.then);
    return h;
}

std::vector<Item> menu_items(const Glance& g, const Options& o, const Around& a) {
    std::vector<Item> m;
    m.push_back({.kind = Item::Head, .act = a.server ? Act::Open : Act::None, .with = "#dashboard"});
    m.push_back(line());
    if (!a.server) {
        if (g.state == State::Ended) {
            m.push_back(entry("Start the server", Act::StartServer, "", Item::Main));
            if (!a.stopped) m.push_back(entry("Show the error", Act::ShowError));
        }
    } else if (!g.change.empty()) {
        m.push_back(entry("Change now", Act::ChangeNow, "", Item::Main));
        m.push_back(entry(stay_text(g.change_to, g.name), Act::CancelChange));
    } else {
        switch (g.state) {
            case State::Working:
            case State::Ready:
                m.push_back(entry("Unload", Act::Unload));
                if (g.able("keep")) m.push_back(entry("Keep loaded this time", Act::Keep, "on"));
                if (g.able("unkeep")) m.push_back(ticked(entry("Keep loaded this time", Act::Keep, "off"), true));
                m.push_back(levels(g, "Change model"));
                m.push_back(presets(g));
                m.push_back(pause(a));
                break;
            case State::Loading:
                m.push_back(entry("Stop loading", Act::StopLoading));
                m.push_back(presets(g));
                break;
            case State::Unloaded:
                m.push_back(entry("Load", Act::Load, "", Item::Main));
                m.push_back(levels(g, "Load another model"));
                m.push_back(presets(g));
                m.push_back(pause(a));
                break;
            case State::Paused:
                m.push_back(entry("Resume", Act::Resume, "", Item::Main));
                m.push_back(entry("Resume and stay unloaded", Act::ResumeEmpty));
                if (!g.game.empty()) m.push_back(entry("Never for this game", Act::NeverForThis));
                m.push_back(levels(g, "Change model"));
                break;
            case State::Failed:
                m.push_back(entry("Load again", Act::Load, "", Item::Main));
                m.push_back(entry("Show the error", Act::ShowError));
                m.push_back(levels(g, "Change model"));
                break;
            case State::None: m.push_back(entry("Download a model", Act::Open, "#models", Item::Main)); break;
            default: break;
        }
    }
    if (m.back().kind != Item::Line) m.push_back(line());
    const size_t before = m.size();
    if (g.downloads.count) {
        Item d = entry(g.downloads.text.empty() ? std::to_string(g.downloads.count) + (g.downloads.count == 1 ? " download" : " downloads") : g.downloads.text, Act::None);
        d.more = {entry("Pause all", Act::PauseDownloads), entry("Show", Act::Open, "#models")};
        m.push_back(std::move(d));
    }
    if (!g.update.empty()) m.push_back(entry(g.update, Act::Open, "#settings/about"));
    if (g.errors) m.push_back(entry(std::to_string(g.errors) + (g.errors == 1 ? " new error" : " new errors"), Act::Open, "#activity/errors"));
    if (m.size() > before) m.push_back(line());
    m.push_back(entry("Open BFuzed", Act::Open, "", Item::Strong));
    if (a.server) {
        m.push_back(entry("Open in browser", Act::Browser));
        m.push_back(entry("Copy base URL", Act::CopyAddress));
    }
    if (!a.from_mini) m.push_back(ticked(entry("Mini window", Act::Mini, o.mini ? "off" : "on"), o.mini));
    if (a.server) m.push_back(entry("Settings", Act::Open, "#settings"));
    if (a.from_mini) mini_items(m, o);
    m.push_back(line());
    m.push_back(entry(a.server && !a.ours ? "Quit Studio" : "Quit BFuzed", Act::Quit));
    if (a.server && !a.ours) m.back().right = L"the server goes on";
    return m;
}

std::wstring tip_of(const Glance& g, const Figures& f, const Around& a) {
    if (!a.server) return !a.leaves.empty() ? L"BFuzed\n" + widen(a.leaves) : g.state == State::Starting ? L"BFuzed\nStarting" : L"BFuzed\nThe server is not running";
    std::string first = word_of(g), second = g.then;
    if (g.state == State::Loading && g.percent) first += " " + std::to_string(static_cast<int>(*g.percent / 10) * 10) + " %";
    if (g.state == State::Working) {
        if (f.output) first += ", " + speed_text(*f.output) + " tokens/s";
        else if (f.prefill) first += ", " + speed_text(*f.prefill) + " tokens/s prefill";
        second = std::to_string(std::max(1, g.running)) + (g.running > 1 ? " requests" : " request") + (g.queued ? ", " + std::to_string(g.queued) + " queued" : "");
    }
    if (!g.name.empty() && g.state != State::Paused && g.state != State::Unloaded) first = g.model() + ": " + first;
    if (!f.cards.empty() && f.cards[0].total > 0 && g.state == State::Working) second = gb_text(f.cards[0].used) + " of " + gb_text(f.cards[0].total) + " GB VRAM";
    if (g.downloads.count && g.state != State::Working) second = g.downloads.text;
    return widen(first + (second.empty() ? "" : "\n" + second));
}

}  // namespace bfuzed::studio
