#include "server/glance.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <vector>

#include "serve/api_json.hpp"

namespace bfuzed {
namespace {
constexpr double kTurnsWithin = 600.0;
constexpr size_t kManyTurns = 6;
constexpr double kCrashStays = 3600.0;                        // so long the page tells of a crash that has mended itself
constexpr double kReadsFromDisk = 100e6;                      // bytes: less than this is not worth a word

Json parsed(const std::string& json) {
    Json j;
    std::string err;
    if (json.empty() || !json_parse(json, j, err)) return {};
    return j;
}
std::string text_of(const Json* j, const char* key) {
    const Json* x = j ? j->get(key) : nullptr;
    return x && x->is_str() ? x->s : "";
}
double number_of(const Json* j, const char* key) {
    double v = 0.0;
    json_number(j ? j->get(key) : nullptr, v);
    return v;
}
bool flag_of(const Json* j, const char* key) {
    bool v = false;
    json_bool(j ? j->get(key) : nullptr, v);
    return v;
}
Raw copy_of(const Json& j, const char* key) {
    const Json* x = j.get(key);
    return {x ? json_dumps(*x) : "null"};
}

const char* word_of(const std::string& state) {
    static constexpr struct { const char *state, *word; } kWords[] = {{"none", "No model yet"}, {"unloaded", "Unloaded"}, {"loading", "Loading"}, {"ready", "Ready"}, {"working", "Working"},
                                                                      {"unloading", "Unloading"}, {"paused", "Paused"}, {"failed", "Failed"}, {"updating", "Updating"}};
    for (const auto& w : kWords)
        if (state == w.state) return w.word;
    return "";
}

std::string clock_text(double t) {
    const std::time_t at = static_cast<std::time_t>(t);
    std::tm a{};
#ifdef _WIN32
    localtime_s(&a, &at);
#else
    localtime_r(&at, &a);
#endif
    char s[16];
    std::strftime(s, sizeof(s), "%H:%M", &a);
    return s;
}

std::string gb(double bytes) { return json_text(bytes / static_cast<double>(1ull << 30), 1) + " GB"; }

}  // namespace

Glance::Glance(Board& board, Timers& timers, Notes& notes, const Levels& levels) : board_(board), timers_(timers), notes_(notes), levels_(levels) {
    board_.on_wanted("glance", [this](const std::string&, bool on) { if (on) put(); });
    board_.on_change({"engine", "library", "settings", "downloads", "update", "errors", "notes", "page"}, [this] { touched(); });
}

void Glance::touched() { if (board_.wanted("glance")) put(); }

void Glance::start() { look(); }

std::string Glance::notices() const {
    static constexpr struct { const char *begins, *key; } kSwitches[] = {
        {"came-", "notify-download"}, {"download", "notify-download-trouble"}, {"load-failed", "notify-load-failed"}, {"engine-stopped", "notify-engine-stopped"}, {"loaded-again", "notify-loaded-again"}, {"update", "notify-update"}};
    const Json all = parsed(notes_.notices());
    JsonObject o;
    for (const auto& [id, n] : all.o) {
        bool wanted = true;
        for (const auto& s : kSwitches)
            if (id.compare(0, std::char_traits<char>::length(s.begins), s.begins) == 0) wanted = !is_on || is_on(s.key);
        if (wanted) o(id, n);
    }
    return o.str();
}

void Glance::put() {
    const std::lock_guard<std::mutex> one(put_mu_);
    const Json engine = parsed(board_.get("engine")), settings = parsed(board_.get("settings")), downloads = parsed(board_.get("downloads")), update = parsed(board_.get("update")), errors = parsed(board_.get("errors"));
    const Json* const model = engine.get("model");
    const std::string id = text_of(model, "id");
    std::string state = text_of(&engine, "state");
    if (state == "ready" && number_of(&engine, "running") > 0) state = "working";
    JsonObject o;
    o("state", state)("word", word_of(state))("model", copy_of(engine, "model"))("short", text_or_null(id.empty() ? "" : text_of(model, "name") + " " + text_of(model, "number")));
    for (const char* key : {"why", "then", "running", "queued", "loading", "change", "holds", "can", "free_vram"}) o(key, copy_of(engine, key));

    JsonObject models;
    int order = 0;
    const bool up = state == "ready" || state == "working";
    for (const Level& l : levels_.all()) {
        if (!l.ready) continue;
        const double seconds = levels_.usual_seconds(l.id), v = speed ? speed(l.id) : 0.0;
        models(l.id, JsonObject()("order", order++)("name", l.name)("number", l.number)("last", l.last > 0.0 ? Raw{json_text(l.last)} : Raw{"null"})("loaded", up && l.id == id)
                                 ("seconds", seconds > 0.0 ? Raw{json_text(seconds, 0)} : Raw{"null"})("speed", v > 0.0 ? Raw{json_text(v, 0)} : Raw{"null"}));
    }
    std::vector<std::pair<double, std::string>> presets;
    if (const Json* p = settings.get("presets"))
        for (const auto& [name, x] : p->o) presets.emplace_back(number_of(&x, "order"), name);
    std::stable_sort(presets.begin(), presets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> names = {"Auto"};
    for (const auto& p : presets) names.push_back(p.second);
    o("models", models)("presets", names)("preset", text_or_null(text_of(&settings, "preset")))("modified", flag_of(&settings, "modified"));

    double bytes = 0.0, done = 0.0, left = 0.0;
    int count = 0;
    if (const Json* items = downloads.get("items"))
        for (const auto& [name, x] : items->o) {
            const std::string s = text_of(&x, "state");
            if (s == "done" || s == "failed") continue;
            ++count, bytes += number_of(&x, "bytes"), done += number_of(&x, "done"), left = std::max(left, number_of(&x, "left"));
        }
    if (count) {
        const int percent = bytes > 0.0 ? static_cast<int>(100.0 * done / bytes) : 0;                       // (in minutes: a second more or less is nothing that a menu has to be drawn anew for)
        o("downloads", JsonObject()("count", count)("percent", percent)("left", left > 0.0 ? Raw{json_text(60.0 * std::ceil(left / 60.0), 0)} : Raw{"null"})("text", (count == 1 ? "1 download, " : std::to_string(count) + " downloads, ") + std::to_string(percent) + " %"));
    } else {
        o("downloads", nullptr);
    }
    const std::string update_state = text_of(&update, "state"), version = text_of(&update, "version");
    const bool quiet = number_of(&update, "quiet_until") > wall_now() || flag_of(&update, "skipped") || (!version.empty() && text_of(&update, "skipped") == version);
    if (!version.empty() && !quiet && update_state != "none" && update_state != "failed") o("update", JsonObject()("version", version)("state", update_state)("text", "BFuzed " + version + " is available"));
    else o("update", nullptr);
    o("errors", static_cast<int>(number_of(&errors, "new")))("notices", Raw{notices()})("theme", text_or_null(remembered ? remembered("theme") : ""))("studio", Raw{studio ? studio() : "{}"});
    board_.put("glance", o.str());
}

// ---------------------------------------------------------------------------------------------------------------------
// Notes and notifications about the engine
// ---------------------------------------------------------------------------------------------------------------------

void Glance::look() {
    const std::lock_guard<std::mutex> one(look_mu_);
    const Json e = parsed(board_.get("engine"));
    const std::string state = text_of(&e, "state"), model = text_of(e.get("model"), "id"), name = text_of(e.get("model"), "name") + " " + text_of(e.get("model"), "number");
    const double since = number_of(&e, "since"), now = wall_now();
    if (state.empty()) return;
    const bool news = state != state_ || since != since_;
    const Json* const cause = e.get("cause");

    // settings that wait for a reload
    const Json* const reload = e.get("reload");
    const size_t waiting = reload ? reload->a.size() : 0;
    if (waiting && state == "ready") {
        const double seconds = number_of(&e, "reload_seconds");
        Note n;
        n.rank = Note::Rank::Waits, n.kind = "reload";
        n.text = (waiting == 1 ? "1 changed setting needs a reload" : std::to_string(waiting) + " changed settings need a reload") + (seconds > 0.0 ? ", about " + json_text(seconds, 0) + " s." : ".");
        n.keys = {{Note::Key::Call, "Reload now", "/v1/reload", "{}"}, {Note::Key::Go, "Show", "#settings?show=waiting", ""}};
        notes_.put("reload", n);
    } else {
        notes_.take("reload");
    }

    if (news && state == "failed") {
        const Json* const f = e.get("failed");
        const std::string message = text_of(f, "message"), file = text_of(f, "file");
        const bool loading = text_of(f, "while") == "loading";
        const std::string to = file.empty() ? "#activity/errors" : "#activity/errors/" + file;
        if (loading) notes_.tell("load-failed", name + " did not load: " + message, to, {{Note::Key::Go, "Show", to, ""}});
        else notes_.tell("engine-stopped", message + (text_of(f, "again") == "request" ? " The next request loads the model again." : ""), to, {{Note::Key::Go, "Show", to, ""}});
    }
    if (state == "failed") notes_.take("crashed");             // the state says it itself
    if (news && state == "ready") {
        notes_.take("interrupted");
        tell_of_crash();
        const std::string kind = text_of(cause, "kind");
        if (kind == "pause" && !text_of(cause, "who").empty()) notes_.tell("loaded-again", name + " is loaded again.", "#dashboard");
        if (kind == "request" && !model_.empty() && model != model_) turns_.push_back(now);
        model_ = model;
    }
    while (!turns_.empty() && now - turns_.front() > rule_time(kTurnsWithin)) turns_.pop_front();
    if (turns_.size() >= kManyTurns) {
        const double seconds = number_of(&e, "usual_seconds");
        Note n;
        n.rank = Note::Rank::Slow, n.kind = "turns";
        n.text = "Programs take turns with different models: " + std::to_string(turns_.size()) + " changes in 10 min" + (seconds > 0.0 ? ", about " + json_text(seconds, 0) + " s each." : ".");
        n.keys = {{Note::Key::Go, "Loading rules", "#settings/loading", ""}};
        notes_.put("turns", n);
    } else {
        notes_.take("turns");
    }
    if (state != "ready") {
        notes_.take("from_disk"), notes_.take("weights");
        const std::lock_guard<std::mutex> lock(crash_mu_);
        damaged_ = 0.0, damaged_file_.clear();
    }
    state_ = state, since_ = since;
}

void Glance::engine_gone(const EngineEnd& e, bool loading) {
    if (e.wanted || loading) return;
    const std::lock_guard<std::mutex> lock(crash_mu_);
    crash_ = {wall_now(), e.cut_off, ""};
}

void Glance::error_file(const std::string& name) {
    const std::lock_guard<std::mutex> lock(crash_mu_);
    if (crash_.at > 0.0 && crash_.file.empty()) crash_.file = name;
}

// The model is there again, and somebody may have seen his program break off in the middle.
void Glance::tell_of_crash() {
    const std::lock_guard<std::mutex> lock(crash_mu_);
    if (crash_.at == 0.0) return;
    Note n;
    n.rank = Note::Rank::Slow, n.kind = "crashed", n.can_hide = true;
    n.text = "The engine stopped unexpectedly at " + clock_text(crash_.at) + " and was started again." + (crash_.cut_off ? " " + std::to_string(crash_.cut_off) + (crash_.cut_off == 1 ? " request was" : " requests were") + " cut off." : "");
    n.keys = {{Note::Key::Go, "Show the error", crash_.file.empty() ? "#activity/errors" : "#activity/errors/" + crash_.file, ""}};
    n.error = crash_.file;
    notes_.put("crashed", n);
    crash_.at = 0.0;
    timers_.cancel(forget_);
    forget_ = timers_.after(rule_time(kCrashStays), [this] { notes_.take("crashed"); });
}

// The engine says it again and again; it is one error until there are more of them.
std::string Glance::file_of_damage(double weights, const std::string& message) {
    const std::lock_guard<std::mutex> lock(crash_mu_);
    if (weights > damaged_ && weights_failed) damaged_ = weights, damaged_file_ = weights_failed(message);
    return damaged_file_;
}

void Glance::engine_says(const Json& report) {
    if (const Json* h = report.get("health")) {
        const double damaged = number_of(h, "damaged"), repaired = number_of(h, "repaired");
        Note n;
        if (damaged > 0) {
            n.rank = Note::Rank::Broken, n.kind = "weights_damaged", n.text = "Weights in memory are damaged and could not be repaired.";
            n.keys = {{Note::Key::Call, "Load again", "/v1/reload", "{}"}};
            n.error = file_of_damage(damaged, n.text);
            notes_.put("weights", n);
        } else if (repaired > 0) {
            n.rank = Note::Rank::Harm, n.kind = "weights_repaired", n.can_hide = true;
            n.text = "Damaged weights were repaired in memory (" + json_text(repaired, 0) + "). If it happens again, test the RAM of this computer.";
            notes_.put("weights", n);
        }
    }
    if (const Json* m = report.get("memory")) {
        const double bytes = number_of(m->get("disk"), "weights");
        if (bytes < kReadsFromDisk) return notes_.take("from_disk");
        Note n;
        n.rank = Note::Rank::Slow, n.kind = "from_disk", n.text = gb(bytes) + " of the model are read from the disk, because RAM is short.";
        n.keys = {{Note::Key::Go, "Change model", "#dashboard?chooser", ""}};
        notes_.put("from_disk", n);
    }
}

void Glance::interrupted(const std::string& model) {
    Note n;
    n.rank = Note::Rank::Waits, n.kind = "interrupted", n.text = "The model was not loaded at the start: the last attempt failed.";
    n.keys = {{Note::Key::Call, "Load", "/v1/load", JsonObject()("model", model)("wait", false).str()}, {Note::Key::Go, "Show the errors", "#activity/errors", ""}};
    n.can_hide = true;
    notes_.put("interrupted", n);
}

}  // namespace bfuzed
