#include "server/hardware_module.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <utility>
#ifndef _WIN32
#include <filesystem>
#include <fstream>
#endif

#include "memory/memory_now.hpp"
#include "platform/computer.hpp"
#include "platform/file_facts.hpp"
#include "platform/helper.hpp"
#include "platform/processor.hpp"
#include "serve/api_json.hpp"
#include "util/console.hpp"
#include "util/whole_file.hpp"
#ifdef _WIN32
#include "platform/cards.hpp"
#endif

namespace bfuzed {
namespace {
constexpr int kAbout = 15;                                    // seconds that a test takes, as long as it has not said it itself
constexpr const char* kPlace = "#settings/hardware";

double number_of(const Json& j, const char* key) {
    double v = 0.0;
    json_number(j.get(key), v);
    return v;
}
std::string text_of(const Json& j, const char* key) {
    const Json* const v = j.get(key);
    return v && v->is_str() ? v->s : std::string();
}
std::string gigabytes(uint64_t bytes) { return std::to_string(std::llround(static_cast<double>(bytes) / 1073741824.0)) + " GB"; }

std::vector<std::string> cards_of_others() {                  // nothing runs on them, but it helps to say what was found
#ifdef _WIN32
    return SystemCards().others();
#else
    std::vector<std::string> all;
    std::error_code none;
    for (std::filesystem::directory_iterator it("/sys/bus/pci/devices", none), end; !none && it != end; it.increment(none)) {
        const auto word = [&](const char* name) { std::string s; std::ifstream(it->path() / name) >> s; return s; };
        if (word("class").compare(0, 4, "0x03") != 0) continue;                                              // a display controller
        const std::string maker = word("vendor");
        if (const char* const name = maker == "0x1002" ? "AMD graphics" : maker == "0x8086" ? "Intel graphics" : nullptr) all.emplace_back(name);
    }
    return all;
#endif
}

struct CardSeen { int index = 0; std::string bus, name; uint64_t total = 0; };
struct Seen {                                                 // what makes a computer another one
    std::vector<CardSeen> cards;
    uint64_t ram = 0;
    std::string driver;
};
struct Disk {
    std::string name;                                         // "D:"
    std::vector<std::string> uses, holds;                     // "models", "ple"; "Models folder", "PLE"
    std::optional<uint64_t> free;                             // empty: it has not answered
};
struct Word { std::string text, about, drive; };              // about: "card", "models", "ple", "prompt_cache"

}  // namespace

struct HardwareModule::Shared {
    std::atomic<bool> soon{false};                            // the topic is going to be put
    std::mutex mu;                                            // all of these. Whoever has it and finds `over` false may use the module
    bool over = false;
    bool begun = false;                                       // the file was read: before that nothing is compared with it, and nothing written over it
    ProcessorFacts processor;
    std::vector<std::string> others;
    std::vector<Disk> disks;
    bool looks = false, again = false;                        // a thread looks at the drives; and once more when it is through
    // with what was there when the program ran last
    std::optional<Seen> before;
    struct Change { std::string text; int gone = -1; };       // gone: the number of the card that is not there any more
    std::vector<Change> changed;
    // what tests have found; of a card by its address and its name, of a drive by its name
    double tested = 0.0;
    std::map<std::string, std::pair<double, double>> links;   // bytes a second to it, from it
    std::map<std::string, std::pair<double, double>> reads;   // bytes a second, when
    std::vector<Word> words;
    std::string saved;                                        // the file, as it is
    // the one that is under way
    struct Step { std::string id, text; double seconds = 0.0; };
    struct Test {
        uint64_t number = 0;
        std::unique_ptr<Helper> helper;
        std::vector<Step> steps;
        size_t at = 0;
        bool whole = false;                                   // it has said its last word
        std::map<int, std::string> cards;                     // by their numbers: address and name
        std::map<std::string, std::pair<double, double>> links, reads;
        std::vector<Word> words;
        Timers::Id too_long = 0;
    };
    std::optional<Test> test;
    uint64_t tests = 0;
};

HardwareModule::HardwareModule(Board& board, Notes& notes, Timers& timers, std::string engine_program, std::string file, double patience)
    : board_(board), notes_(notes), timers_(timers), program_(std::move(engine_program)), file_(std::move(file)), patience_(patience), s_(std::make_shared<Shared>()) {
    board_.on_wanted("hardware", [this](const std::string&, bool wanted) {
        if (!wanted) return;
        touched();
        const std::lock_guard<std::mutex> lock(s_->mu);
        look();
    });
}

void HardwareModule::start() {
    std::string note;
    const Json j = read_own_json(file_, note);
    if (!note.empty()) console::warn("%s\n", console::reason(note));
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (const Json* seen = j.get("seen")) {
            Seen b;
            b.ram = static_cast<uint64_t>(number_of(*seen, "ram")), b.driver = text_of(*seen, "driver");
            if (const Json* list = seen->get("cards"))
                for (const Json& c : list->a) b.cards.push_back({static_cast<int>(number_of(c, "index")), text_of(c, "bus"), text_of(c, "name"), static_cast<uint64_t>(number_of(c, "total"))});
            s_->before = std::move(b);
        }
        s_->tested = number_of(j, "tested");
        const auto pairs = [&j](const char* name, std::map<std::string, std::pair<double, double>>& to) {
            if (const Json* o = j.get(name))
                for (const auto& [key, v] : o->o)
                    if (v.a.size() == 2) json_number(&v.a[0], to[key].first), json_number(&v.a[1], to[key].second);
        };
        pairs("links", s_->links), pairs("reads", s_->reads);
        if (const Json* said = j.get("words"))
            for (const Json& w : said->a) s_->words.push_back({text_of(w, "text"), text_of(w, "about"), text_of(w, "drive")});
        s_->begun = true;
    }
    touched();
}

void HardwareModule::stop() {
    std::unique_ptr<Helper> helper;                           // goes without the lock: it waits for heard() to come back
    const std::lock_guard<std::mutex> lock(s_->mu);
    s_->over = true;
    if (s_->test) helper = std::move(s_->test->helper);
    s_->test.reset();
}

// On the thread of the timers, where nobody holds a lock that a hook might want.
void HardwareModule::touched() {
    if (s_->soon.exchange(true)) return;
    timers_.after(0.0, [this, s = s_] {
        const std::lock_guard<std::mutex> lock(s->mu);
        s->soon = false;
        if (s->over || !s->begun) return;
        compare();
        if (board_.wanted("hardware")) put();
    });
}

double HardwareModule::drive_speed(const std::string& path) const {
    std::string name = files::drive_root(path);               // (by the path alone: no drive is asked)
    while (name.size() > 1 && (name.back() == '/' || name.back() == '\\')) name.pop_back();
    const std::lock_guard<std::mutex> lock(s_->mu);
    const auto at = s_->reads.find(name);
    return at == s_->reads.end() ? 0.0 : at->second.first;
}

void HardwareModule::look() {
    if (s_->over) return;
    if (std::exchange(s_->looks, true)) return void(s_->again = true);
    std::thread([this, s = s_, there = places ? places() : std::vector<Place>()] {
        const auto tell = [this, &s](auto&& f) {              // false: the module has gone
            const std::lock_guard<std::mutex> lock(s->mu);
            if (s->over) return false;
            f();
            touched();
            return true;
        };
        const ProcessorFacts processor = processor_facts();
        const std::vector<std::string> others = cards_of_others();
        if (!tell([&] { s->processor = processor, s->others = others; })) return;
        const auto note = [](std::vector<std::string>& to, const std::string& what) { if (std::find(to.begin(), to.end(), what) == to.end()) to.push_back(what); };
        std::vector<Disk> all;
        for (const Place& p : there) {
            files::Drive d;
            const std::string name = files::drive(p.path, d) == files::Trouble::None ? d.name : files::drive_root(p.path);
            if (name.empty()) continue;
            auto at = std::find_if(all.begin(), all.end(), [&](const Disk& x) { return x.name == name; });
            if (at == all.end()) all.push_back({name, {}, {}, d.free}), at = all.end() - 1;
            note(at->uses, p.use), note(at->holds, p.holds);
            if (!tell([&] { if (all.size() > s->disks.size()) s->disks = all; })) return;                    // (one that sleeps does not hold up the others)
        }
        tell([&] {
            s->disks = all, s->looks = false;
            if (std::exchange(s->again, false)) look();
        });
    }).detach();
}

// ---------------------------------------------------------------------------------------------------------------------
// The topic
// ---------------------------------------------------------------------------------------------------------------------

void HardwareModule::compare() {
    const std::optional<Cards> there = cards ? cards() : std::nullopt;
    if (!there) return;
    Seen now;
    for (const Card& c : there->cards) now.cards.push_back({c.index, c.bus, c.name, c.total});
    now.ram = host_total_now(), now.driver = there->driver;
    s_->changed.clear();
    if (const std::optional<Seen>& was = s_->before) {
        std::vector<CardSeen> fresh = now.cards;
        std::vector<CardSeen> gone;
        for (const bool same_place : {true, false}) {         // one that was put into another slot is the same one
            std::vector<CardSeen> open = same_place ? was->cards : std::exchange(gone, {});
            for (const CardSeen& c : open) {
                const auto at = std::find_if(fresh.begin(), fresh.end(), [&](const CardSeen& x) { return x.name == c.name && (!same_place || same_bus(x.bus, c.bus)); });
                if (at != fresh.end()) fresh.erase(at);
                else gone.push_back(c);
            }
        }
        for (const CardSeen& c : gone) s_->changed.push_back({"The " + c.name + " is gone.", c.index});
        for (const CardSeen& c : fresh) s_->changed.push_back({"New: " + c.name + ", " + gigabytes(c.total) + " of VRAM.", -1});
        const uint64_t more = std::max(was->ram, now.ram) - std::min(was->ram, now.ram);
        if (was->ram && now.ram && more >= uint64_t(2) << 30) s_->changed.push_back({gigabytes(now.ram) + " of RAM instead of " + gigabytes(was->ram) + ".", -1});
        if (!was->driver.empty() && !now.driver.empty() && was->driver != now.driver) s_->changed.push_back({"NVIDIA driver " + now.driver + " instead of " + was->driver + ".", -1});
    }
    save();
}

void HardwareModule::save() {
    Seen now;
    if (const std::optional<Cards> there = cards ? cards() : std::nullopt) {
        for (const Card& c : there->cards) now.cards.push_back({c.index, c.bus, c.name, c.total});
        now.ram = host_total_now(), now.driver = there->driver;
    } else if (s_->before) {
        now = *s_->before;
    }
    JsonArray cards_seen, said;
    for (const CardSeen& c : now.cards) cards_seen(JsonObject()("index", c.index)("bus", c.bus)("name", c.name)("total", c.total));
    const auto pairs = [](const std::map<std::string, std::pair<double, double>>& of) {
        JsonObject o;
        for (const auto& [key, v] : of) o(key, JsonArray()(v.first)(v.second));
        return o;
    };
    for (const Word& w : s_->words) said(JsonObject()("text", w.text)("about", w.about)("drive", w.drive));
    // RAM to the gigabyte: what the system keeps for itself is a little more or less each time, and a file that is the same need not be written
    const std::string text = JsonObject()("version", 1)("seen", JsonObject()("cards", cards_seen)("ram", (now.ram + (uint64_t(1) << 29)) >> 30 << 30)("driver", now.driver))("tested", s_->tested)("links", pairs(s_->links))(
                                 "reads", pairs(s_->reads))("words", said).str() + "\n";
    if (text == s_->saved) return;
    s_->saved = text;
    std::string err;
    if (!write_whole(file_, text, err)) console::detail("%s\n", console::reason(err));
}

void HardwareModule::put() {
    const Cards now = (cards ? cards() : std::nullopt).value_or(Cards());
    const std::string set = gpus ? gpus() : std::string();
    const auto named = [&set](int index) {                    // the setting names this card
        for (const char* p = set.c_str(); *p;) {
            char* end = nullptr;
            const long n = std::strtol(p, &end, 10);
            if (end == p) { ++p; continue; }
            if (n == index) return true;
            p = end;
        }
        return false;
    };
    const bool runs = in_use && std::any_of(now.cards.begin(), now.cards.end(), [this](const Card& c) { return in_use(c.bus); });
    JsonObject all, disks, best;
    int order = 0;
    for (const Card& c : now.cards) {
        const bool used = runs && in_use(c.bus);
        const std::string text = !c.supported ? "BFuzed needs an RTX 30, 40 or 50" : !runs ? "" : used ? "in use" : set.empty() ? "not used: one GPU is faster for this model" : "not used: GPUs is set to another one";
        const auto link = s_->links.find(c.bus + " " + c.name);
        all(std::to_string(c.index), JsonObject()("order", order++)("name", c.name)("vram", c.total)("driver", text_or_null(now.driver))("pcie", text_or_null(c.link))("used", used)("text", text_or_null(text))(
            "speed", link == s_->links.end() ? Raw{"null"} : Raw{JsonObject()("in", link->second.first, 0)("out", link->second.second, 0).str()}));
    }
    order = 0;
    for (const Disk& d : s_->disks) {
        const auto read = s_->reads.find(d.name);
        const bool known = read != s_->reads.end() && read->second.first > 0.0;
        std::string holds;
        for (const std::string& h : d.holds) holds += (holds.empty() ? "" : ", ") + h;
        disks(d.name, JsonObject()("order", order++)("holds", holds)("free", d.free)("reads", known ? Raw{json_text(read->second.first, 0)} : Raw{"null"})("tested", known ? Raw{json_text(read->second.second, 0)} : Raw{"null"}));
    }
    order = 0;
    for (const Best& b : recommended ? recommended() : std::vector<Best>()) best(b.family, JsonObject()("order", order++)("name", b.name)("level", b.level));

    JsonArray changed, problems;
    for (const Shared::Change& c : s_->changed) {
        const bool matters = c.gone >= 0 && named(c.gone);
        changed(JsonObject()("text", c.text + (matters ? " GPUs is set to it." : ""))("keys", to_json(matters ? std::vector<Note::Key>{{Note::Key::Call, "Use Auto", "/v1/settings", "{\"reset\":[\"gpu\"]}"}} : std::vector<Note::Key>())));
    }
    if (now.cards.empty() && !now.why.empty()) {
        std::string why = now.why;
        if (why[0] >= 'a' && why[0] <= 'z') why[0] = static_cast<char>(why[0] - 'a' + 'A');
        problems(JsonObject()("text", why)("keys", to_json(std::vector<Note::Key>{{Note::Key::Call, "Check again", "/v1/hardware/look", "{}"}})));
    }
    for (const Word& w : s_->words) {
        const auto disk = std::find_if(s_->disks.begin(), s_->disks.end(), [&](const Disk& d) { return d.name == w.drive; });
        if (!w.drive.empty() && (disk == s_->disks.end() || std::find(disk->uses.begin(), disk->uses.end(), w.about) == disk->uses.end())) continue;                               // it lies somewhere else now
        std::vector<Note::Key> keys;
        if (w.about == "ple") keys = {{Note::Key::Go, "Move it", "#models", ""}};
        else if (w.about == "models") keys = {{Note::Key::Go, "Folders", "#settings/folders", ""}};
        else if (w.about == "prompt_cache") keys = {{Note::Key::Go, "Prompt cache", "#settings/prompt-cache-dir", ""}};
        problems(JsonObject()("text", w.text)("keys", to_json(keys)));
    }
    JsonObject o;
    o("cards", all)("others", s_->others)("ram", JsonObject()("total", host_total_now())("free", host_available_now()));
    if (s_->processor.name.empty()) o("cpu", nullptr);
    else o("cpu", JsonObject()("name", s_->processor.name)("cores", s_->processor.cores));
    o("disks", disks)("changed", changed)("problems", problems)("recommended", best)("tested", s_->tested > 0.0 ? std::optional(s_->tested) : std::nullopt);
    if (const std::optional<Shared::Test>& t = s_->test) {
        double left = t->steps.empty() ? kAbout : 0.0;
        for (size_t i = t->at; i < t->steps.size(); ++i) left += t->steps[i].seconds;
        o("testing", JsonObject()("left", std::max(1, static_cast<int>(std::ceil(left))))("step", t->at < t->steps.size() ? t->steps[t->at].text : std::string()));
    } else {
        o("testing", nullptr);
    }
    board_.put("hardware", o.str());
}

// ---------------------------------------------------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------------------------------------------------

void HardwareModule::test(Asked& a) {
    const int busy = requests ? requests() : 0;
    std::vector<std::string> all = {"--check-computer"};
    if (words) {
        const std::vector<std::string> more = words();
        all.insert(all.end(), more.begin(), more.end());
    }
    std::string err;
    bool over = false, begun = false, runs = false;
    std::unique_ptr<Helper> none;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        over = s_->over, runs = s_->test.has_value();
        if (!over && !runs && busy == 0) {
            Shared::Test t;
            t.number = ++s_->tests;
            t.helper = std::make_unique<Helper>([this](const std::string& line) { heard(line); }, [this, n = t.number](int) { ended(n, true); });
            begun = t.helper->start(program_, all, err);
            if (begun) t.too_long = timers_.after(patience_, [this, s = s_, n = t.number] {
                { const std::lock_guard<std::mutex> l(s->mu); if (s->over) return; }
                ended(n, false);
            });
            if (begun) s_->test = std::move(t);
            else none = std::move(t.helper);
        }
    }
    if (over) return a.refuse(503, "ending", "The server is ending.");
    if (busy != 0 && !runs) return a.refuse(409, "busy", busy < 0 ? "A model is being loaded." : busy == 1 ? "1 request is running." : std::to_string(busy) + " requests are running.", {}, JsonObject()("running", std::max(busy, 0)));
    if (!runs && !begun) return a.refuse(500, "cannot_start", err.empty() ? "The test could not be started." : err);
    touched();
    a.reply(JsonObject()("state", "testing"), 202);
}

void HardwareModule::heard(const std::string& line) {
    Json j;
    std::string err;
    if (line.empty() || line[0] != '{' || !json_parse(line, j, err)) return;
    std::string path;                                         // of the drive that was measured
    double read = 0.0;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (s_->over || !s_->test) return;
        Shared::Test& t = *s_->test;
        if (const Json* steps = j.get("steps"))
            for (const Json& x : steps->a) t.steps.push_back({text_of(x, "id"), text_of(x, "text"), number_of(x, "seconds")});
        if (const std::string id = text_of(j, "begins"); !id.empty())
            for (size_t i = 0; i < t.steps.size(); ++i)
                if (t.steps[i].id == id) t.at = i;
        const std::string done = text_of(j, "done"), word = text_of(j, "word");
        if (done == "computer")
            if (const Json* list = j.get("cards"))
                for (const Json& c : list->a) t.cards[static_cast<int>(number_of(c, "index"))] = text_of(c, "bus") + " " + text_of(c, "name");
        if (done.compare(0, 5, "card:") == 0) {
            const auto card = t.cards.find(static_cast<int>(number_of(j, "index")));
            if (card != t.cards.end() && number_of(j, "to_card") > 0.0) t.links[card->second] = {number_of(j, "to_card"), number_of(j, "from_card")};
            if (!word.empty()) t.words.push_back({word, "card", ""});
        }
        if (done.compare(0, 6, "drive:") == 0) {
            const std::string drive = text_of(j, "drive");
            path = text_of(j, "folder"), read = number_of(j, "read");
            if (read > 0.0) t.reads[drive] = {read, wall_now()};
            std::string about = "models";
            if (const Json* uses = j.get("for"))
                for (const char* use : {"prompt_cache", "models", "ple"})
                    for (const Json& u : uses->a)
                        if (u.s == use) about = use;
            if (!word.empty()) t.words.push_back({word, about, drive});
        }
        if (j.get("end")) t.whole = true;
    }
    if (read > 0.0 && drive_measured) drive_measured(path, read);
    touched();
}

void HardwareModule::ended(uint64_t number, bool in_time) {
    std::shared_ptr<Helper> helper;
    bool whole = false;
    {
        const std::lock_guard<std::mutex> lock(s_->mu);
        if (s_->over || !s_->test || s_->test->number != number) return;
        Shared::Test& t = *s_->test;
        whole = t.whole;
        if (whole) {
            s_->tested = wall_now();
            for (const auto& [card, v] : t.links) s_->links[card] = v;
            for (const auto& [drive, v] : t.reads) s_->reads[drive] = v;
            s_->words = t.words;
            save();
        }
        timers_.cancel(t.too_long);
        helper = std::move(t.helper);
        s_->test.reset();
    }
    if (!whole) notes_.tell("hardware", in_time ? "The hardware test was not finished." : "The hardware test was stopped: something did not answer.", kPlace, {}, true);
    timers_.after(0.0, [helper = std::move(helper)]() mutable { helper.reset(); });                         // not here: this may be its own thread
    touched();
}

std::vector<Route> HardwareModule::routes() {
    return {{"POST", "/v1/hardware/test", Right::Manage, [this](Asked& a) { test(a); }},
            {"POST", "/v1/hardware/test/cancel", Right::Manage, [this](Asked& a) {
                std::unique_ptr<Helper> helper;
                {
                    const std::lock_guard<std::mutex> lock(s_->mu);
                    if (s_->test) timers_.cancel(s_->test->too_long), helper = std::move(s_->test->helper);
                    s_->test.reset();
                }
                helper.reset();
                touched();
                a.reply("{}");
            }}};
}

}  // namespace bfuzed
