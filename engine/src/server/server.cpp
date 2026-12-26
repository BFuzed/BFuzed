#include "server/server.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>

#include "memory/memory_now.hpp"
#include "platform/browser.hpp"
#include "platform/computer.hpp"
#include "platform/network.hpp"
#include "product.hpp"
#include "serve/api.hpp"
#include "serve/api_json.hpp"
#include "serve/prefix_store.hpp"
#include "serve/shutdown_signal.hpp"
#include "server/access.hpp"
#include "server/awake_module.hpp"
#include "server/backup_module.hpp"
#include "server/benchmark_module.hpp"
#include "server/board.hpp"
#include "server/cards_module.hpp"
#include "server/clients.hpp"
#include "server/doors.hpp"
#include "server/downloads_module.hpp"
#include "server/facts.hpp"
#include "server/first_start.hpp"
#include "server/glance.hpp"
#include "server/hardware_module.hpp"
#include "server/keeper.hpp"
#include "server/level_book.hpp"
#include "server/library_line.hpp"
#include "server/library_module.hpp"
#include "server/life.hpp"
#include "server/log_topic.hpp"
#include "server/logs_module.hpp"
#include "server/logs_read.hpp"
#include "server/model_names.hpp"
#include "server/notes.hpp"
#include "server/page_original.hpp"
#include "server/pages.hpp"
#include "server/presence.hpp"
#include "server/remembered.hpp"
#include "server/remove_module.hpp"
#include "server/reports_module.hpp"
#include "server/routes.hpp"
#include "server/samples.hpp"
#include "server/settings_module.hpp"
#include "server/start_again.hpp"
#include "server/statistics_module.hpp"
#include "server/statistics.hpp"
#include "server/streams.hpp"
#include "server/studio_module.hpp"
#include "server/timers.hpp"
#include "server/updates_module.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/folders.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#include "platform/session_end.hpp"
#else
#include <unistd.h>
#endif

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

constexpr size_t kConnections = 512;
constexpr double kWriteAfter = 300.0;                         // seconds from a request to its place on the drive

// What the command line and its --config file say about who may come in; the rest is kept by Access itself.
bool access_options(const config::EngineConfig& c, const std::vector<std::string>& words, AccessOptions& o, std::string& err) {
    o.file = folders::user_data("access.json");
    o.key = c.server.api_key;
    if (!access_from_words(words, o, err)) return false;
    if (o.host.empty() && c.server.host != config::ServerConfig().host) o.host = c.server.host;
    if (o.websites.empty()) o.websites = c.server.cors_origins;
    o.behind_proxy = o.behind_proxy || c.server.image_remote_only;
    return true;
}

std::string edition() {
#ifdef _WIN32
    std::error_code ec;
    return fs::exists(fs::path(reinterpret_cast<const char8_t*>(folders::root().c_str())) / "BFuzed Studio.exe", ec) ? "studio" : "windows";
#else
    return "linux";
#endif
}

const char* home_word() {
    switch (folders::home_is()) {
        case folders::HomeIs::Beside: return "beside";
        case folders::HomeIs::Asked: return "asked";
        case folders::HomeIs::OwnSystem: return "own_system";
        case folders::HomeIs::OwnNoRight: return "own_no_right";
    }
    return "beside";
}

long long own_process() {
#ifdef _WIN32
    return static_cast<long long>(GetCurrentProcessId());
#else
    return ::getpid();
#endif
}

// What the smallest level needs to run at all: the VRAM, when that is what this computer lacks; else both together.
std::string least_needed(const Picture& p, const Cards& cards) {
    constexpr uint64_t kGb = 1ull << 30;
    uint64_t total = 0, least = 0, together = 0;
    for (const Card& c : cards.cards) total += c.supported ? c.total : 0;
    for (const ModelInfo& m : p.models)
        for (const LevelInfo& l : m.levels) {
            if (!m.runs) continue;
            const uint64_t all = l.weights.dense + l.weights.experts + l.weights.ram;
            if (all && (!together || all < together)) together = all;
            for (uint64_t gb = 1; gb <= 64 && (!least || gb * kGb < least); ++gb) {
                Room r;
                r.cards = {{"", gb * kGb, gb * kGb}};
                r.ram = r.ram_total = 1024 * kGb;
                if (fit(l.weights, r).runs()) least = gb * kGb;
            }
        }
    if (!least) return {};
    return least > total ? std::to_string(least / kGb) + " GB of VRAM" : std::to_string((together + 5 * kGb) / kGb) + " GB of VRAM and RAM together";
}

// Why the port cannot be had, in pieces: the program that has it, its folder, an address that was typed stand apart, because the copy of the log that a user may hand on leaves them out.
struct Pieces { std::string head, name, tail; };
Pieces pieces_of(const PortLook& why, const std::string& host) {
    const std::string folder = why.holder ? why.holder->path.substr(0, why.holder->path.find_last_of("/\\")) : "", program = why.holder ? why.holder->program : "";
    for (const std::string& x : {folder, program, host})
        if (const size_t at = x.empty() ? std::string::npos : why.text.find(x); at != std::string::npos) return {why.text.substr(0, at), x, why.text.substr(at + x.size())};
    return {why.text, "", ""};
}

// Somebody sits at the terminal and the port is taken: another one? Never one that nobody has agreed to, because the programs that use the server would not find it there.
bool ask_for_a_port(Doors& doors, PortLook& why) {
    for (;;) {
        const std::optional<int> next = doors.next_free(why.port);
        const Pieces no = pieces_of(why, doors.host());
        if (next) console::say("%s%s%s Use %d instead? [Y/n or a number] ", console::ours(no.head), no.name.c_str(), console::ours(no.tail), *next);
        else console::say("%s%s%s Which one instead? [a number, or n] ", console::ours(no.head), no.name.c_str(), console::ours(no.tail));
        std::string line;
        if (!console::read_line(line)) return false;
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.pop_back();
        const int port = line.empty() || line == "y" || line == "Y" ? next.value_or(0) : std::atoi(line.c_str());
        if (port <= 0) return false;
        if (doors.move(port, doors.host(), why)) return true;
    }
}

}  // namespace

int run_server(const config::EngineConfig& c, const std::vector<std::string>& line, const config::ConfigFile& file) {
    std::vector<std::string> words = file.shared;             // the command line wins: it comes behind
    words.insert(words.end(), line.begin(), line.end());
    console::speak_as_server();
    console::hold_others(true);
    install_shutdown_handlers();
    const double started = wall_now();
    const std::string user_data = folders::user_data("");

    Timers timers;
    RunningServer me;
    me.pid = static_cast<uint32_t>(own_process()), me.started = started, me.version = kProductVersion, me.host = c.server.host;
    Presence presence(timers, user_data, me, c.server.owner);
    if (RunningServer other; !presence.take(other)) {         // a second start opens the first one
        const std::string address = "http://127.0.0.1:" + std::to_string(other.port ? other.port : other.page_port);
        console::say("%s is running already: %s\n", kProductName, address.c_str());
        if (c.server.open) open_in_browser(address);
        return kEnded;
    }
    if (UpdatesModule::another_version()) return kStartAgain;
    Board board(timers);
    Facts facts(board);
    LogTopic log(board);

    // The parts, in the order in which they start; they stop the other way round.
    std::vector<std::unique_ptr<Module>> modules;
    const struct Rest { Timers& t; ~Rest() { t.stop(); } } rest{timers};                                    // whichever way this ends: nothing happens later any more when the parts go
    const auto add = [&]<class M>(std::unique_ptr<M> m) -> M& {
        M& one = *m;
        modules.push_back(std::move(m));
        return one;
    };
    Notes& notes = add(std::make_unique<Notes>(board));
    AccessOptions access_opt;
    if (std::string err; !access_options(c, words, access_opt, err)) return console::problem("%s\n", console::reason(err)), kWrongWords;
    Access& access = add(std::make_unique<Access>(access_opt, board, facts, notes));                        // decides about every request, so it is there before the doors open
    Routes routes(access);

    ServerOptions so;
    so.max_body = std::numeric_limits<size_t>::max();         // (what is taken is said below, as the settings have it at that moment)
    HttpServer http(routes, so);
    http.most_connections = kConnections;

    Remembered& remembered = add(std::make_unique<Remembered>(board, timers, folders::user_data("page.json")));
    SettingsModule& settings = add(std::make_unique<SettingsModule>(board, timers, notes, SettingsModule::Options{user_data, line, std::string_view(edition()) == "studio", folders::engine_program(), file}));
    http.most_body = [&routes, &settings](const HttpRequest& head) { return std::min(routes.most_body(head), static_cast<size_t>(settings.values().number("max-payload-mib", config::Qwen, 64)) << 20); };
    LogsModule& logs = add(std::make_unique<LogsModule>(board, timers, settings.values().chosen("logs-dir", config::Qwen).empty() ? folders::user_data("logs") : settings.values().chosen("logs-dir", config::Qwen)));
    logs.custom = [&settings] { return settings.custom(); };
    StatisticsModule& statistics = add(std::make_unique<StatisticsModule>(timers, folders::user_data("statistics")));
    AwakeModule& awake = add(std::make_unique<AwakeModule>(facts));
    const auto kept = [&settings, &logs, &statistics, &awake] {                                                // what these three have to do, the user says
        const config::UserSettings& v = settings.values();
        LogsModule::Rules files;
        files.keep = v.on("keep-log");
        logs.set_rules(files);
        statistics.statistics().set_on(v.on("statistics"));
        awake.awake().set_rules({v.on("awake-downloads"), v.on("awake-replies"), v.on("awake-battery")});
    };
    kept();
    settings.on_change(kept);
    StudioModule& studio = add(std::make_unique<StudioModule>(board, std::string_view(edition()) == "studio"));
    studio.settings = [&settings] { return settings.values().studio_values(); };
    settings.on_change([&studio] { studio.touched(); });
    std::error_code ec;
    const std::string docs = folders::part("docs"), own_docs = folders::part("docs/user");                  // in the source the documents for users lie one deeper
    std::string licenses = folders::part("");
    if (c.server.web) add(std::make_unique<Pages>(folders::part("web"), fs::is_directory(fs::path(reinterpret_cast<const char8_t*>(own_docs.c_str())), ec) ? own_docs : docs, licenses));
    logs.of_the_page = [](const std::string& file) {          // (built from the source there is only the one copy)
        std::error_code none;
        const auto path = [](const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())); };
        const fs::path first = path(folders::part("original/web"));
        return fs::is_regular_file((fs::is_directory(first, none) ? first : path(folders::part("web"))) / path(file), none);
    };
    if (c.server.web) add(std::make_unique<OriginalPage>(folders::part("web"), folders::part("original/web"), folders::user_data("edited"), kProductVersion));
    const https::Sources sources = https::sources();
    DownloadsModule& downloads = add(std::make_unique<DownloadsModule>(board, notes, timers, DownloadsModule::Options{folders::user_data("downloads"), sources, std::string(kProductName) + "/" + kProductVersion}));
    UpdatesModule& updates = add(std::make_unique<UpdatesModule>(board, notes, timers, downloads.all(), sources));
    CardsModule& cards = add(std::make_unique<CardsModule>(board, timers, folders::engine_program()));
    LibraryModule::Options library_opt;
    library_opt.catalog = packaged_catalog();
    std::vector<std::string> other_words = words;
    if (std::string err; !take_files(other_words, library_opt.catalog, library_opt.named, err)) return console::problem("A file named on the command line cannot be used. %s\n", err.c_str()), kWrongWords;
    LibraryModule& library = add(std::make_unique<LibraryModule>(board, timers, notes, library_opt));
    downloads.library = &library.library();
    downloads.awake = [&awake](bool on) { awake.awake().downloads(on); };
    downloads.stays_awake = [&awake] { return awake.awake().state().holding; };
    library.on_change([&downloads] { downloads.library_changed(); });
    library.used = [&downloads](const std::string& path) { return downloads.all().wants(path) ? LibraryOptions::Use::Download : LibraryOptions::Use::Free; };
    cards.models_folder = [&library] { return library.library().models_folder(); };
    cards.on_change([&library] { library.touched(); });
    library.room = [&cards]() -> std::optional<Room> {        // what a model would find: free, and what the engine that runs would give back
        Room r;
        const Cards now = cards.now(10.0);
        for (const Card& k : now.cards)
            if (k.supported) r.cards.push_back({k.name, k.free() + cards.ours(k.bus), k.total}), r.lock = r.lock ? r.lock : k.ram;
        r.ram = host_available_now() + cards.ours(""), r.ram_total = host_total_now();
        return r;
    };
    LevelBook& levels = add(std::make_unique<LevelBook>(library, timers, folders::user_data("levels.json")));
    levels.settings = [&settings](const std::string& family, Levels::Start& s) { settings.add_to(family, s); };
    levels.begins = [&settings](const std::string& id) { settings.engine_starts(id); };
    levels.is_preset = [&settings](const std::string& name) { return settings.values().has_preset(name); };
    levels.presets = [&settings] { return settings.values().preset_names(); };
    settings.name_it = [&levels](const std::string& id, std::vector<std::string>& words) { levels.name_it(id, words); };
    settings.levels = [&levels] { return levels.all(); };
    settings.cards = [&cards]() -> std::optional<std::vector<config::Facts::Gpu>> {
        const Cards now = cards.now(3.0);
        if (now.at == 0.0) return {};
        std::vector<config::Facts::Gpu> all;
        for (const Card& k : now.cards) all.push_back({k.name, k.supported ? gpu_series(k.name) : 0, static_cast<double>(k.total) / 1073741824.0, static_cast<double>(k.free() + cards.ours(k.bus)) / 1073741824.0});
        return all;
    };
    cards.on_change([&settings] { settings.touched(); });
    settings.files = [&library](const std::string& id) {
        const size_t cut = id.find('/');
        const EngineFiles f = library.library().engine_files(id.substr(0, cut), cut == std::string::npos ? std::string() : id.substr(cut + 1));
        return f.why ? std::vector<std::string>() : f.words;
    };
    settings.holder = [&cards]() -> std::optional<std::pair<std::string, double>> {
        const Cards now = cards.now(5.0);
        return now.holders.empty() ? std::nullopt : std::optional(std::pair(now.holders[0].name, static_cast<double>(now.holders[0].bytes) / 1073741824.0));
    };
    settings.level_id = [&levels](const std::string& name) { const std::optional<Level> l = levels.named(name); return l ? l->id : std::string(); };
    settings.id_of = [&levels](const std::string& name) { return levels.id_of(name); };
    settings.has_battery = [&awake] { return awake.awake().state().battery.has_value(); };
    settings.last = [&levels] { const std::optional<Level> l = levels.usual(); return l ? l->id : std::string(); };
    settings.load_seconds = [&levels](const std::string& id) { return levels.usual_seconds(id); };
    settings.draft_model = [&library](const std::string& family) {
        const std::shared_ptr<const Picture> p = library.library().picture();
        const ModelInfo* const m = p->model(family);
        return m && std::any_of(m->levels.begin(), m->levels.end(), [](const LevelInfo& l) { const FileInfo* const f = l.file("drafter"); return f && f->state == FileState::Here; });
    };
    Glance& glance = add(std::make_unique<Glance>(board, timers, notes, levels));
    glance.remembered = [&remembered, &settings](const std::string& key) {                                   // the look may be set without a page, too: then the setting says it
        const std::string set = key == "theme" ? settings.values().chosen(key, config::Qwen) : std::string();
        return set.empty() ? remembered.text(key) : set;
    };
    glance.is_on = [&settings](const std::string& key) { return settings.values().on(key); };
    glance.studio = [&settings] { return settings.values().studio_values(); };
    settings.on_change([&glance] { glance.touched(); });      // Studio hears of its settings at once, also while no page shows them
    levels.on_its_way = [&downloads] {
        Levels::Coming c;
        for (const DownloadStatus& d : downloads.all().status()) {
            const bool held = d.state == DownloadState::Paused, over = d.state == DownloadState::Failed;
            if ((held || over) && c.text.empty()) {           // it does not go on by itself; one that does is worth more
                c.text = "The download of " + d.title + (held ? " is paused at " + std::to_string(d.bytes ? 100 * d.done / d.bytes : 0) + " %." : " has stopped.");
                c.seconds = -1;
            }
            if (d.state != DownloadState::Running && d.state != DownloadState::Checking && d.state != DownloadState::Waiting) continue;
            c.text = d.title + " is being downloaded: " + json_text(static_cast<double>(d.done) / 1e9, 1) + " of " + json_text(static_cast<double>(d.bytes) / 1e9, 1) + " GB.";
            c.seconds = 0;
            if (!d.left) break;
            c.seconds = static_cast<int>(*d.left) + 10;
            const int minutes = (c.seconds + 59) / 60;
            c.text += " Try again in " + (minutes == 1 ? std::string("a minute.") : std::to_string(minutes) + " minutes.");
            break;
        }
        return c;
    };
    Keeper::Options keeper_opt;
    keeper_opt.interrupted = [&glance](const std::string& level) { glance.interrupted(level); };
    BackupOptions kept_in;
    kept_in.dir = folders::user_data("backups");
    kept_in.program = kProductVersion, kept_in.system = system_name(), kept_in.computer = computer_name();
    kept_in.models = [&levels] {
        std::vector<std::string> all;
        for (const Level& l : levels.all())
            if (l.ready) all.push_back(l.id);
        return all;
    };
    BackupModule& backup = add(std::make_unique<BackupModule>(kept_in, std::vector<std::string>{"settings", "studio"}));
    for (BackupPart* p : settings.backup()) backup.backup().add(*p);
    for (BackupPart* p : {&library.library().backup(), &access.backup_rules(), &access.backup_secrets(), &statistics.backup()}) backup.backup().add(*p);
    updates.use(backup.backup());
    keeper_opt.help = [&settings](const Level& level, const std::string& message) { return settings.help(level.id, message); };
    keeper_opt.vram = [&cards](const std::vector<std::string>& buses) {
        uint64_t sum = 0;
        if (const std::optional<Cards> all = cards.all())
            for (const Card& k : all->cards)
                if (std::any_of(buses.begin(), buses.end(), [&](const std::string& bus) { return same_bus(bus, k.bus); })) sum += k.total;
        return sum;
    };
    keeper_opt.program = folders::engine_program();
    keeper_opt.state = folders::user_data("state.json");
    downloads.look_first = [&library](const std::string& model, const std::string& role, bool load_after) { return library.look_first(model, role, load_after); };
    library.repair = [&downloads](const std::string& model, const std::string& role, bool load_after) { downloads.repair(model, role, load_after); };
    std::function<void(const std::string& file)> engine_error;                                                       // set further down, where the requests are
    keeper_opt.fault = [&logs, &statistics, &glance, &library, &engine_error](const Level& level, bool loading, const std::string& message) {
        if (loading) statistics.statistics().load_failed(level.id);
        if (loading && message.find("is damaged") != std::string::npos) library.suspect(level.id);
        const std::string file = logs.fault(level.title(), loading, message);
        if (!loading) glance.error_file(file), engine_error(file);
        return file;
    };
    Keeper& keeper = add(std::make_unique<Keeper>(levels, board, timers, keeper_opt));
    cards.on_look([&keeper, &library, &settings, &cards, told = uint64_t{0}](const Cards& now) mutable {
        uint64_t all = 0, room = now.cards.empty() ? 0 : 1;
        for (const Card& k : now.cards)
            if (k.supported) all += k.free(), room += k.free() + cards.ours(k.bus);
        keeper.free_vram(all);
        if (std::max(room, told) - std::min(room, told) > (256u << 20)) told = room, library.touched(), settings.touched();     // what has room has changed, and what Auto comes to: not when it is only our own model that has come or gone
    });
    const auto rules = [&settings, named = library_opt.named.model] {                                       // --model wins for this run
        Keeper::Rules r = settings.rules();
        if (!named.empty()) r.at_start = named;
        return r;
    };
    // What the first request finds, said once behind the address, as soon as the folders were looked through.
    const auto listening = std::make_shared<std::atomic<int>>(0);                                           // 0: not yet, 1: it does, 2: said
    const auto what_is_here = [&levels, &keeper, &board, rules, listening] {
        if (*listening != 1 || !levels.looked()) return;
        const struct Clock { ~Clock() { if (!shutdown_requested()) console::set_clock(true); } } from_now_on;                          // (these first lines are about the start, the others about a moment)
        const auto typed = [](const Level& l) { return l.api.empty() ? l.title() : l.api; };
        const Keeper::Rules r = rules();
        const std::optional<Level> usual = levels.usual(true);
        const std::string state = keeper.status().state;
        int does = 1;
        if (!listening->compare_exchange_strong(does, 2) || (usual && (!r.at_start.empty() || (state != "none" && state != "unloaded")))) return;                              // (one is on its way)
        if (usual) return r.load_on_request ? console::say("no model loaded: the first request loads %s\n", console::ours(typed(*usual))) : console::say("no model loaded: bfuzed load %s\n", console::ours(typed(*usual)));
        if (const std::vector<Level> all = levels.all(); !all.empty()) return console::say("%s is not complete: bfuzed download %s\n", console::ours(typed(all.front())), console::ours(typed(all.front())));
        std::string offer = "qwen4-35b/BFuzed6.59", err;      // (that this computer is offered another one is known when its cards were looked at)
        Json start;
        if (json_parse(board.get("start"), start, err))
            if (const Json* o = start.get("offer"); o && o->get("level") && o->get("level")->get("id")) offer = o->get("level")->get("id")->s;
        const size_t cut = offer.find('/');
        console::say("no model installed: bfuzed download %s, or open the address\n", console::ours(names::of_level(names::of_model(offer.substr(0, cut), ""), offer.substr(std::min(offer.size(), cut + 1)))));
    };
    library.on_change(what_is_here);
    levels.changed = [&keeper, &settings, &logs] { keeper.levels_changed(), settings.touched(), logs.levels_changed(); };
    logs.level_of = [&levels](const std::string& name) { const std::optional<Level> l = levels.named(name); return l ? l->id : std::string(); };
    levels.was_loaded = [&statistics](const std::string& id, double seconds) { statistics.statistics().loaded(id, seconds); };
    keeper.tell({{}, {}, [&statistics](const EngineEnd&, bool loading) { if (!loading) statistics.statistics().unloaded(); }});
    keeper.tell({{}, [&cards, &settings, &glance](const Json& report) { cards.engine_says(report), settings.engine_says(report), glance.engine_says(report); }, [&cards, &settings, &glance](const EngineEnd& e, bool loading) { cards.engine_gone(), settings.engine_ended(), glance.engine_gone(e, loading); }});
    keeper.tell({{}, {}, {}, [&awake, &cards, &library, &downloads, &settings, &glance, before = std::string()](const Keeper::Status& now) mutable {
        const bool loads = now.state == "loading";
        const std::string level = now.model ? now.model->id : "";
        awake.awake().replies(now.running + now.queued > 0);
        cards.working(loads || now.running > 0);
        if (loads) cards.engine_comes();
        else if (!now.loaded && now.state != "unloading") cards.no_engine();
        if (std::exchange(before, now.state) != now.state) cards.look();
        library.engine(loads || now.loaded || now.state == "unloading" ? level : "", loads);                // the files of its level are in use; while it reads them nothing else is read or written beside it
        downloads.engine(level, loads, now.loaded);
        if (loads && now.model) settings.engine_starts(level);
        else if (now.state == "failed" || now.state == "unloaded" || now.state == "none" || now.state == "paused") settings.engine_ended();
        glance.look();
    }});
    library.unload = [&keeper](Asked& a) {                     // for a file of the loaded model that is to be deleted
        const std::string when = a.text("when");
        const Keeper::Result r = keeper.unload(when == "now" ? When::Now : when == "idle" ? When::Idle : When::Ask, {Who::You, ""});
        if (r.is == Keeper::Result::Busy) a.refuse(409, "busy", r.running == 1 ? "1 request is running." : std::to_string(r.running) + " requests are running.", {}, JsonObject()("running", r.running)("clients", r.clients));
        else if (r.is == Keeper::Result::Refused) a.refuse(503, r.code, r.message);
        return r.is != Keeper::Result::Busy && r.is != Keeper::Result::Refused;
    };
    settings.engine_pid = [&keeper] { return keeper.status().pid; };                                                 // what it holds is free for the next one
    settings.engine = [&keeper](const std::string& path, const std::string& json) { Engine::Reply r; return keeper.ask_engine(path, json, 5000, r) && r.status == 200; };
    settings.on_change([&levels, &keeper, &settings, &rules] {
        levels.settings_changed();
        keeper.set_rules(rules());
        if (const std::string id = settings.running(); !id.empty()) keeper.changed(id, settings.waiting());
    });
    keeper.settings = [&settings](Asked& a, const std::string& id) { return settings.with_load(a, id); };
    keeper.set_rules(rules());
    const auto fetching = [&downloads, &settings] {
        downloads.all().set_files(static_cast<int>(settings.values().number("downloads-at-once", config::Qwen, 3)));
        downloads.all().set_limit(static_cast<uint64_t>(settings.values().number("downloads-speed") * 1e6));
    };
    fetching();
    settings.on_change(fetching);
    downloads.keep_limit = [&settings](uint64_t bytes) { return settings.set("downloads-speed", bytes ? config::json_of(static_cast<double>(bytes) / 1e6) : Json()); };
    downloads.load = [&keeper](const std::string& level) { keeper.load(level, When::Idle, {Who::Download, ""}); };
    ClientsBook::Around around;
    around.shown = [&statistics](const std::string& client) { return statistics.statistics().shown(client); };
    around.today = [&statistics] { return statistics.statistics().today(); };
    around.finished = [&statistics](const FinishedRequest& r) { statistics.statistics().add(r); };
    around.by = [&settings](const std::string& family, const std::string& key) {
        const std::string by = settings.values().by(config::family_of(family), key);
        return std::pair(by, by == "preset" ? settings.values().preset(config::family_of(family)) : std::string());
    };
    around.by_preset = [&settings](const std::string& family, const std::string& preset, const std::string& key) {
        std::string name;
        const std::string by = settings.values().by_with(config::family_of(family), preset, key, name);
        return std::pair(by, by == "preset" ? name : std::string());
    };
    around.fault = [&logs, &levels](const std::string& model, const std::string& message) {
        const std::optional<Level> l = levels.find(model);
        return logs.request_failed(l ? l->title() : std::string(), message);
    };
    around.allow_website = [&access](const std::string& website) { return access.with_website(website); };
    Clients& clients = add(std::make_unique<Clients>(keeper, levels, board, timers, folders::user_data("requests.json"), kWriteAfter, around));
    clients.preset = [&settings](const std::string& family, const std::string& preset, std::vector<std::string>& words) { return settings.values().words_with(config::family_of(family), preset, words); };
    clients.forget_on_drive = [&settings] {
        const std::string own = settings.values().chosen("prompt-cache-dir", config::Qwen);
        return PrefixStore::forget_folder(own.empty() ? folders::user_data("cache/prompts") : own, "");
    };
    const auto front_rules = [&clients, &settings] {
        const Keeper::Rules r = settings.rules();
        const config::UserSettings& v = settings.values();
        clients.set_rules({static_cast<size_t>(v.number("queue-max", config::Qwen, 64)), v.text("unknown-models") == "refuse", r.load_on_request, r.may_change, v.on("metrics")});
        clients.book().keep(v.on("statistics"));
    };
    front_rules();
    settings.on_change(front_rules);
    statistics.on_renamed([&clients] { clients.book().renamed(); });
    keeper.tell({[&clients](const Level& level, Engine& engine, double) { clients.engine_ready(level, engine); }, [&clients](const Json& report) { clients.engine_says(report); },
                 [&clients](const EngineEnd&, bool) { clients.engine_gone(); }});
    engine_error = [&clients](const std::string& file) { clients.book().engine_error(file); };
    logs.running = [&clients] { return clients.running(); };
    routes.fault = [&logs](const std::string& message) { return fault::offered(logs.failed("Server error", message)); };
    updates.updates().hooks.fault = [&logs](const std::string& message, const std::string& detail) { return fault::offered(logs.failed("Update failed", message, detail)); };
    downloads.fault = [&logs](const std::string& title, const std::string& message, const std::string& detail, const std::string& model) { return fault::offered(logs.failed(title, message, detail, model)); };
    glance.weights_failed = [&logs, &keeper](const std::string& message) {
        const Keeper::Status now = keeper.status();
        return fault::offered(logs.failed("Damaged weights in memory", message, {}, now.model ? now.model->title() : std::string()));
    };
    BenchmarkModule& benchmark = add(std::make_unique<BenchmarkModule>(board, notes, folders::user_data("benchmark.json")));
    benchmark.engine = [&keeper] { const Keeper::Status s = keeper.status(); return BenchmarkModule::Engine{s.model, s.loaded, s.running + s.queued}; };
    for (const Route& r : clients.routes())
        if (r.path == "/v1/chat/completions") benchmark.chat = r.f;
    benchmark.clients = [&clients] {
        std::vector<std::string> all;
        for (const std::string& what : clients.running())     // "Open WebUI: generating, 812 tokens"
            if (const std::string who = what.substr(0, what.find(": ")); std::find(all.begin(), all.end(), who) == all.end()) all.push_back(who);
        return all;
    };
    benchmark.cancel_all = [&clients, &keeper] {
        Engine::Reply r;
        clients.book().cancel_waiting();
        keeper.ask_engine("/v1/requests/cancel", "{\"all\":true}", 5000, r);
    };
    benchmark.others = [&cards, &keeper]() -> std::optional<double> {
        for (int tries = 0; tries < 4; ++tries) {
            cards.now(0.0);                                   // (the load is that since the look before)
            bool ours = false;                                // a request has its turn between two of the benchmark's
            for (int i = 0; i < 25; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20)), ours = ours || keeper.status().running > 0;
            double most = 0.0;
            const Cards now = cards.now(0.0);
            for (const Card& k : now.cards)
                if (cards.held(k.bus) > 0) most = std::max(most, k.load.value_or(0.0));
            if (!ours) return most;
        }
        return std::nullopt;
    };
    const auto speed = [&benchmark, &statistics](const std::string& level) {                                 // the newest benchmark, else how fast replies usually are
        const double v = benchmark.speed(level);
        return v > 0.0 ? v : statistics.statistics().speed(level);
    };
    glance.speed = speed;
    updates.catalog().computer.speed = [speed](const std::string& level) { const double v = speed(level); return v > 0.0 ? std::optional(v) : std::nullopt; };
    benchmark.measured = [&updates] { updates.touched(); };
    keeper.tell({[&benchmark](const Level& level, Engine&, double seconds) { benchmark.loaded(level.id, seconds); }, [&benchmark](const Json& report) { benchmark.engine_says(report); }, {}});
    HardwareModule& hardware = add(std::make_unique<HardwareModule>(board, notes, timers, folders::engine_program(), folders::user_data("hardware.json")));
    const auto prompt_cache = [&settings] {
        const std::string own = settings.values().chosen("prompt-cache-dir", config::Qwen);
        return own.empty() ? folders::user_data("cache/prompts") : own;
    };
    const auto model_files = [&library](const std::string& role) {                                           // those that are here, each once; role: of these, empty: of all
        std::map<std::string, uint64_t> all;
        const std::shared_ptr<const Picture> p = library.library().picture();
        for (const ModelInfo& m : p->models)
            for (const LevelInfo& l : m.levels)
                for (const FileInfo& f : l.files)
                    if (!f.path.empty() && f.state == FileState::Here && (role.empty() || f.role == role)) all[f.path] = f.bytes;
        return all;
    };
    hardware.cards = [&cards] { return cards.all(); };
    hardware.in_use = [&cards](const std::string& bus) { return cards.held(bus) > 0; };
    hardware.gpus = [&settings] { return settings.values().chosen("gpu", config::Qwen); };
    hardware.places = [&library, prompt_cache, model_files] {
        std::vector<HardwareModule::Place> all;
        const std::shared_ptr<const Picture> p = library.library().picture();
        for (const FolderInfo& f : p->folders) all.push_back({f.path, "models", f.models ? "Models folder" : f.path});
        for (const auto& [path, bytes] : model_files("ple")) all.push_back({path, "ple", "PLE"});
        all.push_back({prompt_cache(), "prompt_cache", "Prompt cache"});
        return all;
    };
    hardware.recommended = [&library] {
        std::vector<HardwareModule::Best> all;
        const std::shared_ptr<const Picture> p = library.library().picture();
        for (const ModelInfo& m : p->models)
            if (const std::string level = library.advice(m.id).best; !level.empty()) all.push_back({m.id, m.title, level});
        return all;
    };
    hardware.words = [&library, prompt_cache, model_files] {
        std::vector<std::string> all = {"--models-dir", library.library().models_folder(), "--prompt-cache-dir", prompt_cache()};
        if (const auto ple = model_files("ple"); !ple.empty()) all.insert(all.end(), {"--ple", ple.begin()->first});
        return all;
    };
    hardware.requests = [&keeper] { const Keeper::Status s = keeper.status(); return s.state == "loading" ? -1 : s.running + s.queued; };
    hardware.drive_measured = [&library](const std::string& path, double speed) { library.library().drive_speed(path, speed); };
    cards.on_change([&hardware] { hardware.touched(); });
    settings.on_change([&hardware] { hardware.touched(); });
    board.on_change({"engine", "library"}, [&hardware, &board] { if (board.wanted("hardware")) hardware.touched(); });
    ReportsModule::Options reports_opt;
    reports_opt.file = folders::user_data("reports.json"), reports_opt.folder = folders::user_data("reports");
    double later_days = 0.0;
    reports_opt.now = [later_days] { return wall_now() + later_days; };
    ReportsModule& reports = add(std::make_unique<ReportsModule>(board, timers, reports_opt));
    const auto report_facts = [&cards, &hardware, &library, &levels, &board] {
        ReportFacts f;
        f.edition = edition() == "studio" ? "windows-studio" : edition();
        if (const std::optional<Cards> all = cards.all())
            for (const Card& k : all->cards)
                if (k.supported) f.cards.push_back({k.name, k.total, all->driver, k.link});
        f.drive = hardware.drive_speed(library.library().models_folder());
        f.logs = runlog::folder();
        f.level_of = [&levels](const std::string& name) { const std::optional<Level> l = levels.named(name); return l ? l->id : std::string(); };
        f.set = [&board](const std::string& family) { return not_auto(board.get("settings:" + family)); };
        return f;
    };
    reports.choice = [&settings] { return settings.values().text("reports"); };
    reports.choose = [&settings](const std::string& c) { return settings.set("reports", config::json_of(c)); };
    reports.may_ask = [&levels, &settings] { return levels.ever() && settings.values().chosen("reports", config::Qwen) != "off"; };                                      // who has written "off" has answered
    reports.errors = [&logs, later_days] {
        std::vector<Reports::Error> all;
        for (const runlog::File& f : logs.errors()) all.push_back({f.name, begun(f.name.substr(std::min(f.name.find('_') + 1, f.name.size()))) + later_days});
        return all;
    };
    const auto running_level = std::make_shared<std::string>();
    reports.fault = [report_facts](const ReportsModule::Head& h, const std::string& error) { return make_fault(h.number, h.day, error, report_facts()); };
    reports.log = [report_facts, &statistics](const ReportsModule::Head& h) {
        std::vector<std::string> ran;
        for (const ReportLevel& l : statistics.statistics().report(h.day).levels) ran.push_back(l.level);
        return make_log(h.number, h.day, ran, report_facts());
    };
    reports.summary = [report_facts, &statistics](const ReportsModule::Head& h) { return make_summary(h.number, h.day, statistics.statistics().report(h.day), report_facts()); };
    // How a level runs: what its engine says when it is ready, with the settings that are not Auto.
    keeper.tell({[ready = running_level](const Level& level, Engine&, double) { *ready = level.id; },
                 [ready = running_level, &statistics, &board](const Json& says) {
                     if (!says.get("loaded")) return;
                     Statistics::Setup s = Statistics::setup_of(says);
                     const std::string family = ready->substr(0, ready->find('/'));
                     s.settings = report_settings(config::family_of(std::string_view(family)), not_auto(board.get("settings:" + family)));
                     statistics.statistics().runs(*ready, s);
                 }, {}, {}});
    reports.example = [report_facts, &keeper, &levels](const ReportsModule::Head& h, ReportKind kind) {
        if (kind != ReportKind::Fault) return std::string();
        const Keeper::Status now = keeper.status();
        const std::optional<Level> level = now.model ? now.model : levels.usual();
        const bool other = now.state == "loading" || now.state == "unloading";
        return make_example(h.number, h.day, level ? level->id : "", other ? now.state : now.running ? "working" : "ready", report_facts());
    };
    levels.was_loaded = [first = levels.was_loaded, &reports](const std::string& id, double seconds) { first(id, seconds), reports.loaded(); };
    reports.good = [](const std::string& text, std::string& why) { return is_report(text, why); };
    reports.told = [&logs] { logs.reports_changed(); };
    logs.report = [&reports](const std::string& error) { return reports.sent(error); };
    logs.written = [&reports] { reports.error_written(); };
    settings.on_change([&reports] { reports.chosen(); });
    const auto offers = [&settings, by_studio = c.server.owner != 0] {                                       // behind an error in the terminal: how it is sent, unless that happens by itself, or Studio shows it
        fault::offer_with(by_studio || settings.values().text("reports") != "off" ? std::string() : report_command());
    };
    offers();
    settings.on_change(offers);
    keeper.tell({[&reports](const Level&, Engine&, double) { reports.chosen(), reports.ready(); },                               // (the first level was loaded: from now on he may be asked)
                 {}, {}, [&reports](const Keeper::Status& now) { reports.working(now.state == "loading" || now.running + now.queued > 0); }});
    backup.backup().add(reports.backup());
    routes.turned_away = [&clients](const HttpRequest& req, const Caller& who, const Denied& why) { clients.turned_away(req, who, why); };
    http.speaks_https = [&access, &clients](const HttpRequest& req) {
        Denied why;
        why.status = 400, why.reason = "https", why.message = "Something speaks https here. The address begins with http.";
        clients.turned_away(req, access.who(req, Right::Use), why);
    };
    add(std::make_unique<FirstStart>(board, cards, [&levels] { return levels.ever(); }, [&levels] { const std::optional<Level> l = levels.usual(); return l ? l->id : std::string(); },
                                     [&library, &cards] { return least_needed(*library.library().picture(), cards.now(1e9)); }));
    Life& life = add(std::make_unique<Life>(board, facts, keeper, folders::user_data("again.json")));
    updates.use(downloads), updates.use(library), updates.use(settings), updates.use(life);
    Doors::Options doors_opt;
    doors_opt.user_data = user_data;
    doors_opt.host = access.host();
    doors_opt.file = folders::user_data("port.json");
    if (c.server.port_given) {
        std::vector<std::string> named = config::values_given(line, "--port");
        std::erase_if(named, [](const std::string& v) { return v.size() == 4 && std::tolower(static_cast<unsigned char>(v[0])) == 'a'; });                       // auto
        doors_opt.given = Doors::Given{c.server.port, named.empty(), named.empty() ? "" : named.back()};
        doors_opt.port = c.server.port;
    }
    if (life.port_before()) doors_opt.port = life.port_before();
    doors_opt.own_door = c.server.owner != 0;
    Doors& doors = add(std::make_unique<Doors>(http, board, facts, notes, doors_opt));
    backup.backup().add(doors.backup());
    life.port = [&doors] { return doors.port(); };
    clients.address = [&doors] { return doors.address(); };
    RemoveModule& removal = add(std::make_unique<RemoveModule>(timers, folders::home(), edition() == "studio" ? folders::root() + "/BFuzed Studio.exe" : std::string()));
    removal.models = [model_files] {
        std::vector<RemoveModule::Model> all;
        for (const auto& [path, bytes] : model_files("")) all.push_back({path, bytes});
        return all;
    };
    removal.no_autostart = [&settings] { settings.set("autostart", Json()); };
    removal.has_rule = [&doors] { const std::optional<Firewall> f = look_at_firewall(doors.port()); return f && !f->rule.empty(); };
    removal.end = [&life] { life.end(Life::End::Stop, When::Now); };
    access.use(doors);
    doors.known = [&presence](int port, const std::string& host, int own_port) { presence.tell(port, host, own_port); };
    doors.moved = [&access] { access.moved(); };
    add(std::make_unique<Streams>(board, [&access](const Asked& a) { return "\"now\":" + json_text(wall_now()) + "," + access.own(a.who); }, sha256_of(folders::part("package.json")).substr(0, 16)));

    for (const std::unique_ptr<Module>& m : modules) routes.add(m->routes());
    routes.add(presence.routes());
    const JsonObject open = JsonObject()("name", kProductName)("version", kProductVersion)("run", board.run())("started", started)("edition", edition())("system", system_name())("computer", computer_name());
    JsonObject all = open;
    all("home", folders::home())("home_is", home_word());
    facts.set("program", all, open);
    facts.set("ending", JsonObject()("ending", nullptr));

    Samples samples(board);
    if (samples) routes.otherwise = [&samples](Asked& a) { return samples.answer(a); };
    for (const std::unique_ptr<Module>& m : modules) m->start();
    samples.fill();

#ifdef _WIN32
    SessionEnd session([] { request_shutdown(); }, "Saving conversations");
#endif
    PortLook why;
    bool listens = doors.open(why);
    int chosen = doors_opt.given && !doors_opt.given->by_file && !life.port_before() ? doors_opt.given->port : 0;        // at the terminal. (A restart has the words of the start before it: nobody has chosen anything)
    if (!listens && c.server.port_auto)
        if (const std::optional<int> next = doors.next_free(why.port)) listens = doors.move(*next, doors.host(), why);
    const bool asked = !listens && !c.server.owner && !c.server.open && console::interactive();
    if (asked && ask_for_a_port(doors, why)) listens = true, chosen = doors.port();
    if (!listens && !doors.own_port() && !(c.server.open && doors.open_own())) {
        const std::optional<int> next = doors.next_free(why.port);
        const Pieces no = pieces_of(why, doors.host());
        if (!asked) {                                         // (who was asked knows it)
            const console::Together one_piece;
            console::problem("%s%s%s\n", console::ours(no.head), no.name.c_str(), console::ours(no.tail));
            if (next) console::hint("try: --port " + std::to_string(*next));
        }
        for (auto m = modules.rbegin(); m != modules.rend(); ++m) (*m)->stop();
        timers.stop();
        http.stop();
        return kPortTaken;
    }
    const bool refused = listens && why.state == PortState::Unsafe;                                         // by browsers: it is used, as somebody has said so, and not kept
    const bool another = !refused && doors.keep_chosen(chosen);
    access.moved();                                          // the port is known now
    if (c.server.owner) {                                     // for the program that has started it
        JsonObject o;
        o("listening", doors.port())("door", "http://127.0.0.1:" + std::to_string(doors.own_port()) + "/")("cookie", "bfuzed-door=" + access.door_token());
        if (!listens) o("error", "port_taken")("port", why.port)("free", doors.next_free(why.port))("by", why.holder ? Raw{JsonObject()("pid", why.holder->pid)("name", why.holder->program).str()} : Raw{"null"});
        std::printf("%s\n", o.str().c_str());
        std::fflush(stdout);
    }
    const bool somebody = console::interactive();
    console::always("%s %s listening on %s%s\n", kProductName, kProductVersion, doors.address().c_str(), !somebody ? "" : own_console() ? " (close this window to stop)" : " (Ctrl+C to stop)");
    if (another && doors.port() != kDefaultPort) console::say("port %d saved for the next starts (--port default: %d)\n", doors.port(), kDefaultPort);
    if (refused) console::warn("browsers refuse port %d; the API works, the interface does not\n", doors.port());
    if (const std::string how = way_in(doors.port()); !how.empty()) console::say("from another computer: %s\n", how.c_str());
    else if (c.server.open && !open_in_browser(doors.address())) console::say("open this address in a browser\n");
    for (const std::string& more : access.said_at_the_start()) console::say("%s\n", console::reason(more));
    tell_first_process();
    updates.listens();
    life.listens();
    *listening = 1;
    what_is_here();
    if (!rules().at_start.empty()) console::set_clock(true);
    else timers.after(3.0, [] { if (!shutdown_requested()) console::set_clock(true); });                                               // (a drive that has to wake up first)
    console::hold_others(false);

    wait_for_shutdown();

    console::set_clock(false);
    {
        const Keeper::Status last = keeper.status();
        std::string how = life.code() == kStartAgain ? "restarting" : "stopping";
        if (last.running) how += ", " + std::to_string(last.running) + (last.running == 1 ? " request" : " requests") + " cut off";
        if (last.loaded) how += ", saving conversations";
        const bool keys = somebody && shutdown_asked();
        if (keys) console::over_the_keys();
        console::say("%s%s\n", console::ours(how), keys ? " (Ctrl+C again: stop now)" : "");
    }
    board.let_go([](const Board::Reading&) { return true; }, {life.why(), 0}, 2.0);
    for (auto m = modules.rbegin(); m != modules.rend(); ++m) (*m)->stop();
    http.stop();
    timers.stop();
#ifdef _WIN32
    session.done();
#endif
    if (life.code() == kStartAgain) updates.change();
    else console::say("stopped\n");
    shutdown_finished();
    return life.code();
}

}  // namespace bfuzed
