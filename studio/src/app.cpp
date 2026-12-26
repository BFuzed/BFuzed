#include "app.hpp"

#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <wtsapi32.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <utility>

#include "names.hpp"
#include "product.hpp"
#include "startup.hpp"
#include "util/folders.hpp"

namespace bfuzed::studio {
namespace {
constexpr UINT kShell = WM_APP + 50;                          // the shell's word that a program fills a screen, or no longer
constexpr UINT kViewStays_ms = 60 * 1000, kViewStaysMinimised_ms = 10 * 60 * 1000;
constexpr int kStarts = 3;
constexpr DWORD kStartAgain = 75;                             // the exit code of a server that wants to be started anew

double now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// The sentence of an answer that says no.
std::string message_of(const Link::Answer& a) {
    Json j;
    std::string err;
    if (a.status == 0) return "The server does not answer.";
    const std::string plain = "The server refused it (" + std::to_string(a.status) + ").";
    if (!grammar::JsonReader::parse(a.body, j, err)) return plain;
    const std::string m = text_at(at(&j, "error"), "message");
    return m.empty() ? plain : m;
}

void copy_text(HWND w, const std::wstring& s) {
    if (!OpenClipboard(w)) return;
    EmptyClipboard();
    const size_t bytes = (s.size() + 1) * sizeof(wchar_t);
    if (const HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, bytes)) {
        memcpy(GlobalLock(g), s.c_str(), bytes);
        GlobalUnlock(g);
        if (!SetClipboardData(CF_UNICODETEXT, g)) GlobalFree(g);
    }
    CloseClipboard();
}

void open_folder(const std::string& path) { ShellExecuteW(nullptr, L"open", widen(path).c_str(), nullptr, nullptr, SW_SHOWNORMAL); }

std::string number_or_null(const std::optional<uint64_t>& v) { return v ? std::to_string(*v) : "null"; }
std::string quote_or_null(const std::string& s) { return s.empty() ? "null" : Json::quote(s); }

}  // namespace

App::App(HINSTANCE inst, Started how) : inst_(inst), how_(std::move(how)), places_(folders::user_data("cache/windows.json")), options_(read_options(folders::user_data("studio.json"))) {}
App::~App() = default;

int App::run() {
    WNDCLASSEXW c{};
    c.cbSize = sizeof(c);
    c.lpfnWndProc = hear;
    c.hInstance = inst_;
    c.lpszClassName = kHostClass;
    RegisterClassExW(&c);
    taskbar_made_ = RegisterWindowMessageW(L"TaskbarCreated");
    // its title is the folder: a second start from the same folder finds it by that. (Never shown; one for messages only would not hear that Explorer is new, nor that the session ends.)
    host_ = CreateWindowExW(WS_EX_TOOLWINDOW, kHostClass, widen(folders::home()).c_str(), WS_POPUP, 0, 0, 0, 0, nullptr, nullptr, inst_, this);
    if (how_.alone) ReleaseMutex(how_.alone.get()), how_.alone.reset();
    if (!host_) return 1;
    for (const UINT m : {taskbar_made_, static_cast<UINT>(WM_COPYDATA)}) ChangeWindowMessageFilterEx(host_, m, MSGFLT_ALLOW, nullptr);           // also when this one runs with more rights than they who speak
    link_ = std::make_unique<Link>(host_);
    tray_ = std::make_unique<Tray>(host_);
    menu_ = std::make_unique<Menu>(inst_);
    menu_->chosen = [this](const Item& i) { i.press ? i.press() : act(i); };
    menu_->closed = [this] {
        listen();
        SetTimer(host_, kNothingSeen, 2000, nullptr);
    };
    notices_ = std::make_unique<Notices>(host_, *tray_);
    shortcut_ = std::make_unique<Shortcut>(host_);
    games_ = std::make_unique<Games>(host_);
    games_->started = [this](const Games::Program& p) { on_game(p); };
    games_->over = [this](const std::vector<Games::Program>& ran) { on_games_over(ran); };
    games_->heavy = [this](const Games::Program& p) { on_heavy(p); };
    games_->in_front = [this](bool game) {                    // while it fills the screen Windows shows no notification: it waits until the user sees something else
        KillTimer(host_, kTellGame);
        if (!game && paused_by_us_) SetTimer(host_, kTellGame, 3000, nullptr);
    };
    for (const auto& [id, p] : places_.programs) games_->remember({id, p.name, p.path, p.kind == "added" ? Games::Program::Added : p.kind == "heavy" ? Games::Program::Heavy : Games::Program::Game, false, {}, p.last});
    places_.changed = [this] { SetTimer(host_, kWriteSoon, 2000, nullptr); };
    server_ = std::make_unique<Server>(host_);
    server_->ready = [this](const Server::Door& d) { on_ready(d); };
    server_->ended = [this](const Server::End& e) { on_ended(e); };
    report_ = std::make_unique<Report>(host_);
    report_->asks = [this](const std::string& text) { sending_.is = Sending::Asks, sending_.text = text, open_view(); };
    report_->done = [this](bool sent, const std::string& why) { sending_.is = sent ? Sending::Sent : Sending::Failed, sending_.why = why, open_view(); };
    window_ = std::make_unique<Window>(inst_, places_);
    window_->closed = [this] { on_window_closed(); };
    window_->to_mini = [this] { set("mini", "true"), show_mini(true); };
    window_->seen = [this](bool yes) {
        KillTimer(host_, kViewSleeps);
        if (yes) open_view();
        else SetTimer(host_, kViewSleeps, kViewStaysMinimised_ms, nullptr);
    };
    mini_ = std::make_unique<Mini>(inst_, places_);
    mini_->opens = [this](const std::string& place) { open(place); };
    mini_->presses = [this](Act a, const std::string& with) {
        GetCursorPos(&menu_at_);                              // a question that follows opens there
        act({.act = a, .with = with});
    };
    mini_->menu = [this](POINT p) { open_menu(p, nullptr, true); };
    mini_->switches_theme = [this] { switch_theme(); };
    mini_->sets = [this](const std::string& key, const std::string& value) { set(key, value); };
    mini_->seen = [this](bool) { listen(), show_in_mini(); };

    WTSRegisterSessionNotification(host_, NOTIFY_FOR_THIS_SESSION);
    RegisterApplicationRestart(L"--tray", RESTART_NO_PATCH | RESTART_NO_REBOOT);                       // after a crash; the server waits half a minute for us
    theme();
    glance_.state = State::Starting;
    changed();
    apply_options();
    if (!how_.with_windows) mend_startup();
    begin_server();
    if (how_.with_windows) how_.show = options_.autostart_show == "window" ? Started::Window : options_.autostart_show == "mini" ? Started::Mini : Started::Tray;
    if (how_.show == Started::Window) open(how_.at);
    if (how_.show == Started::Mini && !options_.mini) set("mini", "true");
    if (options_.mini && (how_.show != Started::Window || options_.mini_beside_window)) show_mini(true);
    if (how_.with_windows) signed_in_at_ = GetTickCount64(), SetTimer(host_, kLoadAtRest, 20000, nullptr);
    if (how_.after)                                           // the version before this one waits until it hears that we are here
        if (const Handle e(OpenEventW(EVENT_MODIFY_STATE, FALSE, (L"Local\\BFuzed.Studio.Here." + std::to_wstring(how_.after)).c_str())); e) SetEvent(e.get());

    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        if (window_ && window_->handle() && window_->panel().is_shown() && IsDialogMessageW(window_->panel().window(), &m)) continue;
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    return static_cast<int>(m.wParam);
}

LRESULT CALLBACK App::hear(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_NCCREATE) {
        auto* const me = static_cast<App*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
        me->host_ = h;
        SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(me));
    }
    App* const me = reinterpret_cast<App*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    return me && me->link_ ? me->on(m, w, l) : DefWindowProcW(h, m, w, l);
}

LRESULT App::on(UINT m, WPARAM w, LPARAM l) {
    if (m == taskbar_made_ && m) return tray_->again(), 0;
    switch (m) {
        case kSocket: link_->on_socket(static_cast<SOCKET>(w), l); return 0;
        case kPipe: server_->on_pipe(); return 0;
        case kServerGone: server_->on_gone(w); return 0;
        case kReport: report_->on_word(w, l); return 0;
        case kGameGone: games_->on_gone(w); return 0;
        case Notices::kPressed: notices_->on_later(w, l); return 0;
        case WM_HOTKEY: on_shortcut(); return 0;
        case kTray: {
            const RECT icon = tray_->place();
            switch (LOWORD(l)) {
                case NIN_SELECT:
                case NIN_KEYSELECT:
                    if (options_.click_opens_mini) act({.act = Act::Mini, .with = mini_->is_open() ? "off" : "on"});
                    else open("");
                    break;
                case WM_CONTEXTMENU: open_menu({GET_X_LPARAM(w), GET_Y_LPARAM(w)}, IsRectEmpty(&icon) ? nullptr : &icon, false); break;
                case NIN_BALLOONUSERCLICK: notices_->on_balloon(); break;
                case WM_MOUSEMOVE:                            // its tip says how fast and how full, as long as somebody looks
                    SetTimer(host_, kTipOver, 3000, nullptr);
                    if (!std::exchange(tip_, true)) listen();
                    break;
                default: break;
            }
            return 0;
        }
        case WM_TIMER:
            KillTimer(host_, w);                              // each is for one time
            on_timer(w);
            return 0;
        case kShell:
            if (w == ABN_FULLSCREENAPP && mini_->is_open()) mini_->full_screen(l != 0, MonitorFromWindow(GetForegroundWindow(), MONITOR_DEFAULTTONEAREST));
            return 0;
        case WM_WTSSESSION_CHANGE:
            if (w == WTS_SESSION_LOCK || w == WTS_SESSION_UNLOCK) mini_->locked(w == WTS_SESSION_LOCK);
            return 0;
        case WM_SETTINGCHANGE:
            if (l && !wcscmp(reinterpret_cast<const wchar_t*>(l), L"ImmersiveColorSet")) theme(), tray_->again();
            if (w == SPI_SETWORKAREA) mini_->screens_changed();                                       // the taskbar has moved
            break;
        case WM_DPICHANGED:
        case WM_DISPLAYCHANGE:
            mini_->screens_changed();
            tray_->again();
            break;
        case WM_COPYDATA: {                                   // somebody has started this program again: he wants to see it
            const auto& d = *reinterpret_cast<const COPYDATASTRUCT*>(l);
            if (d.dwData == 1) open(d.cbData ? std::string(static_cast<const char*>(d.lpData), d.cbData) : "");
            if (d.dwData == 2) set("mini", "true"), show_mini(true);
            return TRUE;
        }
        case WM_CLOSE: return quit("now"), 0;                 // from outside (taskkill, a script): in order, and nothing is asked
        case WM_QUERYENDSESSION:
            if (server_->runs() && server_->ours()) ShutdownBlockReasonCreate(host_, L"Saving conversations");
            return TRUE;
        case WM_ENDSESSION:
            if (w) end_of_session();
            else ShutdownBlockReasonDestroy(host_);
            return 0;
        case WM_DESTROY:
            WTSUnRegisterSessionNotification(host_);
            games_->watch(false);
            notices_->clear();
            menu_->close();
            window_->destroy();
            if (mini_->is_open()) show_mini(false);
            tray_->leave();
            places_.write();
            PostQuitMessage(0);
            return 0;
        default: break;
    }
    return DefWindowProcW(host_, m, w, l);
}

void App::on_timer(UINT_PTR which) {
    switch (which) {
        case kCallTooLong: link_->on_too_long(); break;
        case kTrayAgain: tray_->again(); break;
        case kServerAgain:
            if (!server_->runs()) begin_server();
            break;
        case kListenAgain:
            if (!server_->runs()) break;
            around_.leaves.clear();
            around_.server = true;
            listen();
            break;
        case kViewSleeps:
            if (!window_->is_open()) window_->destroy();
            else if (window_->is_minimised()) window_->view().close();
            places_.write();
            break;
        case kPanelSays:                                      // it takes longer than usual: now with words
            if (window_->handle() && !window_->view().is_shown() && window_->panel().is_shown() && glance_.state != State::Ended) window_->panel().show({.state = State::Unloaded, .title = "Starting"}, window_->theme());
            break;
        case kGameLook: games_->on_look(); break;
        case kGameOver: games_->on_over(); break;
        case kForce: server_->end_by_force(); break;
        case kLoadAtRest: load_at_rest(); break;
        case kNothingSeen:                                    // fonts and drawing tools are only kept while something of ours is to be seen
            if (!menu_->is_open() && !mini_->is_open() && !window_->draws()) draw::kit().let_go();
            break;
        case kTellGame: tell_game(""); break;
        case kWriteSoon: places_.write(); break;
        case kRests: show_in_mini(); break;
        case kTipOver:
            tip_ = false;
            listen();
            break;
        default: break;
    }
}

// Signing in is over when the processor has come to rest, or after a minute and a half. A game that runs already goes first.
void App::load_at_rest() {
    if (options_.autostart_load == "nothing") return;
    FILETIME idle{}, kernel{}, user{};
    GetSystemTimes(&idle, &kernel, &user);
    const auto n = [](const FILETIME& t) { return static_cast<ULONGLONG>(t.dwHighDateTime) << 32 | t.dwLowDateTime; };
    const ULONGLONG all = n(kernel) + n(user), busy = all - n(idle);
    const bool rests = all_before_ && all > all_before_ && (busy - busy_before_) * 10 < (all - all_before_) * 3;
    busy_before_ = busy;
    all_before_ = all;
    if (games_->running() || !connected_ || (!rests && GetTickCount64() - signed_in_at_ < 90000)) SetTimer(host_, kLoadAtRest, 5000, nullptr);
    else if (glance_.state == State::Unloaded) call("/v1/load", options_.autostart_load == "last" ? "{\"wait\":false}" : "{\"wait\":false,\"model\":" + Json::quote(options_.autostart_load) + "}");
}

// ---------------------------------------------------------------------------------------------------------------- the server

std::wstring App::program() const { return how_.server.empty() ? widen(folders::root()) + L"\\bfuzed.exe" : how_.server; }

void App::begin_server() {
    KillTimer(host_, kServerAgain);
    report_->drop();
    sending_ = {};
    around_.trouble.clear();
    around_.server = false;
    glance_ = {};
    glance_.state = State::Starting;
    if (server_->find(folders::user_data(""))) return changed();
    std::string err;
    if (!server_->start(program(), how_.server_words, err)) {
        glance_.state = State::Ended;
        around_.trouble = err;
        last_words_.clear();
        around_.stopped = false;
    }
    changed();
    open_view();
}

void App::on_ready(const Server::Door& d) {
    door_ = d;
    around_.server = true;
    around_.ours = server_->ours();
    around_.trouble.clear();
    around_.leaves.clear();
    link_->to(d.port, d.cookie);
    if (d.orphan || (how_.after && d.owner == how_.after))    // the Studio before this one has gone, or goes when it hears of us: the server is ours from now on
        link_->post("/v1/server/owner", "{\"pid\":" + std::to_string(GetCurrentProcessId()) + "}", [this](const Link::Answer& a) {
            if (!a.good()) return;
            server_->take_over();
            around_.ours = true;
            changed();
        });
    topics_.clear();
    listen();
    open_view();
}

void App::on_ended(const Server::End& e) {
    connected_ = false;
    topics_.clear();
    link_->stop_listening();
    around_.server = false;
    if (!figures_.cards.empty()) last_known_ = figures_, last_known_at_ = static_cast<double>(std::time(nullptr));
    figures_ = {};
    glance_ = {};
    if (leaving_) return leave();
    if (e.code == kStartAgain) {                              // "Restart"; or a new version, which may run already and is found then
        const std::string leaves = around_.leaves;
        begin_server();
        around_.leaves = leaves;
        return;
    }
    around_.leaves.clear();
    if (e.lived > 600) starts_ = 0;
    around_.stopped = e.code == 0 || !e.ours;                 // somebody has stopped it, in a browser or in a terminal: then it stays so
    const bool refuses = e.never_ready && (e.code == 1 || e.code == 2);                               // it has said why it does not start, and would say it again
    if (!around_.stopped && !refuses && ++starts_ < kStarts) {
        glance_.state = State::Starting;
        changed();
        SetTimer(host_, kServerAgain, starts_ == 1 ? 200 : 5000, nullptr);
        return;
    }
    glance_.state = State::Ended;
    around_.trouble = around_.stopped ? "The server was stopped." : refuses ? "The server does not start." : "The server stopped three times in a row.";
    last_words_ = around_.stopped ? "" : e.last;
    if (!around_.stopped) sending_.error = error_within(e.lived + 30);
    changed();
    if (window_->is_open()) window_->view().close();          // no page can be served now: these words are our own
    open_view();
    if (!around_.stopped && !window_->in_front()) notices_->show("server", "BFuzed has stopped", around_.trouble + (last_words_.empty() ? "" : " " + last_words_), {"Start again", "Show"}, false, [this](int key) { key == 0 ? (starts_ = 0, begin_server()) : open(""); });
}

void App::listen() {
    if (!around_.server || !around_.leaves.empty() || !link_->port()) return;
    std::string topics = "server,glance";
    const bool menu = menu_->is_open() || tip_, mini = mini_->is_seen();
    if (menu || mini) topics += ",work,memory,readings,engine";
    if (mini && mini_->form() != MiniForm::Small) topics += ",pulse";
    if (mini && mini_->form() == MiniForm::Large) topics += ",recent,clients";
    if (mini && glance_.downloads.count) topics += ",downloads";
    if (topics == topics_) return;
    topics_ = topics;
    if (!menu && !mini) figures_ = {};
    link_->listen("/v1/events?topics=" + topics, [this](const std::string& name, const std::string& data) { on_event(name, data); }, [this] { on_lost(); });
}

void App::on_lost() {
    topics_.clear();
    connected_ = false;
    if (!around_.leaves.empty() && around_.server) {
        around_.server = false;
        glance_.state = State::Updating;
        changed();
    }
    if (leaving_ || !server_->runs()) return;                 // when its process has ended that is told apart
    SetTimer(host_, kListenAgain, around_.leaves.empty() ? 500 : 120000, nullptr);                    // it has said goodbye: then its end tells when to go on
}

void App::on_event(const std::string& name, const std::string& data) {
    Json j;
    std::string err;
    if (!grammar::JsonReader::parse(data, j, err)) return;
    if (name == "bye") {                                      // it ends soon, and comes again: until then its silence is no trouble
        const std::string why = text_at(&j, "why");
        around_.leaves = why == "update" ? "BFuzed is being updated." : why == "restart" ? "BFuzed starts again." : "";
        return;
    }
    if (name == "hello") {
        const bool first = !connected_;
        connected_ = true;
        around_.leaves.clear();
        around_.server = true;
        if (!first) return;
        status_.clear();
        say_status();
        say_settings();
        say_theme();
        if (games_->running() && options_.on_game == "pause" && !paused_by_us_) on_game({"", games_->name(), ""});
        return;
    }
    if (name == "pulse") {
        figures_.pulse(j);
        return show_in_mini(true);
    }
    const Json* const all = at(&j, "all");
    if (!all) return;
    if (name == "glance") {
        glance_ = read_glance(*all);
        if (glance_.theme == chosen_theme_) chosen_theme_.clear();
        if (chosen_theme_.empty() && places_.theme != glance_.theme) places_.theme = glance_.theme, places_.keep();                       // for the next start, before the server can say it
        if (const Json* const mine = at(all, "studio"); mine && unsaid_.empty()) {                    // (else it does not know yet what was changed here)
            options_.take(*mine);
            apply_options();
        }
        return changed();
    }
    if (name == "server") {
        program_address_ = text_at(all, "address");
        const std::string version = text_at(all, "version"), before = std::exchange(server_version_, version);
        if (!before.empty() && version != before && version != kProductVersion && server_->ours()) hand_over();                         // (only when it has changed while we ran: to be started again would not make us another one)
        return;
    }
    if (name == "work") figures_.work(*all);
    if (name == "memory") figures_.memory(*all);
    if (name == "readings") figures_.readings(*all);
    if (name == "engine") figures_.engine(*all);
    if (name == "recent") figures_.ended(*all);
    if (name == "clients") figures_.clients(*all);
    if (name == "downloads") figures_.downloads(*all);
    if (menu_->is_open() && !asking_) menu_->refresh(menu_items(glance_, options_, around_), menu_head(glance_, figures_, around_));
    if (tip_) tray_->show(glance_.state, tip_of(glance_, figures_, around_));
    show_in_mini();
}

// An update has put new programs in place, and the server is one of them already: the new Studio takes over, and this one goes when it hears that it is there.
void App::hand_over() {
    const std::wstring self = widen(folders::root()) + L"\\" + kFileName;
    const Handle here(CreateEventW(nullptr, TRUE, FALSE, (L"Local\\BFuzed.Studio.Here." + std::to_wstring(GetCurrentProcessId())).c_str()));
    std::wstring line = L"\"" + self + L"\" --after " + std::to_wstring(GetCurrentProcessId()) + (window_->is_open() ? L" --at \"" + widen(places_.at) + L"\"" : L" --tray");
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    window_->remember();
    places_.write();
    if (!CreateProcessW(self.c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return;
    CloseHandle(pi.hThread);
    const Handle next(pi.hProcess);
    const HANDLE either[] = {here.get(), next.get()};
    if (WaitForMultipleObjects(2, either, FALSE, 20000) != WAIT_OBJECT_0) return;                     // it did not come up: this one stays
    leaving_ = true;
    leave();
}

void App::changed() {
    around_.shortcut = shortcut_->ok() ? shortcut_->words() : "";
    tray_->show(glance_.state, tip_of(glance_, figures_, around_));
    if (menu_->is_open() && !asking_) menu_->refresh(menu_items(glance_, options_, around_), menu_head(glance_, figures_, around_));
    window_->show_progress(glance_.state, glance_.state == State::Loading ? glance_.percent : glance_.downloads.percent, widen(glance_.name.empty() ? "BFuzed" : glance_.model() + ": " + word_of(glance_)));
    show_in_mini();
    if (paused_by_us_ && glance_.state != State::Starting && glance_.state != State::Paused && glance_.change.empty() && was_paused_) {
        paused_by_us_ = false;                                // the user has resumed by hand: that holds for this run of the game
        games_->let_be();
        release_downloads();
    }
    was_paused_ = glance_.state == State::Paused;
    notices();
    theme();
    listen();                                                 // a download that begins or ends changes what the mini window needs to know
}

void App::show_in_mini(bool beat) {
    if (!mini_->is_open()) return;
    Glance g = glance_;
    // A short pause between two requests is no rest: whoever calls a tool asks again within a moment. So long it goes on as "working", here as on the page (web/base/known.js).
    constexpr ULONGLONG kPause_ms = 1500;
    const ULONGLONG now = GetTickCount64();
    if (g.state == State::Working) ran_ = now;
    else if (g.state != State::Ready) ran_ = 0;
    else if (ran_ && now - ran_ < kPause_ms) g.state = State::Working, SetTimer(host_, kRests, static_cast<UINT>(kPause_ms - (now - ran_)) + 20, nullptr);
    const bool gone = !around_.server && last_known_at_ > 0;                                          // then what was known last stays, dim
    if (const MiniForm form = mini_->form(); form != rest_of_) rest_of_ = form, rest_ = {};            // what comes into view begins with the figures of now
    mini_->show(mini_words(g, gone ? last_known_ : figures_, around_, mini_->form(), rest_, gone ? last_known_at_ : 0), beat);
}

void App::call(const std::string& path, const std::string& json, std::function<void(const Link::Answer&)> done) {
    link_->post(path, json, [this, done = std::move(done)](const Link::Answer& a) {
        if (done) return done(a);
        if (!a.good() && !leaving_) refused(a);
    });
}

void App::refused(const Link::Answer& a) {
    notices_->show("refused", "BFuzed", message_of(a), {}, true, [this](int) { open(""); });
}

// At once here; the server's word follows and wins.
void App::set(const std::string& key, const std::string& json_value) {
    const std::string one = "{" + Json::quote(key) + ":" + json_value + "}";
    Json j;
    std::string err;
    if (key.rfind("mini", 0) == 0 && grammar::JsonReader::parse(one, j, err)) {
        const Json& v = *j.get(key);
        if (key == "mini") options_.mini = v.b;
        else if (key == "mini-top") options_.mini_top = v.b;
        else if (key == "mini-size") options_.mini_size = v.s;
        else if (key == "mini-opacity") options_.mini_opacity = static_cast<int>(v.as_int());
        else if (key == "mini-fullscreen") options_.mini_steps_aside = v.b;
        else if (key == "mini-through") options_.mini_through = v.b;
        mini_->options(options_);
    }
    unsaid_[key] = json_value;
    if (connected_) say_settings();
}

void App::say_settings() {
    if (unsaid_.empty()) return;
    std::string all;
    for (const auto& [key, value] : unsaid_) all += (all.empty() ? "" : ",") + Json::quote(key) + ":" + value;
    call("/v1/settings", "{\"set\":{" + all + "}}", [this, said = unsaid_](const Link::Answer& a) {
        if (a.status == 0) return;                            // nobody has heard it: with the next connection
        for (const auto& [key, value] : said)
            if (const auto it = unsaid_.find(key); it != unsaid_.end() && it->second == value) unsaid_.erase(it);
    });
}

void App::decide(const std::string& program, const std::string& what) {
    options_.programs[program] = what;
    games_->rules(options_.programs);
    call("/v1/settings", "{\"set\":{\"programs\":{" + Json::quote(program) + ":" + Json::quote(what) + "}}}", [](const Link::Answer&) {});
}

void App::apply_options() {
    if (shortcut_->words() != words_of(read_combination(options_.shortcut)) || !shortcut_->ok()) shortcut_->set(options_.shortcut);
    games_->rules(options_.programs);
    games_->watch(options_.on_game != "nothing");
    const Startup now = startup_now();
    if (options_.autostart && now.is == Startup::Is::Off) set_startup(true);
    if (!options_.autostart && (now.is == Startup::Is::On || now.is == Startup::Is::Blocked)) set_startup(false);
    if (connected_ && options_.mini != mini_->is_open() && (options_.mini_beside_window || !window_->is_open())) show_mini(options_.mini);
    mini_->options(options_);
    say_status();
}

void App::say_status() {
    if (!connected_) return;
    const Startup s = startup_now();
    const std::string about = s.is == Startup::Is::Blocked ? "Turned off in the Task Manager of Windows, under Startup apps." : s.is == Startup::Is::Other ? "Another BFuzed starts with Windows: " + s.other : "";
    std::string j = std::string("{\"running\":true,\"pid\":") + std::to_string(GetCurrentProcessId()) + ",\"version\":" + Json::quote(kProductVersion) + ",\"autostart\":{\"state\":\"" + (s.is == Startup::Is::On ? "on" : s.is == Startup::Is::Blocked ? "blocked" : "off") + "\",\"text\":" + quote_or_null(about) + "}";
    j += ",\"shortcut\":{\"keys\":" + quote_or_null(shortcut_->words()) + ",\"ok\":" + (shortcut_->ok() ? "true" : "false") + ",\"text\":" + quote_or_null(shortcut_->why()) + ",\"free\":" + quote_or_null(shortcut_->suggestion()) + "},\"programs\":{";
    int order = 0;
    for (const auto& [id, p] : games_->known()) {
        const auto it = options_.programs.find(id);
        const char* const kind = p.kind == Games::Program::Game ? "game" : p.kind == Games::Program::Added ? "added" : "heavy";
        const std::string what = it != options_.programs.end() ? it->second : p.kind == Games::Program::Game ? "pause" : "nothing";
        j += (order ? "," : "") + Json::quote(id) + ":{\"order\":" + std::to_string(order) + ",\"name\":" + Json::quote(p.name) + ",\"kind\":\"" + kind + "\",\"path\":" + Json::quote(p.path) + ",\"last\":" + (p.last > 0 ? std::to_string(static_cast<long long>(p.last)) : "null") +
             ",\"running\":" + (p.running ? "true" : "false") + ",\"vram\":" + number_or_null(p.vram) + ",\"do\":" + Json::quote(what) + ",\"decided\":" + (it != options_.programs.end() ? "true" : "false") + "}";
        ++order;
    }
    j += "}}";
    if (j == status_) return;
    status_ = j;
    call("/v1/studio/status", j, [](const Link::Answer&) {});
}

// ---------------------------------------------------------------------------------------------------------------- what one can do

void App::open(const std::string& place) {
    if (!place.empty()) places_.at = place;
    if (mini_->is_open() && !options_.mini_beside_window) show_mini(false);                           // one at a time; it comes back when the window is closed
    KillTimer(host_, kViewSleeps);
    window_->open(true);
    if (!place.empty() && window_->view().is_shown()) window_->view().go(place);
    open_view();
}

void App::on_window_closed() {
    if (leaving_) return;
    if (options_.close_quits) return quit(nullptr);
    window_->hide();
    if (sending_.is == Sending::Asks) sending_.is = Sending::Rests, report_->drop();                // a question that nobody sees any more is answered with no
    SetTimer(host_, kViewSleeps, paused_by_us_ ? 100 : kViewStays_ms, nullptr);
    if (options_.mini && !mini_->is_open()) show_mini(true);
    if (places_.said.contains("closed")) return;
    places_.said["closed"] = "yes";
    places_.keep();
    notices_->show("closed", "BFuzed keeps running", "It stands in the tray, beside the clock (perhaps behind the arrow). To quit it, right click its icon.", {"Quit now"}, true, [this](int key) { key == 0 ? quit(nullptr) : open(""); });
}

void App::open_view() {
    if (!window_->handle() || !window_->is_open() || window_->is_minimised()) return;
    View& v = window_->view();
    if (!v.said) {
        v.said = [this](const Json& j, const std::vector<std::wstring>& files) { on_page(j, files); };
        v.shown = [this] {
            KillTimer(host_, kPanelSays);
            window_->panel().hide();
            SetTimer(host_, kNothingSeen, 2000, nullptr);
        };
        v.trouble = [this](View::Trouble t) { show_trouble(t); };
        v.no_answer = [this] {                                // the server is being started anew: wait for it
            window_->view().close();
            wait_for_page();
        };
        v.zoomed = [this](double z) { places_.zoom = z, places_.keep(), window_->zoom(z); };
        v.went = [this](const std::string& place) { places_.at = place, places_.keep(); };
        v.look({window_->theme().dark, window_->theme().ground, places_.zoom});
    }
    if (v.is_shown() && (!around_.server || v.is_at(door_.address))) return;                          // (a server that was started anew has another door)
    if (glance_.state == State::Ended) {
        window_->panel().show(without_server(), window_->theme());
        return;
    }
    if (!v.is_open()) wait_for_page();
    if (around_.server) v.open(door_.address, door_.cookie, places_.at, widen(folders::user_data("cache/webview")));
}

Panel::Says App::without_server() {
    if (sending_.is == Sending::Asks)
        return {.state = State::Failed, .title = "Send this report?", .text = "This is all of it, word for word.", .keys = {{"Send", [this] { sending_.is = Sending::Goes, report_->answer(true), open_view(); }},
                {"Not now", [this] { sending_.is = Sending::Rests, report_->drop(), open_view(); }}}, .report = sending_.text};
    const size_t end = around_.trouble.find(". ");            // the first sentence is what one reads, the rest stands below it
    Panel::Says s{.state = around_.stopped ? State::Unloaded : State::Failed, .title = around_.trouble.substr(0, end == std::string::npos ? end : end + 1), .text = end == std::string::npos ? "" : around_.trouble.substr(end + 2), .log = last_words_};
    s.keys = {{around_.stopped ? "Start the server" : "Start again", [this] { starts_ = 0, begin_server(); }}};
    if (!around_.stopped) s.keys.push_back({"Open the logs", [] { open_folder(folders::user_data("logs")); }}), s.keys.push_back({"Open the folder", [] { open_folder(folders::root()); }});
    if (!sending_.error.empty()) {
        const char* const words[] = {"Send", "Send", "", "Sending", "Sent", "Send again"};
        const bool rests = sending_.is == Sending::Begun || sending_.is == Sending::Goes || sending_.is == Sending::Sent;
        s.keys.push_back({words[sending_.is], [this] { send_error(); }, rests, "Send again"});
        s.below = sending_.why;
        s.stay = sending_.is != Sending::Rests;
    }
    return s;
}

// The first time on this computer the text is shown before anything goes; from then on it goes at once.
void App::send_error() {
    const bool known = reports_are_known();
    std::vector<std::wstring> words = {L"--send-report", widen(sending_.error), known ? L"--yes" : L"--ask"};
    for (size_t i = 0; i + 1 < how_.server_words.size(); ++i)
        if (how_.server_words[i] == L"--home") words.insert(words.end(), {how_.server_words[i], how_.server_words[i + 1]});
    sending_.is = known ? Sending::Goes : Sending::Begun;
    sending_.why.clear();
    report_->begin(program(), words);
    open_view();
}

void App::wait_for_page() {
    window_->panel().show({.symbol = false}, window_->theme());                    // the ground, and the keys of the window
    SetTimer(host_, kPanelSays, 1000, nullptr);
}

void App::show_trouble(View::Trouble t) {
    std::vector<Panel::Key> keys;
    std::string title, text;
    const Panel::Key again = {"Try again", [this] { window_->panel().hide(), open_view(); }}, browser = {"Open in browser", [this] { in_browser(); }};
    if (t == View::Trouble::NoRuntime) {
        title = "The WebView2 Runtime of Microsoft is missing.";
        text = "Windows 11 has it, some versions of Windows 10 do not. With it BFuzed opens in this window, without it in your browser.";
        keys = {{"Install it", [] { open_outside(L"https://go.microsoft.com/fwlink/p/?LinkId=2124703"); }}, browser, again};
    } else {
        title = t == View::Trouble::PageCrashes ? "The page stopped several times." : "Windows could not open the page here.";
        text = "BFuzed goes on, and the page works in your browser.";
        keys = {again, browser};
    }
    KillTimer(host_, kPanelSays);
    window_->view().close();
    window_->panel().show({.state = State::Failed, .title = title, .text = text, .keys = std::move(keys)}, window_->theme());
}

void App::in_browser() { open_outside(widen(program_address_.empty() ? door_.address : program_address_)); }

void App::open_menu(POINT p, const RECT* keep_free, bool from_mini) {
    menu_at_ = p;
    asking_ = false;
    around_.from_mini = from_mini;
    menu_->open(menu_items(glance_, options_, around_), menu_head(glance_, figures_, around_), window_->theme(), p, keep_free);
    listen();                                                 // its figures live while it is open
}

// A question in the shape of the menu, where the menu was.
void App::ask(const std::string& why, std::vector<Item> ways) {
    Head h = menu_head(glance_, figures_, around_);
    h.why = widen(why);
    std::vector<Item> m = {{.kind = Item::Head}, {.kind = Item::Line}};
    for (Item& i : ways) m.push_back(std::move(i));
    if (!menu_at_.x && !menu_at_.y) GetCursorPos(&menu_at_);
    menu_->open(std::move(m), std::move(h), window_->theme(), menu_at_, nullptr);
    asking_ = true;
}

void App::show_mini(bool yes) {
    if (yes == mini_->is_open()) return;
    APPBARDATA bar{};
    bar.cbSize = sizeof(bar);
    bar.hWnd = host_;
    bar.uCallbackMessage = kShell;
    if (yes) {
        SHAppBarMessage(ABM_NEW, &bar);                       // it takes no room on the screen: it is only told when a program fills one
        mini_->open(options_, window_->theme());
        show_in_mini();
        if (window_->is_open() && !options_.mini_beside_window) window_->hide(), SetTimer(host_, kViewSleeps, kViewStays_ms, nullptr);
    } else {
        mini_->close();
        SHAppBarMessage(ABM_REMOVE, &bar);
        SetTimer(host_, kNothingSeen, 2000, nullptr);
    }
    listen();
}

void App::ask_or_do(const std::string& path, const std::string& body) {
    call(path, body, [this, path, body](const Link::Answer& a) {
        if (a.good()) return;
        Json j;
        std::string err;
        if (a.status != 409 || !grammar::JsonReader::parse(a.body, j, err) || text_at(at(&j, "error"), "code") != "busy") return refused(a);
        const auto with = [&body](const char* when) { return body.substr(0, body.size() - 1) + (body.size() > 2 ? "," : "") + "\"when\":\"" + when + "\"}"; };
        const int n = static_cast<int>(number_at(&j, "running", glance_.running));
        const std::string what = path.substr(4);              // "/v1/unload"
        ask(busy_text(n, what), {{.text = n == 1 ? L"When it has finished" : L"When they have finished", .weight = Item::Main, .press = [this, path, b = with("idle")] { call(path, b); }},
                                 {.text = n == 1 ? L"Cancel it now" : L"Cancel them now", .press = [this, path, b = with("now")] { call(path, b); }},
                                 {.text = widen(stay_text(what, glance_.name)), .press = [] {}}});
    });
}

void App::act(const Item& i) {
    const char* const on = i.with == "off" ? "false" : "true";
    switch (i.act) {
        case Act::Open: open(i.with); break;
        case Act::Load: call("/v1/load", "{\"wait\":false}"); break;
        case Act::LoadLevel: ask_or_do("/v1/load", "{\"wait\":false,\"model\":" + Json::quote(i.with) + "}"); break;
        case Act::Unload: ask_or_do("/v1/unload", "{\"wait\":false}"); break;
        case Act::Keep: call("/v1/keep", std::string("{\"on\":") + on + "}"); break;
        case Act::StopLoading: call("/v1/load/stop", "{}"); break;
        case Act::Pause: ask_or_do("/v1/pause", i.with.empty() ? "{\"by\":\"you\"}" : "{\"by\":\"you\",\"for\":" + i.with + "}"); break;
        case Act::Resume: call("/v1/resume", "{}"); break;
        case Act::ResumeEmpty: call("/v1/resume", "{\"load\":false}"); break;
        case Act::NeverForThis:
            for (const auto& [id, p] : games_->known())
                if (p.name == glance_.game) {
                    decide(id, "nothing");
                    break;
                }
            paused_by_us_ = false;
            games_->let_be();
            release_downloads();
            call("/v1/resume", "{\"by\":\"game\"}");
            break;
        case Act::ChangeNow: call("/v1/change/now", "{}"); break;
        case Act::CancelChange: call("/v1/change/cancel", "{}"); break;
        case Act::Preset: call("/v1/presets/apply", "{\"name\":" + Json::quote(i.with) + "}"); break;
        case Act::StartServer: starts_ = 0, begin_server(); break;
        case Act::ShowError: open(around_.server ? "#activity/errors" : ""); break;
        case Act::Browser: in_browser(); break;
        case Act::CopyAddress: copy_text(host_, widen(program_address_) + L"/v1"); break;
        case Act::PauseDownloads: call("/v1/downloads/pause", "{}"); break;
        case Act::Mini: set("mini", on), show_mini(i.with != "off"); break;
        case Act::MiniClose: set("mini", "false"), show_mini(false); break;
        case Act::MiniTop: set("mini-top", on); break;
        case Act::MiniSize: set("mini-size", Json::quote(i.with)); break;
        case Act::MiniOpacity: set("mini-opacity", i.with); break;
        case Act::MiniFullScreen: set("mini-fullscreen", on); break;
        case Act::MiniThrough: set("mini-through", on); break;
        case Act::Quit: quit(nullptr); break;
        case Act::None: break;
    }
}

void App::quit(const char* when) {
    if (leaving_) return;
    const bool ours = server_->runs() && server_->ours();
    if (!when && ours && connected_ && glance_.running > 0)
        return ask(requests_text(glance_.running), {{.text = glance_.running == 1 ? L"Quit when it has finished" : L"Quit when they have finished", .weight = Item::Main, .press = [this] { quit("idle"); }}, {.text = L"Quit now", .press = [this] { quit("now"); }}, {.text = L"Keep running", .press = [] {}}});
    if (!when && ours && connected_ && glance_.downloads.count)
        return ask((glance_.downloads.percent ? "The download is at " + std::to_string(std::lround(*glance_.downloads.percent)) + " %." : std::string("A download is running.")) + " It continues at the next start.",
                   {{.text = L"Quit", .weight = Item::Main, .press = [this] { quit("now"); }}, {.text = L"Keep running in the tray", .press = [] {}}});
    leaving_ = true;
    menu_->close();
    window_->destroy();
    if (mini_->is_open()) show_mini(false);
    if (!ours) return leave();
    const bool waits = when && std::string(when) == "idle";
    tray_->show(State::Unloading, waits ? L"BFuzed\nEnds when the requests have finished" : L"BFuzed\nEnding: conversations are kept");
    link_->post("/v1/server/stop", waits ? "{\"when\":\"idle\"}" : "{\"when\":\"now\"}", [this](const Link::Answer& a) {
        if (!a.good() && server_->runs()) SetTimer(host_, kForce, 15000, nullptr);
    });
    if (!waits) SetTimer(host_, kForce, 60000, nullptr);
}

void App::leave() {
    server_->forget();
    DestroyWindow(host_);
}

void App::end_of_session() {
    window_->remember();
    places_.write();
    if (!server_->runs() || !server_->ours()) return;
    leaving_ = true;
    const Handle p(OpenProcess(SYNCHRONIZE, FALSE, server_->process()));
    link_->post("/v1/server/stop", "{\"when\":\"now\"}");
    const ULONGLONG until = GetTickCount64() + 20000;
    const HANDLE h = p.get();
    MSG m;
    while (h && GetTickCount64() < until && MsgWaitForMultipleObjects(1, &h, FALSE, static_cast<DWORD>(until - GetTickCount64()), QS_ALLINPUT) == WAIT_OBJECT_0 + 1)
        while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))    // only the connection goes on meanwhile
            if (m.hwnd == host_ && m.message == kSocket) DispatchMessageW(&m);
    ShutdownBlockReasonDestroy(host_);
}

// ---------------------------------------------------------------------------------------------------------------- the page

void App::on_page(const Json& j, const std::vector<std::wstring>& files) {
    const std::string what = text_at(&j, "do");
    const auto answer = [this, &j](const std::string& more) {
        const Json* const id = at(&j, "id");
        window_->view().tell("{\"id\":" + (id ? id->dump() : std::string("null")) + "," + more + "}");
    };
    if (what == "pick") {
        pick(j);
    } else if (what == "dropped") {
        std::string paths;
        for (const std::wstring& f : files) paths += (paths.empty() ? "" : ",") + Json::quote(narrow(f));
        answer("\"paths\":[" + paths + "]");
    } else if (what == "show") {                              // in Explorer, marked
        PIDLIST_ABSOLUTE item = nullptr;
        if (SUCCEEDED(SHParseDisplayName(widen(text_at(&j, "path")).c_str(), nullptr, &item, 0, nullptr))) {
            SHOpenFolderAndSelectItems(item, 0, nullptr, 0);
            CoTaskMemFree(item);
        }
    } else if (what == "open") {
        open_outside(widen(text_at(&j, "url")));
    } else if (what == "mini") {
        const bool on = yes_at(&j, "on", true);
        set("mini", on ? "true" : "false");
        show_mini(on);
    } else if (what == "keys") {
        shortcut_->hold_off(yes_at(&j, "capture"));
    } else if (what == "drop") {                              // a program out of the list; what was decided about it the page takes back itself
        const std::string id = text_at(&j, "program");
        games_->drop(id);
        places_.programs.erase(id);
        places_.keep();
        say_status();
    } else if (what == "startup") {
        open_startup_settings();
    } else if (what == "programs") {
        std::string all;
        for (const Games::Program& p : games_->open_now()) all += (all.empty() ? "" : ",") + Json::quote(p.path) + ":{\"name\":" + Json::quote(p.name) + ",\"path\":" + Json::quote(p.path) + ",\"vram\":" + number_or_null(p.vram) + "}";
        answer("\"programs\":{" + all + "}");
    } else if (what == "forget") {                            // "Remove BFuzed": the server has done its part, now ours
        forget_all();
        quit("now");
    } else if (what == "quit") {
        const std::string when = text_at(&j, "when");
        GetCursorPos(&menu_at_);                              // a question that follows opens there
        quit(when == "idle" ? "idle" : when == "now" ? "now" : nullptr);
    }
}

void App::pick(const Json& j) {
    const std::string what = text_at(&j, "what");
    std::string paths;
    ComPtr<IFileOpenDialog> d;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&d)))) {
        FILEOPENDIALOGOPTIONS o = 0;
        d->GetOptions(&o);
        d->SetOptions(o | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR | (what == "folder" ? FOS_PICKFOLDERS : FOS_FILEMUSTEXIST) | (what == "files" ? FOS_ALLOWMULTISELECT : 0));
        if (const std::string title = text_at(&j, "title"); !title.empty()) d->SetTitle(widen(title).c_str());
        std::vector<std::pair<std::wstring, std::wstring>> kinds;                                     // [{"name": "Model files", "ends": ["bfuzed"]}]
        if (const Json* const k = at(&j, "kinds"); k && what != "folder")
            for (const Json& x : k->items) {
                std::wstring ends;
                if (const Json* const e = at(&x, "ends"))
                    for (const Json& s : e->items) ends += (ends.empty() ? L"*." : L";*.") + widen(s.s);
                kinds.emplace_back(widen(text_at(&x, "name")), ends.empty() ? L"*.*" : ends);
            }
        std::vector<COMDLG_FILTERSPEC> specs;
        for (const auto& [name, ends] : kinds) specs.push_back({name.c_str(), ends.c_str()});
        if (!specs.empty()) d->SetFileTypes(static_cast<UINT>(specs.size()), specs.data());
        ComPtr<IShellItem> start;
        if (const std::string s = text_at(&j, "start"); !s.empty() && SUCCEEDED(SHCreateItemFromParsingName(widen(s).c_str(), nullptr, IID_PPV_ARGS(&start)))) d->SetFolder(start.Get());
        ComPtr<IShellItemArray> chosen;
        DWORD n = 0;
        if (SUCCEEDED(d->Show(window_->handle())) && SUCCEEDED(d->GetResults(&chosen))) chosen->GetCount(&n);
        for (DWORD i = 0; i < n; ++i) {
            ComPtr<IShellItem> x;
            LPWSTR p = nullptr;
            if (FAILED(chosen->GetItemAt(i, &x)) || FAILED(x->GetDisplayName(SIGDN_FILESYSPATH, &p))) continue;
            paths += (paths.empty() ? "" : ",") + Json::quote(narrow(p));
            CoTaskMemFree(p);
        }
    }
    const Json* const id = at(&j, "id");
    if (window_->handle()) window_->view().tell("{\"id\":" + (id ? id->dump() : std::string("null")) + ",\"paths\":" + (paths.empty() ? "null" : "[" + paths + "]") + "}");
}

// ---------------------------------------------------------------------------------------------------------------- the computer

void App::theme() {
    const bool dark = places_.theme == "system" ? windows_is_dark() : places_.theme != "light";
    const Theme& t = dark ? kDark : kLight;
    if (&t == theme_ && window_->handle() == dressed_) return;
    theme_ = &t;
    dressed_ = window_->handle();
    window_->look(t);
    if (dressed_) window_->view().look({dark, t.ground, places_.zoom});
    mini_->look(t);
}

void App::switch_theme() {
    chosen_theme_ = window_->theme().dark ? "light" : "dark";                                          // what is seen now counts, also when it comes from Windows
    places_.theme = chosen_theme_;
    places_.keep();
    theme();
    say_theme();
}

// Two places, as the page does it: the setting, and what the interface remembers for the first moment of every visit.
void App::say_theme() {
    if (chosen_theme_.empty() || !connected_) return;
    const std::string set = "{\"set\":{\"theme\":" + Json::quote(chosen_theme_) + "}}";
    call("/v1/settings", set, [this, set](const Link::Answer& a) {
        if (a.good()) call("/v1/page", set, [](const Link::Answer&) {});
    });
}

void App::on_shortcut() {
    if (!connected_) return;
    const bool paused = glance_.state == State::Paused;
    if (options_.shortcut_sound) MessageBeep(paused ? MB_OK : MB_ICONASTERISK);                       // in a game nobody sees a notice
    if (paused) {
        paused_by_us_ = false;
        games_->let_be();
        release_downloads();
        return call("/v1/resume", "{}");
    }
    const int running = glance_.running;
    call("/v1/pause", "{\"by\":\"shortcut\",\"when\":\"now\"}", [this, running](const Link::Answer& a) {
        if (!a.good()) return refused(a);
        if (!options_.notify_shortcut) return;
        const std::string text = running ? std::to_string(running) + (running == 1 ? " request was cancelled." : " requests were cancelled.") : "Requests are refused until you resume.";
        notices_->show("shortcut", "Paused", text, {"Resume"}, true, [this](int key) { key == 0 ? call("/v1/resume", "{}") : open(""); });
    });
}

void App::remember(const Games::Program& p) {
    if (p.id.empty()) return;
    places_.seen(p.id, {p.name, p.path, p.kind == Games::Program::Added ? "added" : p.kind == Games::Program::Heavy ? "heavy" : "game", p.last});
    places_.write();
}

void App::on_game(const Games::Program& p) {
    remember(p);
    say_status();
    if (options_.on_game == "nothing" || p.name.empty()) return;
    if (!paused_by_us_) game_since_ = now();
    if (!p.id.empty()) game_ = p;
    if (options_.on_game == "ask" || !connected_) return;
    paused_by_us_ = true;
    if (window_->handle() && !window_->is_open()) window_->destroy();                                 // what it still holds of the computer is the game's now
    call("/v1/pause", "{\"by\":\"game\",\"name\":" + Json::quote(p.name) + ",\"when\":\"idle\"}", [this](const Link::Answer& a) {
        if (!a.good()) paused_by_us_ = false;
    });
    if (options_.game_downloads) downloads_held_ = true, call("/v1/downloads/hold", "{\"on\":true}", [](const Link::Answer&) {});
}

void App::on_games_over(const std::vector<Games::Program>& ran) {
    KillTimer(host_, kTellGame);
    for (const Games::Program& p : ran)
        if (const auto it = games_->known().find(p.id); it != games_->known().end()) remember(it->second);
    say_status();
    const Games::Program p = ran.back();
    if (options_.on_game == "ask") {
        if (glance_.state != State::Ready && glance_.state != State::Working) return;                 // it did not stand in the way
        return notices_->show("game", p.name + " ran while a model was loaded", "Pause for it next time?", {"Pause for this game", "Pause for all games", "Never for this game"}, true, [this, id = p.id](int key) {
            if (key == 0) decide(id, "pause");
            if (key == 1) set("on-game", "\"pause\"");
            if (key == 2) decide(id, "nothing");
            if (key < 0) open("#settings/games");
        });
    }
    if (!paused_by_us_) return;
    paused_by_us_ = false;
    call("/v1/resume", options_.game_reload ? "{\"by\":\"game\"}" : "{\"by\":\"game\",\"load\":false}", [](const Link::Answer&) {});
    release_downloads();
    game_ = p;
    tell_game(clock_text(now() - Games::kAfter_s));
}

void App::release_downloads() {
    if (std::exchange(downloads_held_, false)) call("/v1/downloads/hold", "{\"on\":false}", [](const Link::Answer&) {});
}

void App::tell_game(const std::string& until) {
    if (!options_.notify_game || game_.id.empty() || places_.said.contains("game:" + game_.id)) return;                                 // from then on the tray and the mini window say it
    places_.said["game:" + game_.id] = "yes";
    places_.keep();
    const std::string since = clock_text(game_since_), free = glance_.free_vram ? " " + gb_text(*glance_.free_vram) + " GB of VRAM are free." : "";
    const std::string text = until.empty() ? "Since " + since + "." + free : "From " + since + " to " + until + "." + (options_.game_reload ? " The model is loading again." : "");
    notices_->show("game", "Paused for " + game_.name, text, {"Never for this game", "Settings"}, true, [this, id = game_.id](int key) {
        if (key == 0) decide(id, "nothing");
        else open(key == 1 ? "#settings/games" : "");
    });
}

void App::on_heavy(const Games::Program& p) {
    remember(p);
    say_status();
    if (!options_.notify_game || (glance_.state != State::Ready && glance_.state != State::Working) || places_.said.contains("heavy:" + p.id)) return;
    places_.said["heavy:" + p.id] = "yes";                    // asked once
    places_.keep();
    notices_->show("heavy", p.name + " uses " + gb_text(static_cast<double>(p.vram.value_or(0))) + " GB of VRAM", "Pause BFuzed when it runs?", {"Yes", "No, never ask"}, true, [this, id = p.id](int key) {
        if (key < 0) open("#settings/games");
        else decide(id, key == 0 ? "pause" : "nothing");
    });
}

void App::notices() {
    for (const Notice& n : glance_.notices) {
        if (!told_.insert(n.id).second || window_->in_front()) continue;                              // the page in front of the user says it itself
        if (places_.said["notice"] == n.id) continue;         // told by the Studio before this one
        places_.said["notice"] = n.id;
        places_.keep();
        std::vector<std::string> keys;
        for (const Notice::Key& k : n.keys) keys.push_back(k.text);
        notices_->show(n.id, "BFuzed", n.text, keys, n.silent, [this, n](int key) {
            if (key < 0 || key >= static_cast<int>(n.keys.size())) return open(n.to);
            const Notice::Key& k = n.keys[static_cast<size_t>(key)];
            if (k.what == "call") call(k.path, k.body);
            else open(k.to.empty() ? n.to : k.to);
        });
    }
}

}  // namespace bfuzed::studio
