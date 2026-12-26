#include "games.hpp"

#include <algorithm>
#include <chrono>
#include <set>
#include <utility>

namespace bfuzed::studio {
namespace {
constexpr uint64_t kPlays = 200ull << 20;                     // a launcher or a crash reporter in the folder of a game holds less of the card than this
constexpr uint64_t kPerhaps = 1ull << 30, kHeavy = 3ull << 30;
constexpr int kLooks_s[] = {5, 15, 45};                       // after a program has come to the front

Games* g_listens = nullptr;                                   // the system calls a plain function

void CALLBACK front(HWINEVENTHOOK, DWORD, HWND w, LONG object, LONG, DWORD, DWORD) {
    if (g_listens && w && object == OBJID_WINDOW) g_listens->on_front(w);
}

double now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

std::wstring program_of(DWORD process) {
    const Handle p(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process));
    wchar_t path[1024];
    DWORD n = static_cast<DWORD>(std::size(path));
    return p && QueryFullProcessImageNameW(p.get(), 0, path, &n) ? path : L"";
}

// Parts of Windows itself: the desktop, the search, the lock screen.
bool is_windows(const std::wstring& program) {
    static const std::wstring root = [] {
        wchar_t d[MAX_PATH] = L"";
        GetWindowsDirectoryW(d, MAX_PATH);
        return std::wstring(d) + L"\\";
    }();
    return CompareStringOrdinal(program.c_str(), static_cast<int>(std::min(program.size(), root.size())), root.c_str(), static_cast<int>(root.size()), TRUE) == CSTR_EQUAL;
}

bool fills_a_screen(HWND w) {
    RECT r;
    MONITORINFO m{};
    m.cbSize = sizeof(m);
    if (!GetWindowRect(w, &r) || !GetMonitorInfoW(MonitorFromWindow(w, MONITOR_DEFAULTTONEAREST), &m)) return false;
    return r.left <= m.rcMonitor.left && r.top <= m.rcMonitor.top && r.right >= m.rcMonitor.right && r.bottom >= m.rcMonitor.bottom;
}

}  // namespace

void Games::watch(bool on) {
    if (on == watches_) return;
    watches_ = on;
    if (on) {
        g_listens = this;
        hook_ = SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, nullptr, front, 0, 0, WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);
        EnumWindows([](HWND w, LPARAM me) -> BOOL {           // one that runs already
            if (IsWindowVisible(w) && !IsIconic(w) && GetWindowTextLengthW(w) > 0) reinterpret_cast<Games*>(me)->on_front(w);
            return TRUE;
        }, reinterpret_cast<LPARAM>(this));
        return;
    }
    if (hook_) UnhookWinEvent(hook_);
    hook_ = nullptr;
    g_listens = nullptr;
    KillTimer(window_, kGameLook);
    KillTimer(window_, kGameOver);
    looks_.clear();
    running_.clear();
    ran_.clear();
    cards_.reset();
}

void Games::drop(const std::string& id) {
    if (std::none_of(running_.begin(), running_.end(), [&](const auto& r) { return r.second.program.id == id; })) known_.erase(id);
}

void Games::rules(std::map<std::string, std::string> decided) {
    for (const auto& [id, what] : decided_)                   // taken out of the list
        if (!decided.contains(id)) drop(id);
    decided_ = std::move(decided);
    for (const auto& [id, what] : decided_) {
        const bool program = id.size() > 4 && _stricmp(id.c_str() + id.size() - 4, ".exe") == 0;
        if (!known_.contains(id)) known_[id] = {id, program ? own_name(widen(id)) : id.substr(id.find_last_of("\\/") + 1), id, program ? Program::Added : Program::Game};
    }
}

std::string Games::decision(const std::string& id) const {
    for (const auto& [name, what] : decided_)                 // the user may have typed it, and Windows does not tell large from small letters
        if (CompareStringOrdinal(widen(name).c_str(), -1, widen(id).c_str(), -1, TRUE) == CSTR_EQUAL) return what;
    return "";
}

void Games::on_front(HWND w) {
    DWORD process = 0;
    GetWindowThreadProcessId(w, &process);
    if (!process || !watches_) return;
    if (!running_.empty() && in_front) in_front(running_.contains(process));
    if (process != GetCurrentProcessId() && !running_.contains(process)) look_at(process, fills_a_screen(w), 0);
}

// `fills`: its window takes a whole screen. `times`: how often its share of the card has been looked at since it came to the front.
void Games::look_at(DWORD process, bool fills, int times) {
    const std::wstring program = program_of(process);
    if (program.empty() || is_windows(program)) return;
    auto known = verdicts_.find(program);
    if (known == verdicts_.end()) known = verdicts_.emplace(program, judge(program)).first;
    const Verdict& v = known->second;
    Program p{v.id, v.name, narrow(program), Program::Game};
    std::string what = decision(v.id);
    if (what.empty()) what = decision(p.path);
    if (what == "nothing") return;
    if (what == "pause" && v.is == Verdict::Is::Nothing) p.kind = Program::Added;
    if (what == "pause") return begin(p, process);
    if (!cards_) cards_ = std::make_unique<SystemCards>();
    p.vram = cards_->held(process);
    if (v.is == Verdict::Is::Game && (fills || p.vram.value_or(0) >= kPlays)) return begin(p, process);
    if (v.is == Verdict::Is::Perhaps && (fills || p.vram.value_or(0) >= kPerhaps)) return begin(p, process);
    if (v.is == Verdict::Is::Nothing && p.vram.value_or(0) >= kHeavy) {
        p.kind = Program::Heavy;
        p.last = now();
        known_[p.id] = p;
        if (heavy) heavy(p);
        return;
    }
    look_later(process, times);
}

void Games::look_later(DWORD process, int times) {
    std::erase_if(looks_, [&](const Look& l) { return l.process == process; });
    if (times < static_cast<int>(std::size(kLooks_s))) looks_.push_back({process, GetTickCount64() + static_cast<ULONGLONG>(kLooks_s[times] - (times ? kLooks_s[times - 1] : 0)) * 1000, times + 1});
    if (looks_.empty()) {
        KillTimer(window_, kGameLook);
        cards_.reset();                                       // nobody is looked at any more: nothing of it stays open
        return;
    }
    const ULONGLONG next = std::min_element(looks_.begin(), looks_.end(), [](const Look& a, const Look& b) { return a.at < b.at; })->at, t = GetTickCount64();
    SetTimer(window_, kGameLook, next > t ? static_cast<UINT>(next - t) : 10, nullptr);
}

void Games::on_look() {
    const ULONGLONG t = GetTickCount64();
    std::vector<Look> due;
    for (const Look& l : looks_)
        if (l.at <= t + 20) due.push_back(l);
    std::erase_if(looks_, [&](const Look& l) { return l.at <= t + 20; });
    KillTimer(window_, kGameLook);
    for (const Look& l : due)
        if (!running_.contains(l.process)) look_at(l.process, false, l.times);
    look_later(0, static_cast<int>(std::size(kLooks_s)));                                            // sets the timer for the others, or lets go of the cards
}

void Games::begin(const Program& p, DWORD process) {
    std::erase_if(looks_, [&](const Look& l) { return l.process == process; });
    Handle h(OpenProcess(SYNCHRONIZE, FALSE, process));
    if (!h) return;                                           // it has ended meanwhile, or nobody may ask about it: then its end could not be told either
    Run r{p, std::move(h), std::make_unique<Waiting>()};
    r.program.running = true;
    r.program.last = now();
    r.ends->start(r.process.get(), window_, kGameGone, process);
    known_[p.id] = r.program;
    const Program told = r.program;
    running_[process] = std::move(r);
    KillTimer(window_, kGameOver);
    if (std::none_of(ran_.begin(), ran_.end(), [&](const Program& x) { return x.id == p.id; })) ran_.push_back(told);
    if (started) started(told);
}

void Games::on_gone(WPARAM process) {
    const auto it = running_.find(static_cast<DWORD>(process));
    if (it == running_.end()) return;
    const std::string id = it->second.program.id;
    running_.erase(it);
    if (std::none_of(running_.begin(), running_.end(), [&](const auto& r) { return r.second.program.id == id; })) known_[id].running = false, known_[id].vram.reset(), known_[id].last = now();
    if (!running_.empty()) return;
    UINT wait = kAfter_s * 1000;
    SetTimer(window_, kGameOver, wait, nullptr);
}

void Games::on_over() {
    KillTimer(window_, kGameOver);
    if (!running_.empty()) return;
    const std::vector<Program> ran = std::exchange(ran_, {});
    if (over && !ran.empty()) over(ran);
}

void Games::let_be() {
    for (auto& [process, r] : running_) r.let_be = true;
    ran_.clear();
}

std::string Games::name() const {
    const Program* last = nullptr;
    for (const auto& [process, r] : running_)
        if (!r.let_be && (!last || r.program.last > last->last)) last = &r.program;
    return last ? last->name : "";
}

std::vector<Games::Program> Games::open_now() {
    std::set<DWORD> processes;
    EnumWindows([](HWND w, LPARAM p) -> BOOL {
        DWORD process = 0;
        if (IsWindowVisible(w) && GetWindowTextLengthW(w) > 0 && !(GetWindowLongW(w, GWL_EXSTYLE) & WS_EX_TOOLWINDOW) && GetWindowThreadProcessId(w, &process) && process != GetCurrentProcessId()) reinterpret_cast<std::set<DWORD>*>(p)->insert(process);
        return TRUE;
    }, reinterpret_cast<LPARAM>(&processes));
    const auto cards = std::make_unique<SystemCards>();
    std::map<std::wstring, Program> all;
    for (const DWORD process : processes) {
        const std::wstring program = program_of(process);
        if (program.empty() || is_windows(program)) continue;
        Program& p = all[program];
        if (p.path.empty()) p = {narrow(program), own_name(program), narrow(program), Program::Added, true};
        if (const auto held = cards->held(process)) p.vram = p.vram.value_or(0) + *held;
    }
    std::vector<Program> r;
    for (auto& [path, p] : all) r.push_back(std::move(p));
    std::sort(r.begin(), r.end(), [](const Program& a, const Program& b) { return a.vram.value_or(0) != b.vram.value_or(0) ? a.vram.value_or(0) > b.vram.value_or(0) : a.name < b.name; });
    return r;
}

}  // namespace bfuzed::studio
