#include "places.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "glance.hpp"

namespace bfuzed::studio {
namespace {
namespace fs = std::filesystem;
fs::path path_of(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

Place place_from(const Json* j) {
    return {static_cast<int>(number_at(j, "x")), static_cast<int>(number_at(j, "y")), static_cast<int>(number_at(j, "w")), static_cast<int>(number_at(j, "h")), yes_at(j, "max")};
}
std::string json_of(const Place& p) {
    return "{\"x\":" + std::to_string(p.x) + ",\"y\":" + std::to_string(p.y) + ",\"w\":" + std::to_string(p.w) + ",\"h\":" + std::to_string(p.h) + ",\"max\":" + (p.maximised ? "true" : "false") + "}";
}

}  // namespace

Places::Places(std::string file) : file_(std::move(file)) {
    std::ifstream f(path_of(file_), std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json j;
    std::string err;
    if (text.empty() || !grammar::JsonReader::parse(text, j, err)) return;
    if (const Json* const a = studio::at(&j, "screens"))
        for (const auto& [name, v] : a->members) all_[name] = {place_from(studio::at(&v, "window")), place_from(studio::at(&v, "mini"))};
    this->at = text_at(&j, "at");
    zoom = std::clamp(number_at(&j, "zoom", 1), .8, 1.6);
    theme = text_at(&j, "theme");
    if (const Json* const s = studio::at(&j, "said"))
        for (const auto& [name, v] : s->members) said[name] = v.s;
    if (const Json* const p = studio::at(&j, "programs"))
        for (const auto& [id, v] : p->members) programs[id] = {text_at(&v, "name"), text_at(&v, "path"), text_at(&v, "kind"), number_at(&v, "last")};
}

std::string Places::screens() {
    std::vector<std::string> all;
    EnumDisplayMonitors(nullptr, nullptr, [](HMONITOR, HDC, RECT* r, LPARAM p) -> BOOL {
        char b[80];
        std::snprintf(b, sizeof(b), "%ld,%ld,%ld,%ld", r->left, r->top, r->right - r->left, r->bottom - r->top);
        reinterpret_cast<std::vector<std::string>*>(p)->push_back(b);
        return TRUE;
    }, reinterpret_cast<LPARAM>(&all));
    std::sort(all.begin(), all.end());
    std::string s;
    for (const std::string& a : all) s += (s.empty() ? "" : " ") + a;
    return s;
}

Place Places::window() const {
    const auto it = all_.find(screens());
    return it == all_.end() ? Place{} : it->second.first;
}
Place Places::mini() const {
    const auto it = all_.find(screens());
    return it == all_.end() ? Place{} : it->second.second;
}
void Places::window(const Place& p) { all_[screens()].first = p, keep(); }
void Places::mini(const Place& p) { all_[screens()].second = p, keep(); }

void Places::seen(const std::string& id, Seen s) {
    programs[id] = std::move(s);
    if (programs.size() > 40) programs.erase(std::min_element(programs.begin(), programs.end(), [](const auto& a, const auto& b) { return a.second.last < b.second.last; }));
    keep();
}

void Places::write() {
    if (!dirty_) return;
    dirty_ = false;
    std::string s = "{\"at\":" + Json::quote(at) + ",\"zoom\":" + std::to_string(zoom) + ",\"theme\":" + Json::quote(theme) + ",\"said\":{";
    for (const auto& [name, v] : said) s += (s.back() == '{' ? "" : ",") + Json::quote(name) + ":" + Json::quote(v);
    s += "},\"programs\":{";
    for (const auto& [id, p] : programs) s += (s.back() == '{' ? "" : ",") + Json::quote(id) + ":{\"name\":" + Json::quote(p.name) + ",\"path\":" + Json::quote(p.path) + ",\"kind\":" + Json::quote(p.kind) + ",\"last\":" + std::to_string(static_cast<long long>(p.last)) + "}";
    s += "},\"screens\":{";
    for (const auto& [name, p] : all_) s += (s.back() == '{' ? "" : ",") + Json::quote(name) + ":{\"window\":" + json_of(p.first) + ",\"mini\":" + json_of(p.second) + "}";
    s += "}}\n";
    std::error_code ec;
    const fs::path to = path_of(file_), beside = path_of(file_ + ".new");
    fs::create_directories(to.parent_path(), ec);
    {
        std::ofstream f(beside, std::ios::binary | std::ios::trunc);
        if (!(f << s)) return;
    }
    fs::rename(beside, to, ec);                               // never half a file
}

RECT visible(RECT r, int least_w, int least_h) {
    MONITORINFO m{};
    m.cbSize = sizeof(m);
    if (!GetMonitorInfoW(MonitorFromRect(&r, MONITOR_DEFAULTTONEAREST), &m)) return r;
    const RECT& a = m.rcWork;
    const LONG w = std::min(std::max<LONG>(r.right - r.left, least_w), a.right - a.left), h = std::min(std::max<LONG>(r.bottom - r.top, least_h), a.bottom - a.top);
    r.left = std::clamp(r.left, a.left, a.right - w);
    r.top = std::clamp(r.top, a.top, a.bottom - h);
    r.right = r.left + w;
    r.bottom = r.top + h;
    return r;
}

}  // namespace bfuzed::studio
