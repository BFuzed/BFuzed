#include "server/backup.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <optional>
#include <set>

#include "platform/sha256.hpp"
#include "product.hpp"
#include "server/timers.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr int kKind = 1;                                      // of the file as a whole; a newer one cannot be read
constexpr const char* kMark = "bfuzed_backup";
constexpr size_t kMost = size_t(256) << 20;                   // bytes: more is something else

std::tm local(double time) {
    const std::time_t t = static_cast<std::time_t>(time);
    std::tm l{};
#ifdef _WIN32
    localtime_s(&l, &t);
#else
    localtime_r(&t, &l);
#endif
    return l;
}
int64_t days_of(int year, int month, int day) {
    return std::chrono::sys_days(std::chrono::year(year) / std::chrono::month(static_cast<unsigned>(month)) / std::chrono::day(static_cast<unsigned>(day))).time_since_epoch().count();
}
std::string date_text(double time) {                          // "2026-12-25T18:40:12+02:00"
    const std::tm l = local(time);
    const int64_t wall = days_of(l.tm_year + 1900, l.tm_mon + 1, l.tm_mday) * 86400 + l.tm_hour * 3600 + l.tm_min * 60 + l.tm_sec;
    const int offset = static_cast<int>((wall - static_cast<int64_t>(time)) / 60);
    char b[80];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02dT%02d:%02d:%02d%c%02d:%02d", l.tm_year + 1900, l.tm_mon + 1, l.tm_mday, l.tm_hour, l.tm_min, l.tm_sec, offset < 0 ? '-' : '+', std::abs(offset) / 60, std::abs(offset) % 60);
    return b;
}
double time_of(const std::string& s) {                        // and back; 0: that is no date
    int v[6] = {}, h = 0, m = 0;
    char sign = 0;
    if (std::sscanf(s.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d%c%2d:%2d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &sign, &h, &m) != 9 || (sign != '+' && sign != '-')) return 0.0;
    const std::chrono::year_month_day d{std::chrono::year(v[0]), std::chrono::month(static_cast<unsigned>(v[1])), std::chrono::day(static_cast<unsigned>(v[2]))};
    if (!d.ok()) return 0.0;
    return static_cast<double>(days_of(v[0], v[1], v[2]) * 86400 + v[3] * 3600 + v[4] * 60 + v[5] - (sign == '-' ? -1 : 1) * (h * 60 + m) * 60);
}

std::string sum_of(const Json& parts) {
    const std::string text = json_dumps(parts);
    uint8_t d[32];
    platform::sha256_portable(text.data(), text.size(), d);
    std::string s;
    char b[4];
    for (const uint8_t x : d) std::snprintf(b, sizeof(b), "%02x", x), s += b;
    return s;
}

// For people: one thing in a line, what is short stays together.
void put_nicely(const Json& v, size_t depth, std::string& to) {
    const bool list = v.type == Json::Arr, object = v.type == Json::Obj;
    if (!list && !object) { to += json_dumps(v); return; }
    const size_t n = list ? v.a.size() : v.o.size();
    if (depth > 2 || n == 0 || (list && std::all_of(v.a.begin(), v.a.end(), [](const Json& x) { return x.type != Json::Arr && x.type != Json::Obj; }))) {
        std::string line = json_dumps(v);
        if (n == 0 || line.size() <= 150 || depth > 4) { to += line; return; }
    }
    const std::string in((depth + 1) * 2, ' ');
    to += list ? "[" : "{";
    for (size_t i = 0; i < n; ++i) {
        to += (i ? ",\n" : "\n") + in;
        if (object) to += json_quote(v.o[i].first) + ": ";
        put_nicely(list ? v.a[i] : v.o[i].second, depth + 1, to);
    }
    to += "\n" + std::string(depth * 2, ' ') + (list ? "]" : "}");
}

Json text(const std::string& s) { Json j; j.type = Json::Str; j.s = s; return j; }
Json number(int v) { Json j; j.type = Json::Num; j.s = std::to_string(v); return j; }
std::string text_in(const Json& j, const char* name) { const Json* v = j.get(name); return v && v->is_str() ? v->s : std::string(); }

std::string file_path(const fs::path& p) { const std::u8string s = p.u8string(); return std::string(s.begin(), s.end()); }
fs::path path_of(const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())); }

std::string counted(size_t n, const char* one, const char* many) { return std::to_string(n) + " " + (n == 1 ? one : many); }

}  // namespace

// A backup taken apart.
struct Backup::File {
    std::string created, program, system, computer, reason, text_;
    std::vector<std::string> models;
    Json parts;                                               // {"settings": {"version": 1, "data": ...}}
    std::string sum;                                          // as it stands in the file

    struct Part { int version = 0; const Json* data = nullptr; };
    std::optional<Part> part(const std::string& key) const {
        const Json* p = parts.get(key);
        if (!p || p->type != Json::Obj) return std::nullopt;
        const Json *v = p->get("version"), *d = p->get("data");
        if (!d) return std::nullopt;
        return Part{v && v->type == Json::Num ? std::atoi(v->s.c_str()) : 0, d};
    }
    std::string str() const {
        Json j;
        j.type = Json::Obj;
        j.o.emplace_back(kMark, number(kKind));
        j.o.emplace_back("created", text(created));
        j.o.emplace_back("program", text(program));
        if (!system.empty()) j.o.emplace_back("system", text(system));
        if (!computer.empty()) j.o.emplace_back("computer", text(computer));
        if (!reason.empty()) j.o.emplace_back("reason", text(reason));
        if (!text_.empty()) j.o.emplace_back("text", text(text_));
        if (!models.empty()) {
            Json m;
            m.type = Json::Arr;
            for (const std::string& x : models) m.a.push_back(text(x));
            j.o.emplace_back("models", std::move(m));
        }
        j.o.emplace_back("parts", parts);
        j.o.emplace_back("sum", text(sum_of(parts)));
        std::string s;
        put_nicely(j, 0, s);
        return s + "\n";
    }
};

double Backup::now() const { return opt_.now ? opt_.now() : wall_now(); }

void Backup::add(BackupPart& part) {
    const std::lock_guard<std::mutex> lock(mu_);
    parts_.push_back(&part);
}

BackupPart* Backup::find(const std::string& key) const {
    for (BackupPart* p : parts_)
        if (p->key() == key) return p;
    return nullptr;
}

std::vector<Backup::Offer> Backup::offers() const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<Offer> all;
    for (const BackupPart* p : parts_) {
        const Json data = p->give();
        all.push_back({p->key(), p->title(), p->by_choice(), p->secret(), data.type == Json::Null, data.type == Json::Null ? 0 : json_dumps(data).size()});
    }
    return all;
}

// ---------------------------------------------------------------------------------------------------------------- making

bool Backup::gather(const std::vector<std::string>& keys, bool secrets, File& f, std::string& err) const {
    for (const std::string& k : keys) {
        const BackupPart* p = find(k);
        if (!p) { err = "There is no part '" + k + "' in a backup."; return false; }
        if (p->secret() && !secrets) { err = p->title() + " come along only when that is allowed."; return false; }
    }
    f = File();
    f.created = date_text(now());
    f.program = opt_.program;
    f.system = opt_.system;
    f.computer = opt_.computer;
    if (opt_.models) f.models = opt_.models();
    f.parts.type = Json::Obj;
    for (const BackupPart* p : parts_) {
        const std::string key = p->key();
        if (keys.empty() ? p->by_choice() || (p->secret() && !secrets) : std::find(keys.begin(), keys.end(), key) == keys.end()) continue;
        Json one;
        one.type = Json::Obj;
        one.o.emplace_back("version", number(p->version()));
        one.o.emplace_back("data", p->give());
        f.parts.o.emplace_back(key, std::move(one));
    }
    return true;
}

bool Backup::make(const std::vector<std::string>& parts, bool secrets, std::string& out, std::string& err) const {
    const std::lock_guard<std::mutex> lock(mu_);
    File f;
    if (!gather(parts, secrets, f, err)) return false;
    out = f.str();
    return true;
}

std::string Backup::file_name() const { return std::string(kProductName) + "-backup-" + date_text(now()).substr(0, 10) + ".json"; }

// ---------------------------------------------------------------------------------------------------------------- looking

bool Backup::open(const std::string& all, File& f, std::string& err) const {
    const std::string name = kProductName;
    const auto foreign = [&] { err = "This is not a backup of " + name + "."; return false; };
    f = File();
    if (all.size() > kMost) return foreign();
    std::string s = all.compare(0, 3, "\xEF\xBB\xBF") == 0 ? all.substr(3) : all;                                                     // some editors put it there
    const size_t first = s.find_first_not_of(" \t\r\n"), last = s.find_last_not_of(" \t\r\n");
    if (first == std::string::npos || s[first] != '{') return foreign();
    Json j;
    std::string why;
    if (!json_parse(s, j, why)) {
        if (s.substr(0, 400).find(kMark) == std::string::npos) return foreign();
        err = s[last] != '}' || why.compare(0, 14, "unexpected end") == 0 || why.compare(0, 12, "unterminated") == 0 ? "This backup is damaged: it breaks off in the middle." : "This backup is damaged and cannot be read (" + why + ").";
        return false;
    }
    const Json *mark = j.get(kMark), *parts = j.get("parts");
    if (!mark || mark->type != Json::Num) return foreign();
    f.program = text_in(j, "program");
    if (std::atoi(mark->s.c_str()) > kKind) {
        err = "This backup was made by a newer " + name + (f.program.empty() ? "" : " (" + f.program + ")") + ". Update first.";
        return false;
    }
    if (!parts || parts->type != Json::Obj || !json_numbers_ok(*parts)) { err = "This backup is damaged: there is nothing in it."; return false; }
    f.created = text_in(j, "created");
    f.system = text_in(j, "system");
    f.computer = text_in(j, "computer");
    f.reason = text_in(j, "reason");
    f.text_ = text_in(j, "text");
    f.sum = text_in(j, "sum");
    if (const Json* m = j.get("models"))
        for (const Json& x : m->a)
            if (x.is_str()) f.models.push_back(x.s);
    f.parts = *parts;
    return true;
}

namespace {
BackupLook look_at(const std::vector<BackupPart*>& known, const Json& parts, const std::function<BackupPart::Fit(BackupPart&)>& fit) {
    BackupLook l;
    std::set<std::string> seen;
    for (BackupPart* p : known) {
        if (!parts.get(p->key())) continue;
        seen.insert(p->key());
        BackupLook::Part x{p->key(), p->title(), true, p->secret(), p->by_choice(), fit(*p)};
        if (x.fit.text.empty() && x.fit.err.empty()) x.fit.text = x.fit.changes.empty() ? "Nothing changes." : counted(x.fit.changes.size(), "change", "changes") + ".";
        l.parts.push_back(std::move(x));
    }
    for (const auto& [key, data] : parts.o)
        if (!seen.count(key)) l.parts.push_back({key, key, false, false, false, {"This version does not know it. It is left out.", "", {}, {}, {}}});
    return l;
}

}  // namespace

bool Backup::look(const std::string& s, BackupLook& out, std::string& err) const {
    const std::lock_guard<std::mutex> lock(mu_);
    File f;
    if (!open(s, f, err)) return false;
    out = look_at(parts_, f.parts, [&f](BackupPart& p) {
        const auto part = f.part(p.key());
        BackupPart::Fit none;
        none.err = "It is damaged.";
        return part ? p.fit(*part->data, part->version) : none;
    });
    out.created = f.created;
    out.time = time_of(f.created);
    out.program = f.program;
    out.system = f.system;
    out.computer = f.computer;
    out.reason = f.reason;
    out.text = f.text_;
    out.models = f.models;
    out.edited = f.sum != sum_of(f.parts);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- restoring

// Each part gets what stands in the file (without one: nothing, as on the first day). When one cannot take it, those before it get back what they had.
bool Backup::put(const std::vector<BackupPart*>& parts, const File* from, std::string& err) {
    std::vector<Json> before;
    for (BackupPart* p : parts) {
        before.push_back(p->give());
        const auto part = from ? from->part(p->key()) : std::optional<File::Part>();
        std::string why;
        if (p->take(part ? *part->data : Json(), part ? part->version : p->version(), why)) continue;
        err = p->title() + ": " + (why.empty() ? "it could not be restored." : why);
        for (size_t i = parts.size(); i-- > 0;) {
            if (i >= before.size()) continue;
            std::string worse;
            if (!parts[i]->take(before[i], parts[i]->version(), worse)) err += " " + parts[i]->title() + " could not be put back either: " + worse;
        }
        return false;
    }
    return true;
}

bool Backup::swap(const std::string& reason, const std::string& said, const File* from, const std::vector<std::string>& keys, std::string& point, std::string& err) {
    std::vector<BackupPart*> chosen;
    std::vector<std::string> names;
    for (const std::string& k : keys)
        if (!find(k) || (from && !from->part(k))) { err = "There is no part '" + k + "' in this backup."; return false; }
    for (BackupPart* p : parts_) {
        const std::string key = p->key();
        const bool named = std::find(keys.begin(), keys.end(), key) != keys.end();
        if (!named && !(keys.empty() && from && from->part(key))) continue;
        chosen.push_back(p);
        names.push_back(key);
    }
    if (chosen.empty()) { err = "There is nothing in it that this version knows."; return false; }
    if (from)
        for (BackupPart* p : chosen) {                        // everything is asked before anything is changed
            const auto part = from->part(p->key());
            if (const BackupPart::Fit f = p->fit(*part->data, part->version); !f.err.empty()) { err = p->title() + ": " + f.err; return false; }
        }
    return keep(reason, said, names, point, err) && put(chosen, from, err);
}

bool Backup::restore(const std::string& s, const std::vector<std::string>& parts, std::string& point, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    File f;
    return open(s, f, err) && swap("restore", "Before a backup was restored", &f, parts, point, err);
}

bool Backup::reset(const std::vector<std::string>& parts, std::string& point, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (parts.empty()) { err = "Say what is to be reset."; return false; }
    return swap("reset", "Before everything was set back to Auto", nullptr, parts, point, err);
}

// ---------------------------------------------------------------------------------------------------------------- restore points

std::string Backup::point_file(const std::string& name) const { return file_path(path_of(opt_.dir) / path_of(name + ".json")); }

std::vector<std::string> Backup::point_names() const {
    std::vector<std::string> all;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(path_of(opt_.dir), ec)) {
        const std::string n = file_path(e.path().filename());
        if (n.size() > 24 && n.size() < 80 && n.compare(n.size() - 5, 5, ".json") == 0 && n[0] >= '0' && n[0] <= '9') all.push_back(n.substr(0, n.size() - 5));
    }
    std::sort(all.begin(), all.end());                        // they begin with their time
    return all;
}

bool Backup::keep(const std::string& reason, const std::string& said, const std::vector<std::string>& keys, std::string& name, std::string& err) {
    File f;
    std::vector<std::string> chosen = keys;
    if (chosen.empty())
        for (const BackupPart* p : parts_)
            if (!p->by_choice()) chosen.push_back(p->key());
    if (!gather(chosen, true, f, err)) return false;
    f.reason = reason;
    f.text_ = said;
    // the same state again (undo, redo, undo ...) needs no second point
    const std::string sum = sum_of(f.parts);
    const std::vector<std::string> there = point_names();
    for (const std::string& n : there) {
        std::string s, none;
        File old;
        if (read_whole(point_file(n), s, none) == FileRead::Yes && open(s, old, none) && old.sum == sum && sum_of(old.parts) == sum) { name = n; return true; }
    }
    std::string stem = f.created.substr(0, 19);
    std::replace(stem.begin(), stem.end(), 'T', '_');
    std::replace(stem.begin(), stem.end(), ':', '-');
    name = stem + "_" + reason;
    for (int i = 2; std::find(there.begin(), there.end(), name) != there.end(); ++i) name = stem + "_" + reason + "-" + std::to_string(i);
    if (!write_whole(point_file(name), f.str(), err, true)) return false;
    // The newest stay. The point of a way back only serves for going there once more: there is one of these at the most, and it takes the place of no other. The last one before an update stays in any case.
    std::error_code ec;
    const std::vector<std::string> all = point_names();
    size_t kept = 0;
    bool back = false, update = false;
    for (size_t i = all.size(); i-- > 0;) {
        const bool is_back = all[i].find("_back") != std::string::npos, is_update = all[i].find("_update") != std::string::npos;
        const bool stays = all[i] == name || (is_back ? !back : kept < opt_.keep || (is_update && !update));
        back = back || is_back, update = update || is_update;
        if (!stays) fs::remove(path_of(point_file(all[i])), ec);
        else if (!is_back) ++kept;
    }
    return true;
}

bool Backup::make_point(const std::string& reason, const std::string& said, const std::vector<std::string>& parts, std::string& name, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    return keep(reason, said, parts, name, err);
}

std::vector<RestorePoint> Backup::points() const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<RestorePoint> all;
    const std::vector<std::string> names = point_names();
    for (size_t i = names.size(); i-- > 0;) {
        std::string s, err;
        File f;
        if (read_whole(point_file(names[i]), s, err) != FileRead::Yes || !open(s, f, err)) continue;
        RestorePoint p{names[i], time_of(f.created), f.program, f.reason, f.text_, {}, s.size()};
        for (const auto& [key, data] : f.parts.o) p.parts.push_back(key);
        all.push_back(std::move(p));
    }
    return all;
}

namespace {
bool one_of(const std::vector<std::string>& names, const std::string& name, std::string& err) {
    if (std::find(names.begin(), names.end(), name) != names.end()) return true;
    err = "This restore point is not there any more.";
    return false;
}

}  // namespace

bool Backup::look_at_point(const std::string& name, BackupLook& out, std::string& err) const {
    std::string s;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!one_of(point_names(), name, err)) return false;
        const FileRead r = read_whole(point_file(name), s, err);
        if (r == FileRead::NotThere) err = "This restore point is not there any more.";
        if (r != FileRead::Yes) return false;
    }
    return look(s, out, err);
}

bool Backup::back_to(const std::string& name, const std::vector<std::string>& parts, std::string& point, std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    std::string s;
    File f;
    if (!one_of(point_names(), name, err)) return false;
    if (const FileRead r = read_whole(point_file(name), s, err); r != FileRead::Yes) {
        if (r == FileRead::NotThere) err = "This restore point is not there any more.";
        return false;
    }
    return open(s, f, err) && swap("back", "Before the way back to an earlier state", &f, parts, point, err);
}

bool Backup::read_point(const std::string& name, bool secrets, std::string& out, std::string& err) const {
    const std::lock_guard<std::mutex> lock(mu_);
    std::string s;
    File f;
    if (!one_of(point_names(), name, err) || read_whole(point_file(name), s, err) != FileRead::Yes || !open(s, f, err)) return false;
    std::erase_if(f.parts.o, [&](const auto& x) {             // one that this version does not know may be a secret of a newer one
        const BackupPart* p = find(x.first);
        return !secrets && (!p || p->secret());
    });
    out = f.str();
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- answers

std::string to_json(const BackupLook& l) {
    JsonArray parts;
    for (const BackupLook::Part& p : l.parts) {
        JsonArray changes, missing;
        for (const BackupPart::Change& c : p.fit.changes) changes(JsonObject()("what", c.what)("now", text_or_null(c.now))("then", text_or_null(c.then)));
        for (const BackupPart::Path& m : p.fit.missing) missing(JsonObject()("what", m.what)("path", m.path));
        parts(JsonObject()("key", p.key)("title", p.title)("known", p.known)("secret", p.secret)("by_choice", p.by_choice)("error", text_or_null(p.fit.err))("text", text_or_null(p.fit.text))("changes", changes)("missing", missing)("notes",
                                                                                                                                                                                                                                   p.fit.notes));
    }
    JsonObject o;
    o("created", l.time > 0.0 ? std::optional<double>(l.time) : std::nullopt)("program", text_or_null(l.program))("system", text_or_null(l.system))("computer", text_or_null(l.computer));
    o("reason", text_or_null(l.reason))("text", text_or_null(l.text))("edited", l.edited)("models", l.models)("parts", parts);
    return o.str();
}

std::string to_json(const std::vector<Backup::Offer>& offers, const std::vector<RestorePoint>& points) {
    JsonArray parts, all;
    for (const Backup::Offer& x : offers) parts(JsonObject()("key", x.key)("title", x.title)("by_choice", x.by_choice)("secret", x.secret)("empty", x.empty)("bytes", x.bytes));
    for (const RestorePoint& p : points)
        all(JsonObject()("name", p.name)("created", p.time > 0.0 ? std::optional<double>(p.time) : std::nullopt)("program", text_or_null(p.program))("reason", text_or_null(p.reason))("text", text_or_null(p.text))("parts", p.parts)("bytes", p.bytes));
    return JsonObject()("parts", parts)("points", all).str();
}

}  // namespace bfuzed
