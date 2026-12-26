#include "server/catalog.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>

#include "chat_format.hpp"

namespace bfuzed {
namespace {
constexpr int kCatalogFormat = 1;

// Reads the members of one object and remembers whether something that has to be there was missing or of another kind.
class Reader {
public:
    explicit Reader(const Json* j) : j_(j && j->type == Json::Obj ? j : nullptr), ok_(j_ != nullptr) {}

    std::string text(const char* key, bool needed = true) {
        const Json* v = get(key);
        if (v && v->type == Json::Str) return v->s;
        miss(needed || (v && v->type != Json::Null));
        return {};
    }
    double number(const char* key, bool needed = true) {
        const Json* v = get(key);
        const double x = v && v->type == Json::Num ? std::strtod(v->s.c_str(), nullptr) : -1.0;
        if (v && v->type == Json::Num && std::isfinite(x) && x >= 0.0) return x;
        miss(needed || (v && v->type != Json::Null));
        return 0.0;
    }
    uint64_t bytes(const char* key, bool needed = true) {
        const Json* v = get(key);
        if (v && v->type == Json::Num && !v->s.empty() && v->s.size() < 18 && v->s.find_first_not_of("0123456789") == std::string::npos) return std::strtoull(v->s.c_str(), nullptr, 10);
        miss(needed || (v && v->type != Json::Null));
        return 0;
    }
    bool yes(const char* key) {
        const Json* v = get(key);
        miss(!v || v->type != Json::Bool);
        return v && v->b;
    }
    std::string sha256(const char* key) {
        std::string s = text(key);
        miss(!digits64(s));
        return s;
    }
    std::string mark() {
        std::string s = text("mark", false);
        miss(!s.empty() && !digits64(s));
        return s;
    }
    // A name that becomes a file or a folder: nothing that leads out of the folder it belongs into.
    std::string name(const char* key) {
        std::string s = text(key);
        miss(s.empty() || s.front() == '.' || s.find_first_of("/\\:*?\"<>|") != std::string::npos || std::any_of(s.begin(), s.end(), [](char c) { return static_cast<unsigned char>(c) < 32; }));
        return s;
    }
    std::vector<std::string> texts(const char* key) {
        std::vector<std::string> all;
        if (const Json* v = get(key); v && v->type == Json::Arr) {
            for (const Json& x : v->a)
                if (x.is_str()) all.push_back(x.s);
        }
        return all;
    }
    const Json* get(const char* key) const { return j_ ? j_->get(key) : nullptr; }
    void miss(bool really = true) { ok_ = ok_ && !really; }
    bool ok() const { return ok_; }

private:
    static bool digits64(const std::string& s) { return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos; }

    const Json* j_;
    bool ok_;
};

const std::vector<Json>& list(const Json* v) {
    static const std::vector<Json> none;
    return v && v->type == Json::Arr ? v->a : none;
}

bool read_file(const Json& j, CatalogFile& f) {
    Reader r(&j);
    f.name = r.name("name");
    f.role = r.text("role");
    const std::string need = r.text("need");
    if (need == "always") f.need = CatalogFile::Need::Always;
    else if (need == "optional") f.need = CatalogFile::Need::Optional;
    else if (need == "with first") f.need = CatalogFile::Need::WithFirst;
    else r.miss();
    f.title = r.text("title", false);
    f.about = r.text("about", false);
    f.help = r.text("help", false);
    f.bytes = r.bytes("bytes");
    f.sha256 = r.sha256("sha256");
    f.mark = r.mark();
    if (f.title.empty()) f.title = f.name;
    return r.ok();
}

bool read_level(const Json& j, CatalogLevel& l) {
    Reader r(&j);
    l.id = r.text("id");
    l.file = r.name("file");
    l.bytes = r.bytes("bytes");
    l.sha256 = r.sha256("sha256");
    l.mark = r.mark();
    l.bits = r.number("bits");
    l.lossless = r.yes("lossless");
    l.about = r.text("about", false);
    l.needs = r.text("needs", false);
    if (const Json* v = r.get("kld"); v && v->type != Json::Null) l.kld = r.number("kld");
    if (const Json* v = r.get("top1"); v && v->type != Json::Null) l.top1 = r.number("top1");
    if (l.top1 && *l.top1 > 1.0) r.miss();
    if (const Json* v = r.get("weights"); v && v->type != Json::Null) {
        Reader w(v);
        l.weights = {w.bytes("dense"), w.bytes("experts"), w.bytes("ram")};
        if (!w.ok()) l.weights = {};
    }
    for (const Json& x : list(r.get("speeds"))) {
        Reader s(&x);
        CatalogSpeed v;
        v.gpu = s.text("gpu");
        v.system = s.text("system");
        v.kind = s.text("kind");
        v.gpus = std::max(1, static_cast<int>(s.number("gpus")));
        v.ram_gb = s.number("ram_gb", false);
        v.tokens_s = s.number("tokens_s");
        if (s.ok()) l.speeds.push_back(std::move(v));
    }
    return r.ok();
}

bool read_family(const Json& j, CatalogFamily& f, int& left_out) {
    Reader r(&j);
    f.id = r.text("id");
    f.arch = static_cast<uint32_t>(r.bytes("arch"));
    f.needs = r.text("needs");
    f.title = r.text("title");
    f.name = r.text("name");
    f.api = r.text("api", false);
    f.maker = r.text("maker", false);
    f.page = r.text("page", false);
    f.repository = r.text("repository");
    f.revision = r.text("revision");
    f.folder = r.name("folder");
    f.good_at = r.text("good_at", false);
    f.memory = r.text("memory", false);
    f.about = r.text("about", false);
    f.can = r.texts("can");
    f.context = static_cast<int64_t>(r.bytes("context", false));
    if (Reader l(r.get("license")); l.ok()) {
        f.license.name = l.text("name");
        f.license.file = l.text("file", false);
        f.license.url = l.text("url", false);
        if (Reader t(l.get("terms")); t.ok()) f.license.terms = t.text("text"), f.license.terms_file = t.text("file", false);
    }
    const auto plain = [](const std::string& s, const char* more) {                             // a part of an address
        return !s.empty() && std::all_of(s.begin(), s.end(), [&](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || std::string_view(more).find(c) != std::string_view::npos; }) &&
               s.find("..") == std::string::npos;
    };
    if (!plain(f.repository, "/-_.") || std::count(f.repository.begin(), f.repository.end(), '/') != 1 || !plain(f.revision, "-_.")) r.miss();
    if (!r.ok()) return false;

    std::set<std::string> names;
    for (const Json& x : list(r.get("files"))) {
        CatalogFile v;
        if (read_file(x, v) && names.insert(v.name).second) { f.files.push_back(std::move(v)); continue; }
        // without a file that every level needs, or may need, the family would be offered and would never run
        const Json* need = x.get("need");
        if (!need || !need->is_str() || (need->s != "optional" && need->s != "with first")) return false;
        ++left_out;
    }
    for (const Json& x : list(r.get("levels"))) {
        CatalogLevel v;
        if (read_level(x, v) && !f.level(v.id) && names.insert(v.file).second) f.levels.push_back(std::move(v));
        else ++left_out;
    }
    std::stable_sort(f.levels.begin(), f.levels.end(), [](const CatalogLevel& a, const CatalogLevel& b) { return a.bits > b.bits; });
    f.closeness = r.text("closeness", false);
    if (const Json* k = r.get("speed_kinds"); k && k->type == Json::Obj)
        for (const auto& [key, v] : k->o)
            if (v.is_str()) f.speed_kinds[key] = v.s;
    f.main_speed = r.text("main_speed", false);
    for (const Json& x : list(r.get("recommended"))) {
        Reader v(&x);
        CatalogFamily::Recommended c{v.bytes("vram_bytes"), v.text("level")};
        if (v.ok() && f.level(c.level)) f.recommended.push_back(std::move(c));
    }
    return !f.levels.empty();
}

}  // namespace

const CatalogLevel* CatalogFamily::level(const std::string& which) const {
    for (const CatalogLevel& l : levels)
        if (l.id == which) return &l;
    return nullptr;
}

std::string CatalogFamily::url(const std::string& hub, const std::string& file) const {
    std::string s = hub + "/" + repository + "/resolve/" + revision + "/";
    static const char kDigits[] = "0123456789ABCDEF";
    for (const char c : file) {
        const auto u = static_cast<unsigned char>(c);
        if ((u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || c == '-' || c == '_' || c == '.' || c == '~') s += c;
        else s += '%', s += kDigits[u >> 4], s += kDigits[u & 15];
    }
    return s;
}

const CatalogFamily* Catalog::family(const std::string& id) const {
    for (const CatalogFamily& f : families)
        if (f.id == id) return &f;
    return nullptr;
}

int compare_versions(const std::string& a, const std::string& b) {
    size_t i = 0, j = 0;
    const auto next = [](const std::string& s, size_t& at) {
        uint64_t v = 0;
        for (; at < s.size() && s[at] != '.'; ++at)
            if (s[at] >= '0' && s[at] <= '9' && v < 1000000000) v = v * 10 + static_cast<uint64_t>(s[at] - '0');
        if (at < s.size()) ++at;
        return v;
    };
    while (i < a.size() || j < b.size()) {
        const uint64_t x = next(a, i), y = next(b, j);
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

bool read_catalog(const std::string& file, const std::string& version, const std::vector<uint32_t>& archs, const std::vector<std::string>& withdrawn, Catalog& out, Signature& s, std::string& err) {
    out = {};
    SignedText t;
    s = read_signed(file, kSignedCatalog, withdrawn, t);
    if (s != Signature::Good) { err = words(s); return false; }
    Json j;
    std::string why;
    if (!json_parse(t.text, j, why)) { err = "it cannot be read (" + why + ")."; return false; }
    Reader r(&j);
    const uint64_t format = r.bytes("format");
    if (r.ok() && format > kCatalogFormat) { err = "it is made for a newer version of BFuzed."; return false; }
    Catalog c;
    c.serial = static_cast<int>(std::min<uint64_t>(r.bytes("serial"), 1u << 30));
    c.date = r.text("date");
    c.hub = r.text("hub");
    c.moved_to = r.text("moved_to", false);
    c.withdrawn_keys = r.texts("withdrawn_keys");
    c.key = t.key;
    if (!r.ok() || c.serial < 1 || c.hub.rfind("https://", 0) != 0) { err = "something that every catalog has is missing in it."; return false; }
    for (const Json& x : list(r.get("families"))) {
        CatalogFamily f;
        if (!read_family(x, f, c.left_out) || c.family(f.id)) { ++c.left_out; continue; }
        f.runs = std::find(archs.begin(), archs.end(), f.arch) != archs.end() && compare_versions(version, f.needs) >= 0;
        c.families.push_back(std::move(f));
    }
    out = std::move(c);
    return true;
}

}  // namespace bfuzed
