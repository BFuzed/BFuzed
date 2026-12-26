#include "server/first_start.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <vector>

#include "serve/api_json.hpp"

namespace bfuzed {
namespace {
constexpr int kDriver = 580;                                  // the oldest one that the engine starts with

const Json kNothing;

const Json& at(const Json& j, const char* key) {
    const Json* x = j.get(key);
    return x ? *x : kNothing;
}
std::string text_of(const Json& j, const char* key) {
    const Json* x = j.get(key);
    return x && x->is_str() ? x->s : "";
}
double number_of(const Json& j, const char* key) {
    double v = 0.0;
    json_number(j.get(key), v);
    return v;
}
bool flag_of(const Json& j, const char* key) {
    bool v = false;
    json_bool(j.get(key), v);
    return v;
}
Raw bytes(double v) { return {json_text(v, 0)}; }

struct Offer {
    std::string family, level;
    const Json* model = nullptr;                              // of the library
    const Json* of = nullptr;                                 // its level
    const Json* about = nullptr;                              // of the catalogue
    double needed = 0.0, all = 0.0;                           // bytes that have to be fetched for it to run; with the optional parts
    std::string fit;                                          // "vram", "ram", "drive", "too_large"; empty: no card is known
    explicit operator bool() const { return of != nullptr; }
};

Offer offer_of(const Json& library, const Json& catalog, const std::string& family, const std::string& level) {
    Offer o;
    o.family = family, o.level = level;
    o.model = at(library, "models").get(family);
    if (!o.model) return o;
    o.of = at(*o.model, "levels").get(level);
    o.about = at(catalog, "models").get(family);
    if (!o.of) return o;
    o.fit = text_of(at(*o.of, "fit"), "word");
    o.needed = o.all = number_of(*o.of, "bytes");
    for (const auto& [role, f] : at(*o.model, "files").o) {
        if (text_of(f, "state") == "here") continue;
        o.all += number_of(f, "bytes");
        if (flag_of(f, "needed")) o.needed += number_of(f, "bytes");
    }
    return o;
}

Raw model_json(const Offer& o) {
    return {JsonObject()("id", o.family + "/" + o.level)("family", o.family)("name", text_of(*o.model, "title"))("level", o.level)("number", o.level.substr(std::min<size_t>(6, o.level.size())))("lossless", flag_of(*o.of, "lossless")).str()};
}

Raw speed_of(const Offer& o) {
    const Json none, &s = o.about ? at(at(at(*o.about, "levels"), o.level.c_str()), "speed") : none;
    return {number_of(s, "value") > 0 ? json_text(number_of(s, "value"), 0) : "null"};
}

}  // namespace

std::string first_start(const Json& library, const Json& catalog, const Cards& cards, const std::string& usual, const std::function<std::string()>& needs) {
    const Json& models = at(library, "models");
    std::vector<std::pair<double, std::string>> order;        // of the catalogue
    int levels = 0, families = 0;
    for (const auto& [family, m] : models.o) {
        if (!flag_of(m, "runs")) continue;
        order.emplace_back(number_of(m, "order"), family);
        ++families, levels += static_cast<int>(at(m, "levels").o.size());
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // files that lie here already: the level that a request would load, else the one that lacks least
    JsonObject found;
    double lacks = -1.0;
    for (const auto& [n, family] : order)
        for (const auto& [level, l] : at(models, family.c_str()).get("levels")->o) {
            const std::string state = text_of(l, "state");
            const bool whole = state == "ready";
            if (!whole && state != "part_missing") continue;
            const double missing = whole ? 0.0 : number_of(l, "missing_bytes");
            if (whole ? usual != family + "/" + level : !usual.empty() || (lacks >= 0.0 && missing >= lacks)) continue;
            lacks = missing;
            const Offer o = offer_of(library, catalog, family, level);
            JsonArray parts;
            for (const Json& role : at(l, "missing").a) {
                const Json* f = at(*o.model, "files").get(role.s);
                parts(JsonObject()("title", f ? text_of(*f, "title") : role.s)("role", role.s)("bytes", bytes(f ? number_of(*f, "bytes") : 0.0)));
            }
            found = JsonObject()("level", model_json(o))("complete", whole)("missing", whole ? Raw{"null"} : Raw{parts.str()});
        }

    // the folder that downloads go to
    std::string folder;
    double free = 0.0;
    for (const auto& [path, f] : at(library, "folders").o)
        if (flag_of(f, "models")) folder = path, free = number_of(f, "free");

    // what stands in the way
    JsonObject problem;
    std::vector<std::string> names;
    for (const Card& c : cards.cards) names.push_back(c.name);
    const bool some = std::any_of(cards.cards.begin(), cards.cards.end(), [](const Card& c) { return c.supported; });
    const int driver = std::atoi(cards.driver.c_str());
    const std::string other = !names.empty() ? names.front() : !cards.others.empty() ? cards.others.front() : "";
    if (cards.at > 0.0 && driver > 0 && driver < kDriver) problem("kind", "driver")("installed", cards.driver)("needed", std::to_string(kDriver));
    else if (cards.at > 0.0 && !some) problem("kind", "no_gpu")("found", text_or_null(other.compare(0, 7, "NVIDIA ") == 0 ? other.substr(7) : other));

    Offer best, small;
    if (problem.empty()) {
        for (const auto& [n, family] : order) {
            const std::string level = text_of(at(at(models, family.c_str()), "recommended"), "level");
            const Offer o = level.empty() ? Offer() : offer_of(library, catalog, family, level);
            if (o && o.fit != "too_large" && (!best || (best.fit != "vram" && o.fit == "vram" && best.fit != "ram"))) best = o;
            for (const auto& [name, l] : at(at(models, family.c_str()), "levels").o) {
                const Offer s = offer_of(library, catalog, family, name);
                if (s.fit != "too_large" && (!small || s.needed < small.needed)) small = s;
            }
        }
        if (best && small && (small.needed > 0.7 * best.needed || (small.family == best.family && small.level == best.level))) small = {};
        if (!best && cards.at > 0.0 && families) {
            double vram = 0.0;
            for (const Card& c : cards.cards) vram += c.supported ? static_cast<double>(c.total) : 0.0;
            problem("kind", "nothing_fits")("vram", bytes(vram))("ram", bytes(number_of(at(library, "room"), "ram")))("needs", text_or_null(needs ? needs() : ""));
        }
    }
    if (problem.empty() && found.empty()) {                   // files of another kind: somebody has put them there
        std::map<std::string, int> kinds;
        for (const auto& [path, f] : at(library, "others").o)
            if (const size_t dot = path.rfind('.'); text_of(f, "reason") == "format" && dot != std::string::npos) ++kinds[path.substr(dot)];
        const auto most = std::max_element(kinds.begin(), kinds.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        if (most != kinds.end()) problem("kind", "foreign")("count", most->second)("suffix", most->first);
    }

    JsonObject offer, smaller;
    if (best) {
        JsonArray parts;
        parts(JsonObject()("title", best.level)("role", "model")("bytes", bytes(number_of(*best.of, "bytes"))));
        for (const auto& [role, f] : at(*best.model, "files").o)
            if (text_of(f, "state") != "here") parts(JsonObject()("title", text_of(f, "title"))("role", role)("bytes", bytes(number_of(f, "bytes")))("about", text_or_null(text_of(f, "about")))("optional", !flag_of(f, "needed")));
        const Json none, &about = best.about ? *best.about : none, &license = at(about, "license");
        const bool room = free <= 0.0 || free > best.all;
        offer("level", model_json(best))("gpu", names.empty() ? Raw{"null"} : Raw{json_text(names.front())})("good_at", text_or_null(text_of(about, "good_at")))("fit", text_or_null(text_of(at(*best.of, "fit"), "text")))("fit_word", text_or_null(best.fit))
             ("why", text_or_null(text_of(at(*best.model, "recommended"), "text")))("speed", speed_of(best))("bytes", bytes(best.all))("folder", folder)("free", free > 0.0 ? bytes(free) : Raw{"null"})
             ("after", free > 0.0 && room ? bytes(free - best.all) : Raw{"null"})("short", !room)("license", text_or_null(text_of(license, "name")))("license_page", text_or_null(text_of(license, "url")))("terms", text_or_null(text_of(license, "terms")))("parts", parts);
    }
    if (small) smaller("level", model_json(small))("bytes", bytes(small.all))("fit", text_or_null(text_of(at(*small.of, "fit"), "text")))("speed", speed_of(small));
    const auto or_null = [](const JsonObject& o) { return Raw{o.empty() ? "null" : o.str()}; };
    return JsonObject()("offer", or_null(offer))("smaller", or_null(smaller))("models", families)("levels", levels)("found", or_null(found))("problem", or_null(problem)).str();
}

FirstStart::FirstStart(Board& board, CardsModule& cards, std::function<bool()> ever, std::function<std::string()> usual, std::function<std::string()> needs)
    : board_(board), cards_(cards), ever_(std::move(ever)), usual_(std::move(usual)), needs_(std::move(needs)) {
    board_.on_change({"library", "catalog", "engine"}, [this] { put(); });
    cards_.on_change([this] { put(); });
}

void FirstStart::put() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (board_.get("start") == "null") return;                // for good
    if (ever_()) return board_.put("start", "null");
    Json library, catalog;
    std::string err;
    if (!json_parse(board_.get("library"), library, err) || number_of(library, "looked") == 0.0) return;   // before the first look at the folders nobody knows what is here
    json_parse(board_.get("catalog"), catalog, err);
    board_.put("start", first_start(library, catalog, cards_.now(1e9), usual_(), needs_));
}

}  // namespace bfuzed
