#include "server/catalog_keeper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "server/model_files.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace {
// "NVIDIA GeForce RTX 5090" is the RTX 5090. A laptop's is another card, and keeps its name.
std::string short_name(std::string s) {
    for (const std::string_view w : {"NVIDIA ", "GeForce "})
        if (s.rfind(w, 0) == 0) s.erase(0, w.size());
    return s;
}

std::string percent(double share) {
    char b[24];
    std::snprintf(b, sizeof(b), "%.1f %%", std::floor(share * 1000.0 + 0.5 + 1e-9) / 10.0);                         // halves up, as everybody rounds
    return b;
}

std::string number_of(const CatalogLevel& l) { return l.id.rfind("BFuzed", 0) == 0 ? l.id.substr(6) : l.id; }

}  // namespace

bool CatalogKeeper::read(const std::string& path, const std::vector<std::string>& withdrawn, Catalog& out) const {
    std::string text, err;
    Signature s;
    return read_whole(path, text, err) == FileRead::Yes && read_catalog(text, opt_.version, opt_.archs, withdrawn, out, s, err);
}

void CatalogKeeper::open(const std::vector<std::string>& withdrawn, const std::set<std::string>& known) {
    Catalog a, b;
    read(opt_.packaged, withdrawn, a);
    read(opt_.fetched, withdrawn, b);
    const std::lock_guard<std::mutex> lock(mu_);
    now_ = std::make_shared<const Catalog>(b.serial > a.serial ? std::move(b) : std::move(a));
    known_ = known;
    if (known_.empty())
        for (const CatalogFamily& f : now_->families) {
            known_.insert(f.id);
            for (const CatalogLevel& l : f.levels) known_.insert(f.id + "/" + l.id);
        }
}

std::shared_ptr<const Catalog> CatalogKeeper::get() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return now_;
}

CatalogKeeper::Offer CatalogKeeper::offer(const std::string& file, const std::vector<std::string>& withdrawn, Signature& s, std::string& err) {
    Catalog c;
    if (!read_catalog(file, opt_.version, opt_.archs, withdrawn, c, s, err)) return Offer::Refused;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (c.serial == now_->serial) return Offer::Same;
        if (c.serial < now_->serial) return Offer::Older;
        now_ = std::make_shared<const Catalog>(std::move(c));
    }
    std::string none;
    write_whole(opt_.fetched, file, none);                    // in force all the same when it cannot be kept
    return Offer::Taken;
}

bool CatalogKeeper::seen(const std::string& family) {
    const std::lock_guard<std::mutex> lock(mu_);
    const size_t before = known_.size();
    for (const CatalogFamily& f : now_->families) {
        if (!family.empty() && f.id != family) continue;
        known_.insert(f.id);
        for (const CatalogLevel& l : f.levels) known_.insert(f.id + "/" + l.id);
    }
    return known_.size() != before;
}

std::set<std::string> CatalogKeeper::known() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return known_;
}

// ---- for this computer ----

std::string CatalogKeeper::speed(const CatalogFamily& f, const CatalogLevel& l, const std::optional<Room>& room) const {
    std::vector<std::string> cards;
    if (room)
        for (const Room::Card& c : room->cards) cards.push_back(short_name(c.name));
    if (computer.speed)
        if (const std::optional<double> v = computer.speed(f.id + "/" + l.id)) return JsonObject()("value", *v, 1)("measured", true)("gpu", text_or_null(cards.empty() ? "" : cards[0])).str();
    // the project has measured on the same card, as many of them. Nothing is worked out from another one
    const bool alike = !cards.empty() && std::all_of(cards.begin(), cards.end(), [&](const std::string& c) { return c == cards[0]; });
    const CatalogSpeed* found = nullptr;
    for (const CatalogSpeed& s : l.speeds)
        if (alike && s.kind == f.main_speed && s.gpu == cards[0] && s.gpus == static_cast<int>(cards.size()) && (!found || s.system == opt_.system)) found = &s;
    return found ? JsonObject()("value", found->tokens_s, 1)("measured", false)("gpu", found->gpu).str() : "null";
}

std::string CatalogKeeper::models() const {
    const std::shared_ptr<const Catalog> c = get();
    const std::set<std::string> known = this->known();
    const std::optional<Room> room = computer.room ? computer.room() : std::nullopt;
    JsonObject models;
    int order = 0;
    for (const CatalogFamily& f : c->families) {
        Recommended best;                                     // the level that is offered first
        if (room) {
            std::vector<Fit> fits;
            for (const CatalogLevel& l : f.levels) fits.push_back(fit({l.weights.dense, l.weights.experts, l.weights.ram}, *room));
            best = recommend(f, fits, *room);
        }
        JsonObject levels, files, kinds;
        bool fresh = !known.count(f.id);
        int n = 0;
        for (const CatalogLevel& l : f.levels) {
            const bool level_fresh = !known.count(f.id + "/" + l.id);
            fresh = fresh || level_fresh;
            const bool runs = f.runs && (l.needs.empty() || compare_versions(opt_.version, l.needs) >= 0);
            levels(l.id, JsonObject()("order", n)("number", number_of(l))("bytes", l.bytes)("lossless", l.lossless)("needs", text_or_null(runs ? "" : l.needs.empty() ? f.needs : l.needs))("runs", runs)("about", text_or_null(l.about))(
                             "kld", l.kld ? Raw{json_text(*l.kld, 7)} : Raw{"null"})("top1", l.top1 ? Raw{json_text(*l.top1, 5)} : Raw{"null"})("match", text_or_null(l.lossless ? "lossless" : l.top1 ? percent(*l.top1) : ""))(
                             "speed", Raw{speed(f, l, room)})("recommended", text_or_null(n == best.level ? best.text : ""))("fresh", level_fresh));
            ++n;
        }
        n = 0;
        std::map<std::string, int> roles;                     // a second file of one kind is told apart: "ple", "ple_2"
        for (const CatalogFile& x : f.files) {
            if (x.role == "text") continue;
            const int k = ++roles[x.role];
            files(k == 1 ? x.role : x.role + "_" + std::to_string(k), JsonObject()("order", n++)("title", x.title)("about", text_or_null(x.about))("help", text_or_null(x.help))(
                             "need", x.need == CatalogFile::Need::Always ? "always" : x.need == CatalogFile::Need::Optional ? "optional" : "with first")("bytes", x.bytes));
        }
        for (const auto& [k, v] : f.speed_kinds) kinds(k, v);
        const std::string terms_url = f.license.terms_file.empty() ? "" : c->hub + "/" + f.repository + "/blob/" + f.revision + "/" + f.license.terms_file;
        models(f.id, JsonObject()("order", order++)("title", f.title)("maker", f.maker)("page", text_or_null(f.page))("good_at", f.good_at)("memory", f.memory)("about", f.about)("can", f.can)("context", f.context)("needs", text_or_null(f.runs ? "" : f.needs))(
                         "runs", f.runs)("fresh", fresh)("license", JsonObject()("name", f.license.name)("url", text_or_null(f.license.url))("terms", text_or_null(f.license.terms))("terms_url", text_or_null(terms_url)))(
                         "closeness", text_or_null(f.closeness))("speed_kinds", kinds)("main_speed", text_or_null(f.main_speed))("files", files)("levels", levels));
    }
    return models.str();
}

}  // namespace bfuzed
