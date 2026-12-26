// The library's answers in the forms for the page (docs/api.md): lists of things are objects by their name, with `order`; what is not known is null.
#include "server/library_parts.hpp"
#include "server/model_names.hpp"

#include <cstring>

#include "product.hpp"
#include "util/json_out.hpp"

namespace bfuzed {
using namespace shelf;

namespace {
std::optional<uint64_t> known(uint64_t v) { return v ? std::optional<uint64_t>(v) : std::nullopt; }                       // 0: not known

JsonObject file_json(const FileInfo& f, int order) {
    JsonObject o;
    if (order >= 0) o("order", order);
    o("title", f.title)("about", f.about)("help", text_or_null(f.help))("needed", f.needed)("name", text_or_null(f.name))("state", word(f.state))("text", f.text)("by", word(f.by));
    o("path", text_or_null(f.path))("folder", text_or_null(f.folder))("bytes", known(f.bytes));
    o("have", f.state == FileState::Copying || f.state == FileState::Incomplete ? std::optional<uint64_t>(f.have) : std::nullopt)("damaged", known(f.damaged))("newer", f.newer);
    if (f.chosen) o("chosen", JsonObject()("path", f.chosen->path)("state", word(f.chosen->state))("text", f.chosen->text)("found", text_or_null(f.chosen->found)));
    else o("chosen", nullptr);
    JsonObject copies;
    for (const OtherCopy& c : f.copies) copies(c.path, JsonObject()("folder", c.folder)("bytes", c.bytes));
    return o("copies", copies)("slow", text_or_null(f.slow));
}

JsonObject other_json(const OtherFile& f, int order) { return JsonObject()("order", order)("path", f.path)("name", f.name)("folder", f.folder)("bytes", f.bytes)("reason", f.reason)("text", f.text); }

// What every answer begins with.
JsonObject answer(const Refusal& why, const std::string& text) { return JsonObject()("ok", !why)("reason", text_or_null(why.reason))("text", why ? why.text : text); }

JsonArray doomed(const std::vector<DeletePlan::File>& files) {
    JsonArray a;
    for (const DeletePlan::File& f : files) a(JsonObject()("path", f.path)("title", f.title)("role", f.role)("bytes", f.bytes)("outside", f.outside));
    return a;
}

bool same_place(const FileInfo& a, const FileInfo& b) { return a.path == b.path && a.state == b.state && a.by == b.by; }

const Room* room_of(const Beside& more) { return more.room && !more.room->cards.empty() ? &*more.room : nullptr; }

struct Best { std::string level, text; };
Best best_of(const ModelInfo& m, const Beside& more) {
    const Room* const room = room_of(more);
    const CatalogFamily* const family = more.catalog ? more.catalog->family(m.id) : nullptr;
    if (!room || !family) return {};
    std::vector<Fit> listed;
    for (const LevelInfo& l : m.levels)
        if (l.listed) listed.push_back(fit(l.weights, *room));
    const Recommended r = recommend(*family, listed, *room);
    return r.level < 0 ? Best{} : Best{family->levels[static_cast<size_t>(r.level)].id, r.text};
}

JsonObject model_json(const ModelInfo& m, int order, const Beside& more) {
    const Room* const room = room_of(more);
    // The files of the model are those that most of its levels here take: a level says only what is different for it.
    const LevelInfo* main = nullptr;
    for (const LevelInfo& l : m.levels)
        if (!main || (l.here() && !main->here()) || (l.ready() && !main->ready())) main = &l;
    JsonObject levels, parts;
    int n = 0;
    for (const LevelInfo& l : m.levels) {
        const Fit f = room ? fit(l.weights, *room) : Fit{};
        JsonObject o, own;
        o("order", n++)("title", l.title)("api", l.api)("number", names::number_of(l.id))("lossless", l.lossless)("listed", l.listed)("bytes", known(l.model().bytes))("state", word(l.state))("text", l.text)("missing", l.missing)("missing_bytes", l.missing_bytes);
        if (l.model().state == FileState::Missing) o("file", nullptr);
        else o("file", file_json(l.model(), -1));
        for (size_t i = 1; l.here() && i < l.files.size(); ++i)
            if (i >= main->files.size() || !same_place(l.files[i], main->files[i])) own(l.files[i].role, file_json(l.files[i], static_cast<int>(i) - 1));
        if (own.empty()) o("files", nullptr);
        else o("files", own);
        if (f.known) o("fit", JsonObject()("word", f.word)("text", f.text)("percent", f.percent)("card", f.card)("second", f.second)("ram", f.ram)("drive", f.drive));
        else o("fit", nullptr);
        if (more.level) more.level(level_id(m.id, l.id), o);
        levels(l.id, o);
    }
    for (size_t i = 1; main && i < main->files.size(); ++i) parts(main->files[i].role, file_json(main->files[i], static_cast<int>(i) - 1));
    JsonObject o;
    o("order", order)("title", m.title)("api", m.api)("here", m.here())("bytes", m.bytes)("runs", m.runs)("needs", text_or_null(m.needs))("text", m.text)("levels", levels)("files", parts);
    const Best best = best_of(m, more);
    if (!best.level.empty()) return o("recommended", JsonObject()("level", best.level)("text", best.text));
    return o("recommended", nullptr);
}

}  // namespace

Advice advice(const ModelInfo& m, const Beside& more) {
    Advice a;
    a.best = best_of(m, more).level;
    const LevelInfo *fits = nullptr, *smallest = nullptr;
    for (const LevelInfo& l : m.levels) {                     // the largest first
        if (!l.ready() || !m.runs) continue;
        if (l.id == a.best) return a.here = a.best, a;
        if (const Room* const room = room_of(more); !fits && room && fit(l.weights, *room).word == "vram") fits = &l;
        smallest = &l;
    }
    if (fits || smallest) a.here = (fits ? fits : smallest)->id;
    return a;
}

std::string to_json(const Picture& p, const Beside& more) {
    JsonObject models, folders, chosen, others;
    int n = 0;
    for (const ModelInfo& m : p.models) models(m.id, model_json(m, n++, more));
    n = 0;
    for (const FolderInfo& f : p.folders)
        folders(f.path, JsonObject()("order", n++)("models", f.models)("fixed", f.fixed)("state", word(f.state))("text", f.text)("levels", f.levels)("parts", f.parts)("bytes", f.bytes)("drive", f.drive)("free", f.free)("watched", f.watched));
    n = 0;
    for (const ChosenFile& c : p.chosen)
        chosen(c.path, JsonObject()("order", n++)("model", text_or_null(c.family))("role", c.role)("level", text_or_null(c.level))("title", c.title)("fixed", c.fixed)("state", word(c.state))("text", text_or_null(c.text)));
    n = 0;
    for (const OtherFile& f : p.others) others(f.path, other_json(f, n++));
    JsonObject o;
    o("looked", p.looked > 0.0 ? std::optional<double>(p.looked) : std::nullopt)("copying", p.copying)("levels", p.levels)("bytes", p.bytes);
    if (const Room* const room = room_of(more)) {
        std::vector<Weights> all;
        for (const ModelInfo& m : p.models)
            for (const LevelInfo& l : m.levels) all.push_back(l.weights);
        o("room", JsonObject()("card", room->cards[0].name)("cards", std::min<size_t>(room->cards.size(), 2))("vram", card_room(*room))("ram", calm(*room).ram)("busy", text_or_null(in_the_way(*room, all))));
    } else {
        o("room", nullptr);
    }
    return o("models", models)("folders", folders)("chosen", chosen)("others", others)("jobs", Raw{to_json(more.jobs)}).str();
}

std::string to_json(const Refreshed& r) { return JsonObject()("text", r.text)("came", r.came)("gone", r.gone)("silent", r.silent).str(); }

std::string to_json(const Added& a) {
    JsonArray levels, parts, others;
    for (const Added::Level& l : a.levels) {
        JsonArray files;
        for (const FileInfo& f : l.files) files(file_json(f, -1)("role", f.role));
        levels(JsonObject()("model", level_id(l.family, l.id))("family", l.family)("level", l.id)("title", l.title)("state", word(l.state))("text", l.text)("files", files)("now", l.now));
    }
    for (const FileInfo& f : a.parts) parts(file_json(f, -1)("role", f.role));
    int n = 0;
    for (const OtherFile& f : a.others) others(other_json(f, n++));
    return answer(a.why, a.text)("path", a.path)("folder", a.folder)("listed", a.listed)("stopped", a.stopped)("levels", levels)("parts", parts)("others", others).str();
}

std::string to_json(const DeletePlan& p) { return answer(p.why, {})("files", doomed(p.files))("drive", p.drive)("bytes", p.bytes)("frees", p.frees)("loaded", p.loaded)("breaks", p.breaks)("spare", doomed(p.spare)).str(); }

std::string to_json(const MovePlan& p) { return answer(p.why, {})("files", doomed(p.files))("folder", p.folder)("bytes", p.bytes)("seconds", p.seconds)("free", p.free)("loaded", p.loaded).str(); }

std::string to_json(const std::vector<JobStatus>& jobs) {
    JsonObject all;
    int n = 0;
    for (const JobStatus& j : jobs) {
        JsonObject o;
        o("order", n++)("kind", j.kind == JobStatus::Move ? "move" : "verify")("title", j.title)("path", j.path)("to", text_or_null(j.to))("state", word(j.state))("reason", text_or_null(j.reason))("text", j.text)("bytes", j.bytes)("done", j.done);
        all(j.id, o("speed", j.speed, 0)("left", j.left)("damaged", known(j.damaged))("added", j.added)("ended", j.ended > 0.0 ? std::optional<double>(j.ended) : std::nullopt));
    }
    return all.str();
}

std::string to_json(const Browsed& b) {
    JsonArray files, drives;
    for (const Browsed::File& f : b.files) files(JsonObject()("name", f.name)("bytes", f.bytes)("text", f.text)("fits", f.fits));
    for (const Browsed::Drive& d : b.drives) drives(JsonObject()("path", d.path)("name", d.name)("free", d.free)("away", d.away));
    return answer(b.why, {})("path", b.path)("up", text_or_null(b.up))("picked", text_or_null(b.picked))("folders", b.folders)("files", files)("others", b.others)("drives", drives).str();
}

}  // namespace bfuzed
