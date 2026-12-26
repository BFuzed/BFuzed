#include "server/notes.hpp"

#include <algorithm>
#include <utility>

namespace bfuzed {
namespace {
constexpr double kNoticeStays = 600.0;

const char* word(Note::Rank r) {
    switch (r) {
        case Note::Rank::Broken: return "broken";
        case Note::Rank::Harm: return "harm";
        case Note::Rank::Slow: return "slow";
        case Note::Rank::Waits: return "waits";
        case Note::Rank::News: return "news";
    }
    return "news";
}

bool same(const Note& a, const Note& b) { return a.rank == b.rank && a.kind == b.kind && a.text == b.text && to_json(a.keys).str() == to_json(b.keys).str() && a.error == b.error && a.can_hide == b.can_hide && a.notify == b.notify; }

}  // namespace

JsonArray to_json(const std::vector<Note::Key>& keys) {
    JsonArray list;
    for (const Note::Key& k : keys) {
        JsonObject o;
        o("what", k.what == Note::Key::Go ? "go" : k.what == Note::Key::Call ? "call" : "copy")("text", k.text);
        if (k.what == Note::Key::Go) o("to", k.to);
        else if (k.what == Note::Key::Copy) o("value", k.to);
        else o("path", k.to)("body", Raw{k.body.empty() ? "{}" : k.body});
        list(o);
    }
    return list;
}

void Notes::put(const std::string& id, Note note) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto at = list_.find(id);
        if (at != list_.end() && same(at->second.note, note)) return;
        if (note.notify) notices_[id] = {note.text, note.keys.empty() || note.keys[0].what != Note::Key::Go ? "" : note.keys[0].to, note.keys, false, wall_now()};
        list_[id] = {std::move(note), wall_now(), false};
    }
    show();
}

void Notes::take(const std::string& id) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!list_.erase(id)) return;
    }
    show();
}

void Notes::tell(const std::string& id, const std::string& text, const std::string& to, std::vector<Note::Key> keys, bool silent) {
    const double now = wall_now();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        std::erase_if(notices_, [&](const auto& n) { return now - n.second.at > kNoticeStays; });
        notices_[id + "@" + std::to_string(static_cast<long long>(now))] = {text, to, std::move(keys), silent, now};
    }
    show();
}

std::string Notes::notices() const {
    const std::lock_guard<std::mutex> lock(mu_);
    JsonObject o;
    for (const auto& [id, n] : notices_)
        if (wall_now() - n.at <= kNoticeStays) o(id, JsonObject()("at", n.at)("text", n.text)("to", text_or_null(n.to))("keys", to_json(n.keys))("silent", n.silent));
    return o.str();
}

void Notes::show() {
    JsonObject all;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<const std::pair<const std::string, Entry>*> order;
        for (const auto& e : list_)
            if (!e.second.hidden) order.push_back(&e);
        std::stable_sort(order.begin(), order.end(), [](const auto* a, const auto* b) { return a->second.note.rank != b->second.note.rank ? a->second.note.rank < b->second.note.rank : a->second.at > b->second.at; });
        int n = 0;
        for (const auto* e : order) {
            const Note& x = e->second.note;
            all(e->first, JsonObject()("order", n++)("kind", x.kind)("rank", word(x.rank))("at", e->second.at)("text", x.text)("keys", to_json(x.keys))("error", text_or_null(x.error))("can_hide", x.can_hide)("notify", x.notify));
        }
    }
    board_.put("notes", all.str());
}

std::vector<Route> Notes::routes() {
    return {{"POST", "/v1/notes/hide", Right::Manage, [this](Asked& a) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            const auto at = list_.find(a.text("id"));
            if (at == list_.end()) return a.refuse(404, "not_here", "This note has gone already.", "id");
            if (!at->second.note.can_hide) return a.refuse(409, "stays", "This note stays until its cause is gone.", "id");
            at->second.hidden = true;
        }
        show();
        a.reply("{}");
    }}};
}

}  // namespace bfuzed
