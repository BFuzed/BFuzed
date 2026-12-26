#include "server/model_fit.hpp"

#include <algorithm>

#include "server/catalog.hpp"
#include "server/library_parts.hpp"
#include "server/model_files.hpp"

namespace bfuzed {
namespace {
// The figures stand for what the engine's own plan of a start (memory/forecast.hpp) comes to on computers of every size; that one needs the model file, and this one is asked before there is any.
//
// What a card holds beside the weights: the draft model, working memory, a conversation of usual length, and what stays free.
constexpr uint64_t kBeside = 4'300'000'000, kBesideSecond = 2'500'000'000;
constexpr uint64_t kLeastExperts = 700'000'000;               // of a mixture of experts: with less on the card nothing moves
constexpr uint64_t kLeastDense = 1'900'000'000;               // of a dense one, or this share of it: two pieces that take turns, and a part that stays
constexpr double kLeastShare = 0.105;
// RAM beside the word tables: the engine itself, and of a mixture of experts the places through which experts change between RAM and card.
constexpr uint64_t kEngineExperts = 6'500'000'000, kPlaces = 3'000'000'000, kEngineDense = 300'000'000;
constexpr double kLocked = 0.94;                              // of the RAM that may be locked for a card: the rest is others' and the engine's own
constexpr uint64_t kDesktop = 1'500'000'000;                  // VRAM that a system with its windows holds
#ifdef _WIN32
constexpr uint64_t kSystem = 1'100'000'000;                   // of a card, what Windows and its driver never give to one program, however little else runs
#else
constexpr uint64_t kSystem = 0;
#endif
constexpr uint64_t kCardStep = 64u << 20, kRamStep = 512u << 20;
constexpr uint64_t kMuch = 2'000'000'000, kMuchRam = 4'000'000'000;                         // more than a desktop holds: that is another program

uint64_t less(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

uint64_t ram_room(const Room& r) { return less(r.ram, std::clamp<uint64_t>(r.ram_total / 20, 1'600'000'000, 8'600'000'000)); }                         // the engine leaves 5 % of the RAM to others

std::string gigabytes(uint64_t bytes) { return std::to_string((bytes + (1ull << 29)) >> 30) + " GB"; }                                          // of memory, as a card and a computer are sold

}  // namespace

Room calm(const Room& now) {
    Room r = now;
    for (Room::Card& c : r.cards) c.free = std::min(std::max(c.free, less(c.total, kDesktop)), less(c.total, kSystem)) / kCardStep * kCardStep;
    r.ram = std::max(r.ram, less(r.ram_total, std::clamp<uint64_t>(r.ram_total * 3 / 20, 4'000'000'000, 10'000'000'000))) / kRamStep * kRamStep;
    return r;
}

uint64_t card_room(const Room& now) {
    const Room room = calm(now);
    if (room.cards.empty()) return 0;
    return less(room.cards[0].free, kBeside) + (room.cards.size() > 1 ? less(room.cards[1].free, kBesideSecond) : 0);
}

namespace {
Fit lies(const Weights& w, const Room& room) {
    Fit f;
    const uint64_t all = w.dense + w.experts;
    if (room.cards.empty() || !room.cards[0].total || !all) return f;
    f.known = true;
    const bool dense = !w.experts;
    f.card = std::min(all, less(room.cards[0].free, kBeside));
    if (room.cards.size() > 1) f.second = std::min(all - f.card, less(room.cards[1].free, kBesideSecond));
    const uint64_t rest = all - f.card - f.second, own = w.ram + (dense ? kEngineDense : kEngineExperts);                                                  // the word tables are in RAM in any case
    uint64_t ram = less(ram_room(room), own);
    if (room.lock) ram = std::min(ram, less(static_cast<uint64_t>(kLocked * static_cast<double>(room.lock)), dense ? 0 : kPlaces));
    f.ram = std::min(rest, ram);
    f.drive = rest - f.ram;
    if (f.drive < all / 100) f.ram = rest, f.drive = 0;       // less than anybody can tell beforehand
    f.percent = rest ? std::min(99, static_cast<int>(100.0 * static_cast<double>(f.card + f.second) / static_cast<double>(all) + 0.5)) : 100;
    const uint64_t least = dense ? std::max(kLeastDense, static_cast<uint64_t>(kLeastShare * static_cast<double>(all))) : w.dense + kLeastExperts;
    const bool fits = f.card >= std::min(all, least) && ram_room(room) >= own - (dense ? 0 : kEngineExperts - kPlaces) && !(dense && f.drive);
    if (!fits) f.word = "too_large", f.text = "Too large for this computer";
    else if (f.drive) f.word = "drive", f.text = shelf::size_words(f.drive) + " from disk: very slow";
    else if (f.ram) f.word = "ram", f.text = std::to_string(f.percent) + " % in VRAM, rest in RAM: " + (!dense && f.percent >= 15 ? "still fast" : "slower");
    else f.word = "vram", f.text = "Fits in VRAM";
    return f;
}

}  // namespace

Fit fit(const Weights& w, const Room& room) { return lies(w, calm(room)); }

std::string in_the_way(const Room& now, const std::vector<Weights>& levels) {
    const Room then = calm(now);
    if (std::all_of(levels.begin(), levels.end(), [&](const Weights& w) { return lies(w, now).word == lies(w, then).word; })) return {};
    uint64_t held = 0, missing = 0;
    for (size_t i = 0; i < now.cards.size() && i < 2; ++i) held += less(now.cards[i].total, now.cards[i].free), missing += less(then.cards[i].free, now.cards[i].free);
    const bool card = missing > kMuch, ram = less(then.ram, now.ram) > kMuchRam;
    if (!card && !ram) return {};
    const std::string much = gigabytes(less(now.ram_total, now.ram)) + " of RAM";
    return "Other programs hold " + (card ? gigabytes(held) + " of VRAM" + (ram ? " and " + much : "") : much) + " now. The figures are for a " + (ram ? "computer with nothing else running." : "free GPU.");
}

Recommended recommend(const CatalogFamily& family, const std::vector<Fit>& fits, const Room& room) {
    Recommended r;
    uint64_t total = 0;
    for (size_t i = 0; i < room.cards.size() && i < 2; ++i) total += room.cards[i].total;
    if (!total || fits.size() != family.levels.size() || !family.runs) return r;
    const bool dense = std::all_of(family.levels.begin(), family.levels.end(), [](const CatalogLevel& l) { return l.weights.experts == 0; });
    const auto index = [&](const std::string& id) {
        for (size_t i = 0; i < family.levels.size(); ++i)
            if (family.levels[i].id == id) return static_cast<int>(i);
        return -1;
    };
    // The catalogue's own advice, as long as it holds with what is free here: of a dense model only a level that fits is fast.
    for (const CatalogFamily::Recommended& x : family.recommended) {
        const int i = index(x.level);
        if (i < 0 || x.vram_bytes > total || !fits[static_cast<size_t>(i)].runs()) continue;
        if (dense && fits[static_cast<size_t>(i)].word != "vram") continue;
        r.level = i;
        break;
    }
    if (r.level < 0)
        for (size_t i = 0; i < fits.size(); ++i)              // the levels stand from the largest to the smallest
            if (fits[i].known && fits[i].runs()) r.level = static_cast<int>(i);
    if (r.level < 0) return r;
    const size_t at = static_cast<size_t>(r.level);
    const Fit& f = fits[at];
    const bool closer = std::any_of(fits.begin(), fits.begin() + r.level, [](const Fit& x) { return x.word == "vram"; });
    if (f.word == "drive") r.text = "The smallest. A part of it is read from the disk.";
    else if (f.word == "vram") r.text = closer ? "Fits in your VRAM, with room for a long context." : "The closest to the original that fits in your VRAM.";
    else r.text = dense ? "The smallest. A part of it lies in RAM." : "The fastest here, and close to the original.";
    return r;
}

}  // namespace bfuzed
