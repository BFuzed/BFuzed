#pragma once
// Keeps the catalogue of the models (server/catalog.hpp) for the server: takes the newest one there is, tells the others when there is another one, and makes the topic "catalog" out of it, with what only this
// computer knows: the speed on its own card, the level that suits it, what the user has not seen yet. Asks nobody outside; server/updates.hpp brings what it has fetched.
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "server/catalog.hpp"
#include "server/model_fit.hpp"

namespace bfuzed {
class CatalogKeeper {
public:
    struct Options {
        std::string packaged;                                 // the one that came with the program
        std::string fetched;                                  // where the last one that was fetched is kept
        std::string version;                                  // of this program
        std::string system;                                   // "windows", "linux"
        std::vector<uint32_t> archs = {0, 1};                 // the kinds of model files that its engine runs
    };
    explicit CatalogKeeper(Options opt) : opt_(std::move(opt)), now_(std::make_shared<Catalog>()) {}

    // Questions about this computer, for those who know the answers; they are set while the server is put together. None has to be there; an empty answer: not known.
    struct Computer {
        std::function<std::optional<Room>()> room;            // the memory that a model would find, and the names of the cards
        std::function<std::optional<double>(const std::string& level)> speed;                  // "qwen4-35b/BFuzed6.59": tokens a second of one request, measured here
    } computer;

    // Reads what lies here. `withdrawn`: signing keys that do not count any more. `known`: ids that the user has seen; empty: this is the first start, and nothing is new to him.
    void open(const std::vector<std::string>& withdrawn, const std::set<std::string>& known);
    std::shared_ptr<const Catalog> get() const;               // never null; without any file it is empty

    enum class Offer { Taken, Same, Older, Refused };
    // One that was fetched. Taken: it is in force and kept. Refused: `s` and `err` say why.
    Offer offer(const std::string& file, const std::vector<std::string>& withdrawn, Signature& s, std::string& err);

    bool seen(const std::string& family);                     // the user has opened it; empty: all. False: it was seen before
    std::set<std::string> known() const;                      // to be remembered

    // The topic, without its frame: "models": {...}, and what stands beside it about the catalogue itself.
    std::string models() const;

private:
    bool read(const std::string& path, const std::vector<std::string>& withdrawn, Catalog& out) const;
    std::string speed(const CatalogFamily& f, const CatalogLevel& l, const std::optional<Room>& room) const;

    const Options opt_;
    mutable std::mutex mu_;
    std::shared_ptr<const Catalog> now_;
    std::set<std::string> known_;                             // "qwen4-35b", "qwen4-35b/BFuzed6.59"
};

}  // namespace bfuzed
