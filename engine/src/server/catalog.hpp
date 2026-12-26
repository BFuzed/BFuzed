#pragma once
// The catalogue of the models: which there are, which files each one needs, how large they are and how close to the original. It is one signed file of the project (util/signature.hpp); this program brings the one of
// its day along and keeps the last one that it has fetched. What is not signed is never used, and an older one never takes the place of a newer one.
//
// A catalogue may be newer than the program that reads it: members it does not know are passed over, and an entry that it cannot understand is left out and counted, the others stay.
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "util/signature.hpp"

namespace bfuzed {
struct CatalogFile {                                          // what belongs to every level of a family
    enum class Need {
        Always,                                               // no level runs without it
        Optional,
        WithFirst,                                            // small, comes along with the first level
    };
    std::string name, role;                                   // role: "ple", "drafter", "tokenizer", "text"; one that this program does not know is still a file that is needed or not
    Need need = Need::Always;
    std::string title, about, help;                           // for people: "PLE", one sentence, the longer words behind the question mark
    uint64_t bytes = 0;
    std::string sha256;
    std::string mark;                                         // 64 digits that lie in the file itself and stand for all of its content (serve/model_files.hpp): so a newer file is told from this one without reading it. Empty: not told
};

struct CatalogSpeed {                                         // measured by the project
    std::string gpu, system, kind;                            // "RTX 5090", "windows" / "linux", one of CatalogFamily::speed_kinds
    int gpus = 1;
    double ram_gb = 0.0;                                      // 0: not told
    double tokens_s = 0.0;
};

struct CatalogLevel {
    std::string id, file, sha256, mark, about;                // id: "BFuzed6.59"; mark: as CatalogFile::mark
    std::string needs;                                        // the oldest version of the program that can run it
    uint64_t bytes = 0;
    double bits = 0.0;
    bool lossless = false;
    std::optional<double> kld, top1;                          // against the lossless level; top1: 0 to 1
    struct {
        uint64_t dense = 0, experts = 0, ram = 0;             // bytes that belong on the cards; that may lie on the cards, in RAM or on the drive; that always stay in RAM. All 0: not told
    } weights;
    std::vector<CatalogSpeed> speeds;
};

struct CatalogFamily {
    std::string id, title, name, maker, page;                 // "qwen4-35b", "Qwen 4 35B", "Qwen4-35B-A3B", "Qwen", the address of its page
    std::string api;                                          // its name in the API, as the catalogue says it: "qwen4-35b" (names::of_model has the last word)
    uint32_t arch = 0;                                        // the number in the head of its model files
    std::string needs;                                        // the oldest version of the program that can run it
    bool runs = false;                                        // this one can: it knows the arch and is not older than `needs`
    std::string repository, revision, folder;                 // on the hub, at this commit; the name of its folder below Models/
    std::string good_at, memory, about;                       // one line; how it behaves with little VRAM; two or three sentences
    std::vector<std::string> can;                             // "Reasoning", "Tools", "Vision"
    int64_t context = 0;
    struct {
        std::string name, file, url, terms, terms_file;       // terms: what has to be said beyond the name; empty: nothing
    } license;
    std::vector<CatalogFile> files;
    std::vector<CatalogLevel> levels;                         // the closest to the original first
    std::string closeness;                                    // how kld and top1 were measured
    std::map<std::string, std::string> speed_kinds;           // what was measured, in words
    std::string main_speed;                                   // the kind that stands in a list
    struct Recommended { uint64_t vram_bytes = 0; std::string level; };
    std::vector<Recommended> recommended;                     // the first one whose VRAM (of all cards together) the computer has

    const CatalogLevel* level(const std::string& which) const;                              // by its id; null: there is none
    // Where the hub has a file of this family, at the commit of the catalogue.
    std::string url(const std::string& hub, const std::string& file) const;
};

struct Catalog {
    int serial = 0;                                           // counts up with every new one; 0: there is none
    std::string date, hub, moved_to, key;                     // moved_to: where the next one is to be fetched, when the project has moved; key: what it was signed with
    std::vector<std::string> withdrawn_keys;
    std::vector<CatalogFamily> families;
    int left_out = 0;                                         // entries that this program does not understand: a newer one shows them

    const CatalogFamily* family(const std::string& id) const;                              // null: there is none
};

// The text of a signed file to a catalogue. `version`: of this program, `archs`: the kinds of model files its engine runs. False with `err`, a sentence for the user; `s` tells more about the signature.
bool read_catalog(const std::string& file, const std::string& version, const std::vector<uint32_t>& archs, const std::vector<std::string>& withdrawn, Catalog& out, Signature& s, std::string& err);

// "1.10.0" is newer than "1.9.3": -1, 0, 1. Whatever is no number counts as 0.
int compare_versions(const std::string& a, const std::string& b);

}  // namespace bfuzed
