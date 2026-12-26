#pragma once
// What a file is, as its first page tells: to which model it belongs, which part of it it is, which level, and how long it has to be. What a model consists of stands in the catalogue (server/catalog.hpp).
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "server/catalog.hpp"

namespace bfuzed {
inline constexpr const char* kRoleModel = "model";            // the model file; the other roles are those of the catalogue: "ple", "tokenizer", "drafter", "text"

struct FileHead {
    enum Kind {
        Nothing,                                              // nothing that has to do with models
        Model,                                                // the weights of a level
        Part,                                                 // something else that a model needs: `role`
        Format,                                               // a model in another format: `format`
        Newer,                                                // one of ours, in a form that this version does not know
        Unknown,                                              // one of ours, of a model that nobody here knows: `arch`
        Damaged,                                              // one of ours whose head contradicts itself: `why`
    } kind = Nothing;
    std::string family, role;                                 // "qwen4-35b", "ple"
    uint32_t arch = 0;
    uint32_t level = 0;                                       // Model: 659 for BFuzed6.59
    uint64_t bytes = 0;                                       // so long the file has to be; 0: it does not say
    bool ended = false;                                       // its last bytes are there as well: a file may have its full size long before it is whole
    std::string mark;                                         // 64 digits that stand for all of its content (CatalogFile::mark, or the SHA-256 of a small one): the same mark, the same file. Empty: it carries none
    std::string format;                                       // Format: "GGUF"
    std::string why;                                          // Damaged: for the log
};

// Reads the bytes [at, at + n) of a file; false when it cannot.
using ReadAt = std::function<bool(uint64_t at, void* to, size_t n)>;
// `size`: of the file as it is now. Reads a few pages; of a tokenizer all of it. The name helps only where there is nothing to read yet.
FileHead recognise(const ReadAt& read, uint64_t size, const std::string& name, const Catalog& catalog);
// The same without a look inside, for a file that another program still holds shut: by its size, when the catalogue has a file of exactly this one, else by its name.
FileHead guess(uint64_t size, const std::string& name, const Catalog& catalog);

// Whether a look inside is worth it: a model may hide under any name, but not in a file of a few megabytes, and a folder may hold a hundred thousand of those.
bool worth_a_look(const std::string& name, uint64_t size);
// What a browser or a downloader leaves behind until it is done: "x.bfuzed.part", ".crdownload", ".incomplete" ...
bool unfinished_name(const std::string& name);

// Where the weights of a file may lie, from its tables; as CatalogLevel::weights. All 0: it cannot be read.
struct Weights { uint64_t dense = 0, experts = 0, ram = 0; };
Weights weights_of(const ReadAt& read, uint64_t size);

// ---- all of a file ----

struct Stretch { uint64_t at = 0, bytes = 0; };
struct ContentCheck {
    enum Result { Good, Damaged, Unreadable, Stopped, Unknown } result = Unknown;                                         // Unknown: it carries no checksums, and nobody named one
    std::vector<Stretch> damaged;                             // the pieces that are wrong, in order; the whole file when nobody can say where
    uint64_t bytes = 0;                                       // of these
    std::string detail;                                       // the words of the system
};
// Reads the whole file from the drive, around the cache of the system, and compares it with the checksums it carries and with `sha256` (when it is not empty). `progress`: bytes so far; false ends it.
ContentCheck check_content(const std::string& path, const std::string& sha256, const std::function<bool(uint64_t)>& progress);

}  // namespace bfuzed
