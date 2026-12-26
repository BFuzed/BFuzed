// What a file is (server/model_files.hpp).
#include "server/model_files.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <string_view>

#include "bfuzed_format.hpp"
#include "chat_format.hpp"
#include "server/download_sum.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
constexpr size_t kPage = 4096;
constexpr uint64_t kMostEntries = 1u << 20;                   // of a table
constexpr uint64_t kMostSums = 64u << 20;                     // bytes of the block of checksums
constexpr uint64_t kMostBytes = 1ull << 46;                   // of a file: what is above comes from a damaged head
constexpr uint64_t kSmallModel = 64u << 20;                   // no model file is smaller
constexpr uint64_t kLeastWords = 100u << 10, kMostWords = 64u << 20;                       // bytes of a tokenizer
constexpr uint64_t kMostTensorNames = 1u << 20;               // bytes of the head of a safetensors file that is read: a drafter has 9 KB of it, a large model several MB

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool ends(std::string_view s, std::string_view with) { return s.size() >= with.size() && s.substr(s.size() - with.size()) == with; }
bool begins(std::string_view s, std::string_view with) { return s.substr(0, with.size()) == with; }
bool all_zero(const uint8_t* p, size_t n) { return std::all_of(p, p + n, [](uint8_t b) { return b == 0; }); }

const CatalogFamily* family_of(const Catalog& c, uint32_t arch) {
    for (const CatalogFamily& f : c.families)
        if (f.arch == arch) return &f;
    return nullptr;
}

uint32_t number_of(const CatalogLevel& l) { return l.lossless ? kLevelLossless : static_cast<uint32_t>(l.bits * 100.0 + 0.5); }

FileHead part_of(const CatalogFamily& f, const std::string& role, uint64_t bytes) {
    FileHead h;
    h.kind = FileHead::Part;
    h.family = f.id;
    h.arch = f.arch;
    h.role = role;
    h.bytes = bytes;
    return h;
}
FileHead level_of(const CatalogFamily& f, uint32_t level, uint64_t bytes) {
    FileHead h = part_of(f, kRoleModel, bytes);
    h.kind = FileHead::Model;
    h.level = level;
    return h;
}
FileHead damaged(FileHead h, const char* why) {
    h.kind = FileHead::Damaged;
    h.why = why;
    return h;
}
FileHead format(const char* name) {
    FileHead h;
    h.kind = FileHead::Format;
    h.format = name;
    return h;
}

// The entry of the catalogue whose file has exactly this size. Sizes of many gigabytes to the byte are as good as a name; two entries that share one are no answer.
FileHead of_this_size(uint64_t size, const Catalog& catalog) {
    FileHead found;
    int hits = 0;
    if (size < kLeastWords) return found;
    for (const CatalogFamily& f : catalog.families) {
        for (const CatalogFile& p : f.files)
            if (p.bytes == size && ++hits) found = part_of(f, p.role, size);
        for (const CatalogLevel& l : f.levels)
            if (l.bytes == size && ++hits) found = level_of(f, number_of(l), size);
    }
    return hits == 1 ? found : FileHead{};
}

// ---- files of ours ----

// Several names of tensors from the beginning of the table: a model file begins with its word tables, whatever model it is of.
bool names_a_model(const std::vector<BFuzedDenseEntry>& first) {
    return std::any_of(first.begin(), first.end(), [](const BFuzedDenseEntry& e) {
        const std::string_view name(e.name, strnlen(e.name, sizeof e.name));
        return begins(name, "lm_head") || (begins(name, "model.") && name.find("embed_tokens") != std::string_view::npos);
    });
}

template <class Entry>
bool read_table(const ReadAt& read, uint64_t size, uint64_t at, uint64_t count, std::vector<Entry>& out) {
    if (at > size || count * sizeof(Entry) > size - at) return false;
    out.resize(static_cast<size_t>(count));
    return out.empty() || read(at, out.data(), out.size() * sizeof(Entry));
}

// Of a file without checksums: where its last tensor ends.
uint64_t end_of_tensors(const ReadAt& read, uint64_t size, const BFuzedHeader& h) {
    std::vector<BFuzedExpertEntry> experts;
    std::vector<BFuzedDenseEntry> tensors;
    if (!read_table(read, size, h.expert_table_offset, uint64_t{h.n_expert_layers} * h.n_experts_per_layer, experts) || !read_table(read, size, h.dense_table_offset, h.n_dense_tensors, tensors)) return 0;
    uint64_t end = 0;
    for (const BFuzedExpertEntry& e : experts) end = std::max(end, e.file_offset + e.total_bytes);
    for (const BFuzedDenseEntry& e : tensors) end = std::max(end, e.file_offset + e.byte_len);
    return end < kMostBytes ? end : 0;
}

bool last_page_is_there(const ReadAt& read, uint64_t bytes) {   // room that was taken beforehand reads as zeros
    std::array<uint8_t, kPage> page;
    return bytes >= kPage && read(bytes - kPage, page.data(), kPage) && !all_zero(page.data(), kPage);
}

FileHead model_file(const ReadAt& read, uint64_t size, const uint8_t* page, const std::string& name, const Catalog& catalog) {
    if (size < kPage) {                                       // not even the head is there
        FileHead g = guess(0, name, catalog);
        if (g.kind != FileHead::Nothing) return g;
        return damaged(g, "it is shorter than its head");
    }
    BFuzedHeader h;
    std::memcpy(&h, page, sizeof h);
    FileHead f;
    f.role = kRoleModel;
    f.arch = h.version >= kFormatVersionArch ? h.arch : kArchQwen4Moe35b;
    const CatalogFamily* const family = family_of(catalog, f.arch);
    if (family) f.family = family->id;
    if (h.version == 0 || h.version > 0xffff) return damaged(f, "its head names no version of the format");
    if (h.version > kFormatVersionArch) { f.kind = FileHead::Newer; return f; }

    const uint64_t experts = uint64_t{h.n_expert_layers} * h.n_experts_per_layer, tensors = h.n_dense_tensors;
    if (!tensors || tensors > kMostEntries || experts > kMostEntries) return damaged(f, "its head names tables that cannot be");
    if (h.expert_table_offset < kPage || h.dense_table_offset < kPage || h.expert_table_offset > kMostBytes || h.dense_table_offset > kMostBytes) return damaged(f, "its tables lie where nothing can lie");
    const uint64_t tables = std::max(h.expert_table_offset + experts * sizeof(BFuzedExpertEntry), h.dense_table_offset + tensors * sizeof(BFuzedDenseEntry));
    if (h.sums_offset || h.sums_bytes) {
        if (h.sums_offset % kPage || h.sums_offset < tables || h.sums_offset > kMostBytes || h.sums_bytes < sizeof(F16SumHeader) + 32 || h.sums_bytes > kMostSums) return damaged(f, "its head puts the checksums where they cannot be");
        f.bytes = h.sums_offset + h.sums_bytes;
    } else {
        f.bytes = end_of_tensors(read, size, h);
        if (f.bytes && size > f.bytes && size - f.bytes < kPage) f.bytes = size;            // filled up to a round length
    }

    // which part of the model it is
    f.kind = FileHead::Model;
    f.level = header_level(h.level);
    if (const FileHead listed = of_this_size(f.bytes, catalog); family && listed.family == family->id && listed.kind == FileHead::Part) {
        f.kind = listed.kind, f.role = listed.role, f.level = 0;
    } else if (!experts) {
        std::vector<BFuzedDenseEntry> first;                  // as many as there are already
        const uint64_t some = size > h.dense_table_offset ? std::min<uint64_t>({tensors, 8, (size - h.dense_table_offset) / sizeof(BFuzedDenseEntry)}) : 0;
        const bool there = some && read_table(read, size, h.dense_table_offset, some, first) && first[0].name[0];
        if (there ? !names_a_model(first) : tensors < 256) f.kind = FileHead::Part, f.role = "drafter", f.level = 0;
    }
    if (!family) { f.kind = FileHead::Unknown; return f; }
    if (!f.bytes || size < f.bytes) return f;

    if (h.sums_offset) {
        F16SumHeader s;
        std::array<uint8_t, 32> last;
        f.ended = read(h.sums_offset, &s, sizeof s) && std::memcmp(s.magic, "F16SUM01", 8) == 0 && s.model_bytes == f.bytes && s.n_dense == tensors && s.n_experts == experts && read(f.bytes - 32, last.data(), 32) &&
                  !all_zero(last.data(), 32);
        if (f.ended) f.mark = to_hex(last.data(), last.size());
    } else {
        f.ended = last_page_is_there(read, f.bytes);
    }
    return f;
}

FileHead ple_file(const ReadAt& read, uint64_t size, const uint8_t* page, const Catalog& catalog) {
    BFuzedPleHeader h;
    std::memcpy(&h, page, sizeof h);
    FileHead f;
    f.role = "ple";
    if (h.version == 0 || h.version > 0xffff) return damaged(f, "its head names no version of the format");
    if (h.version > kFormatVersion) { f.kind = FileHead::Newer; return f; }
    if (h.table_offset < kPage || h.table_offset % kPage || h.table_offset > kMostBytes || !h.n_rows || h.n_rows > kMostBytes / 256 || !h.row_bytes || h.table_bytes != h.n_rows * h.row_bytes) return damaged(f, "its head contradicts itself");
    f.bytes = h.table_offset + h.table_bytes;
    // whose it is: the one the catalogue knows by its length, else the model whose table has so many rows
    constexpr uint64_t kRowsQwen = 160'003'584;
    const FileHead listed = of_this_size(f.bytes, catalog);
    const CatalogFamily* const family = listed.role == f.role ? catalog.family(listed.family) : h.n_rows == kRowsQwen && h.row_dim == 128 ? family_of(catalog, kArchQwen4Moe35b) : nullptr;
    f.kind = family ? FileHead::Part : FileHead::Unknown;
    if (!family) return f;
    f.family = family->id;
    f.arch = family->arch;
    f.ended = size >= f.bytes && last_page_is_there(read, f.bytes);
    f.mark = to_hex(h.sha256_table, sizeof h.sha256_table);
    return f;
}

// ---- files of others ----

// The drafter of the 35B is a safetensors file as its makers gave it out: known by its tensors and their shapes.
FileHead safetensors(const ReadAt& read, uint64_t size, const uint8_t* page, size_t n, const Catalog& catalog) {
    uint64_t length = 0;
    std::memcpy(&length, page, 8);
    if (std::string_view(reinterpret_cast<const char*>(page), n).find("lora_") != std::string_view::npos) return {};       // an adapter, not a model
    const FileHead other = format("Safetensors");
    if (length > kMostTensorNames) return other;
    std::string text(static_cast<size_t>(length), '\0');
    if (size < 8 + length || !read(8, text.data(), text.size())) return other;
    if (text.find("\"candidate_selector.predecessor_codebook\"") == std::string::npos) return other;
    Json j;
    std::string err;
    if (!json_parse(text, j, err)) return other;
    const auto shape = [&](const char* name) {
        std::vector<std::string> s;
        const Json* t = j.get(name);
        if (const Json* a = t ? t->get("shape") : nullptr)
            for (const Json& x : a->a) s.push_back(x.s);
        return s;
    };
    if (shape("candidate_selector.predecessor_codebook") != std::vector<std::string>{"248320", "256"} || shape("hidden_norm.weight") != std::vector<std::string>{"2048"}) return other;
    const CatalogFamily* const family = family_of(catalog, kArchQwen4Moe35b);
    if (!family) return other;
    uint64_t end = 0;
    for (const auto& [name, t] : j.o)
        if (const Json* at = t.get("data_offsets"); at && at->a.size() == 2) end = std::max<uint64_t>(end, std::strtoull(at->a[1].s.c_str(), nullptr, 10));
    FileHead f = part_of(*family, "drafter", 8 + length + end);
    if (!end || end > kMostBytes) return damaged(f, "its head contradicts itself");
    f.ended = size >= f.bytes && last_page_is_there(read, f.bytes);
    return f;
}

bool begins_like_words(std::string_view s) {                  // of a tokenizer: "IQ== 0", a word in base64 and its number, or a JSON object with the added words
    if (begins(s, "{")) return s.find("\"added_tokens\"") != std::string_view::npos;
    const size_t gap = s.find(' ');
    if (gap == 0 || gap > 64 || gap + 1 >= s.size() || s[gap + 1] != '0') return false;
    return std::all_of(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(gap), [](unsigned char c) { return std::isalnum(c) || c == '+' || c == '/' || c == '='; });
}

FileHead tokenizer(const ReadAt& read, uint64_t size, const Catalog& catalog) {
    std::string text(static_cast<size_t>(size), '\0');
    if (!read(0, text.data(), text.size())) return {};
    Sha256 sum;
    sum.add(text.data(), text.size());
    const std::string digest = sum.hex();
    const CatalogFamily* family = nullptr;
    for (const CatalogFamily& f : catalog.families)
        for (const CatalogFile& p : f.files)
            if (p.role == "tokenizer" && p.sha256 == digest) family = &f;
    // not the one of the catalogue: another edition of it, known by its number of words or by the places of its first added ones
    if (!family && text[0] != '{' && text.find("\n6I2354mp 248042") != std::string::npos) family = family_of(catalog, kArchQwen4Moe35b);
    if (!family && text[0] == '{') {
        const size_t id = text.find("200000"), word = text.find("\"<|begin_of_text|>\""), last = text.find("\"<|message|>\"");
        if (id != std::string::npos && word != std::string::npos && word > id && word - id < 64 && last != std::string::npos) family = family_of(catalog, kArchMuseGlimmer30b);
    }
    if (!family) return {};
    FileHead f = part_of(*family, "tokenizer", size);
    f.ended = true;
    f.mark = digest;
    return f;
}

}  // namespace

FileHead recognise(const ReadAt& read, uint64_t size, const std::string& name, const Catalog& catalog) {
    std::array<uint8_t, kPage> page{};
    const size_t n = static_cast<size_t>(std::min<uint64_t>(size, page.size()));
    if (n < 8) return guess(size, name, catalog);
    if (!read(0, page.data(), n)) return {};
    const std::string_view head(reinterpret_cast<const char*>(page.data()), n);
    if (head.substr(0, 8) == std::string_view("FUSED16\0", 8)) return model_file(read, size, page.data(), name, catalog);
    if (begins(head, "F16PLE01")) return size < kPage ? guess(0, name, catalog) : ple_file(read, size, page.data(), catalog);
    if (all_zero(page.data(), n)) return guess(size, name, catalog);                       // the room is taken, and nothing has been written yet
    const std::string low = lower(name);
    if (begins(head, "GGUF")) return format("GGUF");
    if (begins(head, "tjgg") || begins(head, "lmgg") || begins(head, "algg")) return format("GGML");
    uint64_t length = 0;
    std::memcpy(&length, page.data(), 8);
    if (n > 8 && page[8] == '{' && length >= 2 && length < (1u << 30)) return safetensors(read, size, page.data(), n, catalog);
    if (begins(head, "PK\3\4") && (ends(low, ".pt") || ends(low, ".pth") || ends(low, ".bin") || ends(low, ".ckpt"))) return format("PyTorch");
    if (ends(low, ".onnx")) return format("ONNX");
    if (size >= kLeastWords && size <= kMostWords && begins_like_words(head)) return tokenizer(read, size, catalog);
    if (ends(low, ".bfuzed")) return damaged({}, "it does not begin like a BFuzed file");
    return {};
}

FileHead guess(uint64_t size, const std::string& name, const Catalog& catalog) {
    if (FileHead f = of_this_size(size, catalog); f.kind != FileHead::Nothing) return f;
    std::string low = lower(name);
    // "copy of", " (1)", ".bfuzed": what a system adds when a name is taken does not matter
    const size_t dot = low.rfind(".bfuzed"), other = low.rfind(".safetensors");
    if (dot == std::string::npos && other == std::string::npos) return {};
    low.resize(std::min(dot, other));
    for (const CatalogFamily& f : catalog.families) {
        const std::string stem = lower(f.name);
        if (stem.empty() || low.find(stem) == std::string::npos) continue;
        const auto listed = [&](const char* role) -> uint64_t {
            for (const CatalogFile& p : f.files)
                if (p.role == role) return p.bytes;
            return 0;
        };
        if (low.find("dflash") != std::string::npos) return part_of(f, "drafter", listed("drafter"));
        if (dot == std::string::npos) continue;
        if (low.find("-ple") != std::string::npos) return part_of(f, "ple", listed("ple"));
        const size_t at = low.rfind("bfuzed");
        if (at == std::string::npos) continue;
        char* end = nullptr;
        const double bits = std::strtod(low.c_str() + at + 6, &end);
        if (end == low.c_str() + at + 6 || bits < 1.0 || bits > 16.0) continue;
        const uint32_t level = static_cast<uint32_t>(bits * 100.0 + 0.5);
        for (const CatalogLevel& l : f.levels)
            if (number_of(l) == level) return level_of(f, level, l.bytes);
        return level_of(f, level, 0);
    }
    return {};
}

bool worth_a_look(const std::string& name, uint64_t size) {
    if (unfinished_name(name)) return false;
    const std::string low = lower(name);
    if (ends(low, ".bfuzed")) return true;
    if (!size) return false;
    if (ends(low, ".gguf") || ends(low, ".safetensors")) return true;
    if (size >= kSmallModel) return true;
    return size >= kLeastWords && low.find("token") != std::string::npos;
}

bool unfinished_name(const std::string& name) {
    static constexpr std::string_view kEnds[] = {".part", ".partial", ".crdownload", ".download", ".opdownload", ".incomplete", ".filepart", ".aria2", ".tmp", ".temp", ".!ut", ".!qb", ".bc!", ".moving"};
    const std::string low = lower(name);
    return std::any_of(std::begin(kEnds), std::end(kEnds), [&](std::string_view e) { return ends(low, e); });
}

Weights weights_of(const ReadAt& read, uint64_t size) {
    BFuzedHeader h;
    std::vector<BFuzedExpertEntry> experts;
    std::vector<BFuzedDenseEntry> tensors;
    if (size < sizeof h || !read(0, &h, sizeof h) || std::memcmp(h.magic, "FUSED16\0", 8) != 0 || uint64_t{h.n_expert_layers} * h.n_experts_per_layer > kMostEntries || h.n_dense_tensors > kMostEntries) return {};
    if (!read_table(read, size, h.expert_table_offset, uint64_t{h.n_expert_layers} * h.n_experts_per_layer, experts) || !read_table(read, size, h.dense_table_offset, h.n_dense_tensors, tensors)) return {};
    constexpr uint32_t kLayers = 40;                          // of the 35B; what lies behind them belongs to the MTP layer, which is loaded only when somebody asks for it
    Weights w;
    for (const BFuzedExpertEntry& e : experts)
        if (e.layer_id < kLayers) w.experts += e.total_bytes;
    for (const BFuzedDenseEntry& e : tensors) {
        const std::string_view name(e.name, strnlen(e.name, sizeof e.name));
        const auto has = [&](const char* what) { return name.find(what) != std::string_view::npos; };
        if (has("vision") || has("visual") || has("embed")) w.ram += e.byte_len;
        else if (!has("mtp")) w.dense += e.byte_len;
    }
    return w;
}

}  // namespace bfuzed
