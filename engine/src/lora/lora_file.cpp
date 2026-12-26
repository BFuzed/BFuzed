#include "lora/lora_file.hpp"

#include "lora/lora_merge.hpp"
#include "platform/file_facts.hpp"
#include "weights/f16sum.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace bfuzed::lora {
namespace fs = std::filesystem;

namespace {
std::string str_of(const char* p, size_t cap) {
    size_t n = 0;
    while (n < cap && p[n]) ++n;
    return std::string(p, n);
}

std::string hex16(const uint8_t* id) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x", id[0], id[1], id[2], id[3], id[4], id[5], id[6], id[7]);
    return buf;
}

}  // namespace

bool read_pack_tables(const std::string& model_path, BFuzedHeader& hdr, std::vector<BFuzedDenseEntry>& dense, std::string& err) {
    std::ifstream f(model_path, std::ios::binary);
    if (!f) { err = "cannot open the model file '" + model_path + "'"; return false; }
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) || std::memcmp(hdr.magic, "FUSED16\0", 8) != 0) { err = "'" + model_path + "' is not a .bfuzed file"; return false; }
    dense.resize(hdr.n_dense_tensors);
    f.seekg(static_cast<std::streamoff>(hdr.dense_table_offset));
    if (!dense.empty() && !f.read(reinterpret_cast<char*>(dense.data()), static_cast<std::streamsize>(dense.size() * sizeof(dense[0])))) {
        err = "cannot read the tables of '" + model_path + "'";
        return false;
    }
    return true;
}

bool pack_identity(const std::string& model_path, uint8_t out[32], std::string& err) {
    BFuzedHeader hdr{};
    std::vector<BFuzedDenseEntry> dense;
    if (!read_pack_tables(model_path, hdr, dense, err)) return false;
    std::vector<BFuzedExpertEntry> et(static_cast<size_t>(hdr.n_expert_layers) * hdr.n_experts_per_layer);
    {
        std::ifstream f(model_path, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(hdr.expert_table_offset));
        if (!et.empty() && !f.read(reinterpret_cast<char*>(et.data()), static_cast<std::streamsize>(et.size() * sizeof(et[0])))) {
            err = "cannot read the expert table of '" + model_path + "'";
            return false;
        }
    }
    // Content only (names, shapes, the SHA-256 of every raw tensor): the same weights under another codec or file layout give the same identity.
    std::vector<uint8_t> buf;
    auto put = [&](const void* d, size_t n) { buf.insert(buf.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n); };
    const uint32_t counts[3] = {hdr.n_expert_layers, hdr.n_experts_per_layer, hdr.n_dense_tensors};
    put(counts, sizeof(counts));
    for (const auto& de : dense) {
        put(de.name, sizeof(de.name));
        put(&de.dtype, 4);
        put(&de.ndim, 4);
        put(de.shape, sizeof(de.shape));
        put(de.sha256_raw, 32);
    }
    for (const auto& e : et) {
        put(&e.layer_id, 4);
        put(&e.expert_id, 4);
        put(e.sha256_raw, 32);
    }
    sha256(buf.data(), buf.size(), out);
    return true;
}

bool check_base(const Adapter& ad, const std::string& model_path, std::string& err) {
    if (!ad.prov.has_base_id) return true;
    uint8_t id[32];
    if (!pack_identity(model_path, id, err)) return false;
    if (std::memcmp(id, ad.prov.base_id, 32) != 0) {
        err = "--lora '" + ad.path + "': the adapter was made for another model pack (its base id " + hex16(ad.prov.base_id) + ", this pack " + hex16(id) +
              "); convert the original adapter again with --lora-base set to this model file";
        return false;
    }
    return true;
}

namespace {
uint64_t blob_bytes(size_t floats) { return static_cast<uint64_t>(floats) * sizeof(float); }

}  // namespace

bool load_bfuzed_adapter(const LoraSpec& spec, Adapter& out, std::string& err) {
    out = Adapter{};
    out.path = spec.path;
    out.user_scale = spec.scale;
    out.format = AdapterFormat::BFuzed;
    out.weights_file = spec.path;
    const std::string who = "--lora '" + spec.path + "': ";
    std::ifstream f(spec.path, std::ios::binary | std::ios::ate);
    if (!f) { err = who + "cannot open the file"; return false; }
    const uint64_t size = static_cast<uint64_t>(f.tellg());
    f.seekg(0);
    LoraFileHeader hdr{};
    if (size < sizeof(hdr) || !f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) || std::memcmp(hdr.magic, kLoraFileMagic, 8) != 0) { err = who + "not a BFuzed adapter file"; return false; }
    {
        LoraFileHeader z = hdr;
        z.header_crc = 0;
        if (crc32c(&z, sizeof(z)) != hdr.header_crc) { err = who + "the header is damaged (checksum)"; return false; }
    }
    if (hdr.version != kLoraFileVersion) { err = who + "BFuzed adapter file version " + std::to_string(hdr.version) + " is not supported (this engine reads version " + std::to_string(kLoraFileVersion) + ")"; return false; }
    if (hdr.file_bytes != size) { err = who + "the file is " + std::to_string(size) + " bytes, its header says " + std::to_string(hdr.file_bytes) + " (truncated?)"; return false; }
    if (hdr.n_modules == 0 || hdr.n_modules > (1u << 20) || hdr.table_offset + uint64_t{hdr.n_modules} * sizeof(LoraFileEntry) > size) { err = who + "bad module table"; return false; }
    std::vector<LoraFileEntry> table(hdr.n_modules);
    f.seekg(static_cast<std::streamoff>(hdr.table_offset));
    if (!f.read(reinterpret_cast<char*>(table.data()), static_cast<std::streamsize>(table.size() * sizeof(table[0])))) { err = who + "cannot read the module table"; return false; }
    if (crc32c(table.data(), table.size() * sizeof(table[0])) != hdr.table_crc) { err = who + "the module table is damaged (checksum)"; return false; }

    out.prov.source_name = str_of(hdr.source_name, sizeof(hdr.source_name));
    out.prov.source_format = str_of(hdr.source_format, sizeof(hdr.source_format));
    out.prov.arch = str_of(hdr.arch, sizeof(hdr.arch));
    out.prov.file_alpha = hdr.alpha;
    static const uint8_t kZero32[32] = {};
    out.prov.has_base_id = std::memcmp(hdr.base_id, kZero32, 32) != 0;
    std::memcpy(out.prov.base_id, hdr.base_id, 32);
    out.prov.has_source_sha = std::memcmp(hdr.source_sha256, kZero32, 32) != 0;
    std::memcpy(out.prov.source_sha256, hdr.source_sha256, 32);

    out.modules.reserve(table.size());
    for (const LoraFileEntry& e : table) {
        Module m;
        m.name = str_of(e.name, sizeof(e.name));
        if (e.dtype != kLoraDtypeF32) { err = who + "module '" + m.name + "': data type " + std::to_string(e.dtype) + " is not supported"; return false; }
        if (!resolve_module(m.name, m.target, err)) return false;
        m.r = e.r; m.in = e.in; m.out = e.out; m.n_experts = e.n_experts;
        m.alpha = e.alpha;
        m.rslora = (e.flags & kLoraEntryRslora) != 0;
        m.scale = module_scale(spec.scale, m.alpha, m.r, m.rslora);
        const uint64_t na = uint64_t{m.n_experts} * m.r * m.in, nb = uint64_t{m.out} * m.n_experts * m.r;
        if (e.a_bytes != na * 4 || e.b_bytes != nb * 4 || e.a_offset + e.a_bytes > size || e.b_offset + e.b_bytes > size || (e.a_offset & 4095u) || (e.b_offset & 4095u)) {
            err = who + "module '" + m.name + "': the stored sizes do not match its shapes";
            return false;
        }
        m.a.resize(static_cast<size_t>(na));
        m.b.resize(static_cast<size_t>(nb));
        f.seekg(static_cast<std::streamoff>(e.a_offset));
        if (!f.read(reinterpret_cast<char*>(m.a.data()), static_cast<std::streamsize>(e.a_bytes))) { err = who + "module '" + m.name + "': truncated A"; return false; }
        f.seekg(static_cast<std::streamoff>(e.b_offset));
        if (!f.read(reinterpret_cast<char*>(m.b.data()), static_cast<std::streamsize>(e.b_bytes))) { err = who + "module '" + m.name + "': truncated B"; return false; }
        if (crc32c(m.a.data(), static_cast<size_t>(e.a_bytes)) != e.a_crc || crc32c(m.b.data(), static_cast<size_t>(e.b_bytes)) != e.b_crc) {
            err = who + "module '" + m.name + "': the weights are damaged (checksum)";
            return false;
        }
        if (!check_module(m, err)) return false;
        out.modules.push_back(std::move(m));
    }
    return true;
}

}  // namespace bfuzed::lora
