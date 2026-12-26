#include "lora/lora_merge.hpp"

#include "../../../packer/dense16_codec.hpp"
#include "weights/f16sum.hpp"

#include <cstring>

namespace bfuzed::lora {
namespace {
constexpr uint32_t kExpertsPerLayerCount = 256;
constexpr size_t kGuElems = static_cast<size_t>(kExpertGuRows) * kExpertGuCols;
constexpr size_t kDnElems = static_cast<size_t>(kExpertDnRows) * kExpertDnCols;

std::string shape_str(uint64_t r, uint64_t c) { return std::to_string(r) + " x " + std::to_string(c); }

}  // namespace

bool MergePlan::build(const std::vector<Adapter>& adapters, const std::vector<BFuzedDenseEntry>& dense, uint32_t n_expert_layers, std::string& err) {
    dense_.clear();
    experts_.clear();
    std::map<std::string, const BFuzedDenseEntry*> by_name;
    for (const auto& de : dense) by_name.emplace(de.name, &de);

    auto expert_layer_ok = [&](const Module& m) {
        const int layer = m.target.expert_layer;
        if (layer < 0 || static_cast<uint32_t>(layer) >= n_expert_layers) {
            err = "LoRA module '" + m.name + "': the model file has no routed-expert layer " + std::to_string(layer);
            return false;
        }
        return true;
    };

    for (const Adapter& ad : adapters) {
        for (const Module& m : ad.modules) {
            const Target& t = m.target;
            if (t.kind == TargetKind::Dense) {
                auto it = by_name.find(t.tensor);
                if (it == by_name.end()) { err = "LoRA module '" + m.name + "': the model has no tensor '" + t.tensor + "'"; return false; }
                const BFuzedDenseEntry& de = *it->second;
                if (de.dtype != kDtypeBf16 || de.ndim != 2) { err = "LoRA module '" + m.name + "': tensor '" + t.tensor + "' is not a 2-D BF16 matrix"; return false; }
                if (de.shape[0] != m.out || de.shape[1] != m.in) {
                    err = "LoRA module '" + m.name + "': adapter is " + shape_str(m.out, m.in) + ", the tensor '" + t.tensor + "' is " + shape_str(de.shape[0], de.shape[1]);
                    return false;
                }
                dense_[t.tensor].push_back(Piece{&m, 0, 0});
                continue;
            }
            if (!expert_layer_ok(m)) return false;
            const int base = t.expert_layer * static_cast<int>(kExpertsPerLayerCount);
            switch (t.kind) {
                case TargetKind::ExpertGate: experts_[base + t.expert].gate_up.push_back(Piece{&m, 0, 0}); break;
                case TargetKind::ExpertUp: experts_[base + t.expert].gate_up.push_back(Piece{&m, 0, kExpertGuRows / 2}); break;
                case TargetKind::ExpertDown: experts_[base + t.expert].down.push_back(Piece{&m, 0, 0}); break;
                case TargetKind::FusedGateUp:
                    for (uint32_t e = 0; e < kExpertsPerLayerCount; ++e) experts_[base + static_cast<int>(e)].gate_up.push_back(Piece{&m, e, 0});
                    break;
                case TargetKind::FusedDown:
                    for (uint32_t e = 0; e < kExpertsPerLayerCount; ++e) experts_[base + static_cast<int>(e)].down.push_back(Piece{&m, e, 0});
                    break;
                default: err = "LoRA module '" + m.name + "': unresolved target"; return false;
            }
        }
    }
    return true;
}

bool merge_dense_tensor(const BFuzedDenseEntry& de, const uint8_t* stored, const std::vector<Piece>& pieces, unsigned threads,
                        std::vector<uint8_t>& merged_stored, std::vector<uint16_t>* merged_raw, std::string& err) {
    const uint64_t rows = de.shape[0], cols = de.shape[1];
    const size_t n = static_cast<size_t>(rows * cols);
    std::vector<uint16_t> raw(n);
    if (de.codec_id == kCodecRawBf16) {
        if (de.byte_len != n * 2) { err = std::string("tensor '") + de.name + "': stored size does not match its shape"; return false; }
        std::memcpy(raw.data(), stored, n * 2);
    } else if (de.codec_id == kCodecTensorDict3B) {
        if (!d16codec::decode_tensor_dict_3b(stored, static_cast<size_t>(de.byte_len), n, raw.data())) {
            err = std::string("tensor '") + de.name + "': stored blob does not decode";
            return false;
        }
    } else {
        err = std::string("tensor '") + de.name + "': codec id " + std::to_string(de.codec_id) + " cannot be merged";
        return false;
    }
    if (!merge_into(raw.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), pieces, threads, err)) return false;
    if (de.codec_id == kCodecRawBf16) {
        merged_stored.assign(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<const uint8_t*>(raw.data()) + n * 2);
    } else {
        uint64_t d3 = 0, rawpg = 0;
        d16codec::compress_tensor_dict_3b(raw.data(), n, merged_stored, d3, rawpg);
        std::vector<uint16_t> scratch;
        if (!d16codec::verify_roundtrip_tensor_dict_3b(merged_stored.data(), merged_stored.size(), raw.data(), n, scratch)) {
            err = std::string("tensor '") + de.name + "': the merged tensor does not round-trip through its codec";
            return false;
        }
    }
    if (merged_raw) *merged_raw = std::move(raw);
    return true;
}

bool merge_expert_slot(const BFuzedExpertEntry& ent, const uint8_t* slot, const ExpertPieces& pieces, std::vector<uint8_t>& new_slot,
                       BFuzedExpertEntry& new_ent, std::string& err) {
    const std::string who = "expert L" + std::to_string(ent.layer_id) + " E" + std::to_string(ent.expert_id);
    if (ent.codec_id != kCodecTensorDict3B || ent.gu_rows != kExpertGuRows || ent.gu_cols != kExpertGuCols || ent.dn_rows != kExpertDnRows ||
        ent.dn_cols != kExpertDnCols) {
        err = who + ": not a TENSOR_DICT_3B expert block of the expected shape";
        return false;
    }
    std::vector<uint16_t> raw_gu(kGuElems), raw_dn(kDnElems);
    if (!d16codec::decode_tensor_dict_3b(slot + ent.gu_offset, ent.gu_bytes, kGuElems, raw_gu.data()) ||
        !d16codec::decode_tensor_dict_3b(slot + ent.dn_offset, ent.dn_bytes, kDnElems, raw_dn.data())) {
        err = who + ": stored blob does not decode";
        return false;
    }
    {   // the decoded source must be the tensor the pack was made from
        std::vector<uint8_t> cat(kGuElems * 2 + kDnElems * 2);
        std::memcpy(cat.data(), raw_gu.data(), kGuElems * 2);
        std::memcpy(cat.data() + kGuElems * 2, raw_dn.data(), kDnElems * 2);
        uint8_t h[32];
        sha256(cat.data(), cat.size(), h);
        if (std::memcmp(h, ent.sha256_raw, 32) != 0) { err = who + ": decoded weights do not match the checksum of the source tensor"; return false; }
    }

    std::vector<uint8_t> gu_blob(slot + ent.gu_offset, slot + ent.gu_offset + ent.gu_bytes);
    std::vector<uint8_t> dn_blob(slot + ent.dn_offset, slot + ent.dn_offset + ent.dn_bytes);
    std::vector<uint16_t> scratch;
    uint64_t d3 = 0, rawpg = 0;
    if (!pieces.gate_up.empty()) {
        if (!merge_into(raw_gu.data(), kExpertGuRows, kExpertGuCols, pieces.gate_up, 1, err)) return false;
        d16codec::compress_tensor_dict_3b(raw_gu.data(), kGuElems, gu_blob, d3, rawpg);
        if (!d16codec::verify_roundtrip_tensor_dict_3b(gu_blob.data(), gu_blob.size(), raw_gu.data(), kGuElems, scratch)) { err = who + ": merged gate_up does not round-trip"; return false; }
    }
    if (!pieces.down.empty()) {
        if (!merge_into(raw_dn.data(), kExpertDnRows, kExpertDnCols, pieces.down, 1, err)) return false;
        d16codec::compress_tensor_dict_3b(raw_dn.data(), kDnElems, dn_blob, d3, rawpg);
        if (!d16codec::verify_roundtrip_tensor_dict_3b(dn_blob.data(), dn_blob.size(), raw_dn.data(), kDnElems, scratch)) { err = who + ": merged down does not round-trip"; return false; }
    }

    new_ent = ent;
    new_ent.gu_offset = 0;
    new_ent.gu_bytes = static_cast<uint32_t>(gu_blob.size());
    new_ent.dn_offset = static_cast<uint32_t>(align16(new_ent.gu_bytes));
    new_ent.dn_bytes = static_cast<uint32_t>(dn_blob.size());
    new_ent.total_bytes = static_cast<uint32_t>(align4k(static_cast<uint64_t>(new_ent.dn_offset) + new_ent.dn_bytes));
    {
        std::vector<uint8_t> cat(kGuElems * 2 + kDnElems * 2);
        std::memcpy(cat.data(), raw_gu.data(), kGuElems * 2);
        std::memcpy(cat.data() + kGuElems * 2, raw_dn.data(), kDnElems * 2);
        sha256(cat.data(), cat.size(), new_ent.sha256_raw);
    }
    new_slot.assign(new_ent.total_bytes, 0);
    std::memcpy(new_slot.data(), gu_blob.data(), gu_blob.size());
    std::memcpy(new_slot.data() + new_ent.dn_offset, dn_blob.data(), dn_blob.size());
    return true;
}

}  // namespace bfuzed::lora
