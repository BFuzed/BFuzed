#pragma once
// Applies loaded LoRA adapters to the tensors of a .bfuzed pack: which tensors and expert blocks change, and the merge of one
// stored dense tensor or one stored routed-expert slot (decode, merge in FP32, round once to BF16, encode again in the
// tensor's own codec). Host only. Shared by the engine loader and the pack writer.
#include "bfuzed_format.hpp"
#include "lora/lora_adapter.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace bfuzed::lora {
struct ExpertPieces {
    std::vector<Piece> gate_up;   // destination: the expert's [1024, 2048] block
    std::vector<Piece> down;      // destination: the expert's [2048, 512] block
};

class MergePlan {
public:
    // `adapters` must outlive the plan. Every module must hit an existing tensor of the right shape (and, for experts, an existing
    // expert layer); the first one that does not is refused by name.
    bool build(const std::vector<Adapter>& adapters, const std::vector<BFuzedDenseEntry>& dense, uint32_t n_expert_layers, std::string& err);

    bool empty() const { return dense_.empty() && experts_.empty(); }
    bool touches_experts() const { return !experts_.empty(); }
    size_t dense_tensors() const { return dense_.size(); }
    size_t expert_slots() const { return experts_.size(); }

    const std::vector<Piece>* dense_pieces(const std::string& tensor) const {
        auto it = dense_.find(tensor);
        return it == dense_.end() ? nullptr : &it->second;
    }
    const ExpertPieces* expert_pieces(int gid) const {
        auto it = experts_.find(gid);
        return it == experts_.end() ? nullptr : &it->second;
    }
    const std::map<std::string, std::vector<Piece>>& dense() const { return dense_; }
    const std::map<int, ExpertPieces>& experts() const { return experts_; }

private:
    std::map<std::string, std::vector<Piece>> dense_;
    std::map<int, ExpertPieces> experts_;
};

// One dense tensor, as stored (`de.codec_id` 0 = raw BF16, 2 = TENSOR_DICT_3B). `merged_stored` receives the new stored bytes in the
// same codec (a dictionary codec builds a fresh dictionary, so the size changes); `merged_raw`, when given, receives the merged raw BF16.
bool merge_dense_tensor(const BFuzedDenseEntry& de, const uint8_t* stored, const std::vector<Piece>& pieces, unsigned threads,
                        std::vector<uint8_t>& merged_stored, std::vector<uint16_t>* merged_raw, std::string& err);

// One routed-expert slot (`ent.total_bytes` bytes at `slot`). `new_slot` receives the re-encoded slot (4 KiB aligned size) and `new_ent`
// the entry that describes it (file_offset is left for the writer). Blocks without pieces keep their stored bytes.
bool merge_expert_slot(const BFuzedExpertEntry& ent, const uint8_t* slot, const ExpertPieces& pieces, std::vector<uint8_t>& new_slot,
                       BFuzedExpertEntry& new_ent, std::string& err);

}  // namespace bfuzed::lora
