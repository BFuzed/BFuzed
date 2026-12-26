#pragma once
// Typed twins of the LoadedModel weight structs. The loader fills them in
// (LoadedModel::wm). Window ops take ONLY these structs: no raw `const uint16_t*`, no global side tables (dense16_find /
// hc_comp lookups / bind registries). 1-D parameters (norms, A_log, dt_bias, conv1d) are WeightMatrix with Codec::RawBf16, read
// through raw_bf16(). HC matrices are Codec::Hcc13 when the HCC copy exists: data = HCC blob in the group layout of
// weights/hcc_registry.cu (416 B per 256 elements), meta = (const void*)(uintptr_t)exponent_base. Otherwise RawBf16.
#include "weights/weight_matrix.hpp"

#include <array>

namespace bfuzed {
struct HcWM { WeightMatrix norm, down, up, inject; };                         // inject invalid for the final mixer
struct GdnWM { WeightMatrix in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norm, out_proj; };
struct QsaWM { WeightMatrix q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, idx_qk_proj, idx_q_norm, idx_k_norm; };
struct PleWM { WeightMatrix key_proj, value_proj, conv1d, norm_conv, norm_key, norm_query; };
struct LayerWM {
    bool is_full_attn = false;
    int full_attn_idx = -1, gdn_idx = -1;
    HcWM attn_hc, mlp_hc;
    GdnWM gdn;
    QsaWM qsa;
    WeightMatrix router_gate, sh_gate, sh_up, sh_down, sh_router;
};
struct MtpWM {
    bool loaded = false;
    ExpertCodec expert_codec = ExpertCodec::Dict3B;   // codec of the MTP layer's routed experts (the file's expert codec)
    WeightMatrix pre_fc_norm_emb, pre_fc_norm_hid, fc_embedding, fc_hidden;
    HcWM final_hc;
    LayerWM layer;
};
struct ModelWM {
    // Codec of the routed-expert blobs (model header / expert table, validated by LoadedModel::load; default Dict3B). The window
    // expert path dispatches on it (one instantiation per ExpertCodec).
    ExpertCodec expert_codec = ExpertCodec::Dict3B;
    std::array<LayerWM, 40> layers{};
    HcWM final_hc;
    PleWM ple;
    WeightMatrix lm_head;
    MtpWM mtp;
};

}  // namespace bfuzed
