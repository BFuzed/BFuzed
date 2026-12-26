#pragma once
// Prefill rows share of the second card: for the experts the second card owns, the card multiplies the prompt chunk's token rows itself and returns
// the FP32 output rows, instead of the expert blobs being staged through host memory to the main card. The kernels are the main card's own prefill
// expert kernels (prefill_moe.cu / prefill_gemm.cu), so the rows are bit-identical to what the main card would have computed.
// This header holds only the resources of the peer side (streams, events, buffers, pinned host blocks); the per-layer protocol is in
// prefill_peer_rows.cpp (BFuzedEngine), the kernel helper in peer_rows.cu.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bfuzed::peer {
constexpr int kRowsRing = 3;         // return-row slots (peer parts / host block / main H2D)
constexpr int kRowsDecodeRing = 3;   // decode groups in flight on the peer card
constexpr int kRowsMaxGroup = 16;    // experts per decode group (kPfmMaxGroup)
constexpr int kBlobSlots = 4;        // staged-blob groups in the pinned bounce ring

struct PeerRows {
    int device = -1;        // the peer card
    int main_device = 0;
    int chunk = 0;          // rows capacity: tokens per chunk
    bool ready = false;

    // ---- measured link rates (GB/s), pinned memory ----
    double peer_h2d_gbps = 0, peer_d2h_gbps = 0, main_h2d_gbps = 0, main_d2h_gbps = 0;

    // ---- peer card ----
    cudaStream_t s_in = nullptr, s_c = nullptr, s_dec = nullptr, s_out = nullptr;
    cudaEvent_t ev_in = nullptr, ev_c_last = nullptr;
    cudaEvent_t ev_dec[kRowsDecodeRing] = {}, ev_done[kRowsDecodeRing] = {};
    cudaEvent_t ev_pass[kRowsRing] = {}, ev_tx[kRowsRing] = {};
    uint16_t* d_mixed = nullptr;     // [chunk][2048] BF16
    int32_t* d_top = nullptr;        // [chunk * 8]
    int32_t* d_top_f = nullptr;      // [chunk * 8] ids filtered to the experts the peer computes (others -1)
    float* d_top_w = nullptr;        // [chunk * 8] unused weights (compact reads them for matches only)
    uint8_t* d_mask = nullptr;       // [256]
    int32_t* d_cnt = nullptr;        // [256]
    int32_t* d_off = nullptr;        // [257]
    int32_t* d_row_tok = nullptr;    // [chunk * 8] peer-compact (expert-major, token-ascending)
    float* d_row_w = nullptr;        // [chunk * 8]
    int32_t* d_slot_of = nullptr;    // [chunk * 8]
    uint16_t* d_mid = nullptr;       // [chunk][512]
    uint16_t* d_gu[kRowsDecodeRing] = {};   // [16][1024*2048] BF16
    uint16_t* d_dn[kRowsDecodeRing] = {};   // [16][2048*512] BF16
    float* d_parts[kRowsRing] = {};         // [chunk][2048] FP32
    size_t device_bytes = 0;

    // ---- pinned portable host blocks ----
    uint16_t* h_mixed = nullptr;     // [chunk][2048]
    int32_t* h_top = nullptr;        // [chunk * 8]
    uint8_t* h_mask[2] = {};         // [256], by layer parity
    float* h_rows[kRowsRing] = {};   // [chunk][2048]
    size_t host_bytes = 0;

    // ---- staged blobs of the second card's experts: peer -> pinned ring -> main card ----
    size_t blob_stride = 0;
    cudaStream_t s_blob = nullptr;
    cudaEvent_t ev_hfull[kBlobSlots] = {};   // (peer) the group's blobs are in the ring slot
    uint8_t* h_blob[kBlobSlots] = {};        // pinned portable [16][blob_stride]
    cudaEvent_t m_ev_hfree[kBlobSlots] = {}; // (main) the copy out of the slot has finished

    // ---- main card ----
    cudaStream_t m_tx = nullptr, m_rx = nullptr;
    cudaEvent_t m_ev_sent = nullptr, m_ev_rows = nullptr;
    cudaEvent_t m_ev_rx[kRowsRing] = {};

    // ---- run state ----
    uint32_t group_seq = 0;   // decode groups issued (ring slot = seq % kRowsDecodeRing)
    uint32_t pass_seq = 0;    // return passes issued (ring slot = seq % kRowsRing)
    int layer_parity = 0;

    // Bytes the buffers take on the peer card and in pinned host memory for a chunk of `chunk` tokens.
    static size_t device_bytes_for(int chunk);

    bool open(int peer_device, int main_device, int chunk, size_t blob_stride, std::string& err);   // allocates, measures the links; on failure everything is released
    void close();
};

// Device helper: out[i] = mask[ids[i]] ? ids[i] : -1 (ids in [0, 256) or already -1).
void launch_peer_rows_filter(const int32_t* ids, const uint8_t* mask, int32_t* out, int n, cudaStream_t stream);

}  // namespace bfuzed::peer
