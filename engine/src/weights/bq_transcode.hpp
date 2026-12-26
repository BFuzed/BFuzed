#pragma once
// GPU form-0 (Huffman) -> form-4 (dense-envelope) load-time transcoder and dense form-4 helpers.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

#include "weights/bq_dense4_meta.hpp"

namespace bfuzed {
struct BqTranscodeStats {
    uint32_t n_pages = 0;
    uint32_t n_exact = 0;     // coded pages with exact=1 (fast_scale)
    uint32_t n_inexact = 0;   // coded pages with exact=0 (colscale_exact)
    uint32_t n_raw_bf16 = 0;  // pages emitted as raw word-interleaved BF16 (mode=0, byte1=2, 2056 B)
    size_t in_bytes = 0;
    size_t out_bytes = 0;     // exact form-4 blob_bytes (allocated with +128 B trailing zero slack)
};

// Working memory on the card for whoever turns one matrix after the other: taking it and giving it back takes longer than the work on a matrix. For one thread and one stream.
class BqScratch {
public:
    explicit BqScratch(cudaStream_t s) : stream(s) {}
    ~BqScratch();
    BqScratch(const BqScratch&) = delete;
    BqScratch& operator=(const BqScratch&) = delete;
    uint8_t* blob(size_t bytes) { return room(0, bytes); }   // for a blob that comes from RAM. Null: the card has no memory for it. It may move with every call, so nothing may be at work in it then
    uint8_t* work(size_t bytes) { return room(1, bytes); }   // of the transcoder itself
    const cudaStream_t stream;

private:
    uint8_t* room(int which, size_t bytes);
    uint8_t* at_[2] = {};
    size_t bytes_[2] = {};
};

// Transcodes a codec-5 form-0 dense blob from host memory into a newly cudaMalloc'd form-4 dense-envelope blob in VRAM.
// Registers the blob's bq_dense4::Meta for zero-sync graph-safe dispatch in win_gemv_simt / win_final_lm / gdn_outproj_q.
// Caller frees *out_d_f4 with bq_transcode_free() (or cudaFree).
bool bq_transcode_f0_to_f4_alloc(const void* host_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                                 cudaStream_t stream, std::string& err, BqTranscodeStats* stats = nullptr);
bool bq_transcode_f0_to_f4_alloc(const void* host_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                                 BqScratch& scratch, std::string& err, BqTranscodeStats* stats = nullptr);

// Same, reading from an already-uploaded device form-0 blob.
bool bq_transcode_f0_to_f4_dev(const void* d_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                               cudaStream_t stream, std::string& err, BqTranscodeStats* stats = nullptr);
bool bq_transcode_f0_to_f4_dev(const void* d_f0_blob, size_t f0_bytes, void** out_d_f4, size_t* out_f4_bytes,
                               BqScratch& scratch, std::string& err, BqTranscodeStats* stats = nullptr);

// Frees a transcoded form-4 device blob and removes its bq_dense4::Meta entry.
void bq_transcode_free(void* d_f4_blob);

// Register / unregister an externally managed form-4 blob's Meta (e.g. if copied into a contiguous arena).
void bq_dense4_register_meta(const void* d_blob, const bq_dense4::Meta& meta);
void bq_dense4_unregister_meta(const void* d_blob);

// Fast GPU decompress of a form-4 dense-envelope blob to row-major BF16 (prefill scratch / verification).
void bq_f4_decompress_dense(const void* d_f4_blob, uint32_t rows, uint32_t cols, uint16_t* dst_bf16, cudaStream_t stream);

// Fast GPU row gather from a form-4 dense-envelope blob to row-major BF16.
void bq_f4_gather_dense(const void* d_f4_blob, uint32_t rows, uint32_t cols, const int32_t* d_ids, int n, uint16_t* dst_bf16,
                        cudaStream_t stream);

}  // namespace bfuzed
