#pragma once
// The vision encoder on a GPU: the CPU encoder's algorithm with cuBLAS products, fp16 attention on
// tensor cores and elementwise kernels. Its work memory is one device region lent by the caller (attach / detach), laid out inside it.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "encoder_cpu.hpp"   // TapFn
#include "preprocess.hpp"
#include "weights.hpp"

namespace bfuzed::vision {
class CudaEncoder {
public:
    CudaEncoder();
    ~CudaEncoder();
    CudaEncoder(const CudaEncoder&) = delete;
    CudaEncoder& operator=(const CudaEncoder&) = delete;

    /// A stream and a cuBLAS handle on `device`; remembers the host weights `w` (which must outlive the encoder).
    bool create(int device, const WeightImage& w, std::string& err);
    int device() const;   ///< the device index, -1 before create

    /// Device bytes the region must have for pictures of up to `max_patches` patches; 0 for a size outside the supported range.
    size_t arena_bytes(int max_patches) const;
    /// Places the buffers in `arena` (256-byte aligned, `bytes` long) and uploads the weights there.
    bool attach(void* arena, size_t bytes, int max_patches, std::string& err);
    void detach();
    bool attached() const;

    /// Encodes one picture (patch rows [n][768] or [n][1536]); the rows stay in device memory until the next encode or detach (copy_rows) and, when `out_f32` is not
    /// null, as float32 [n/4][2048] in `*out_f32`. Synchronous.
    bool encode(const std::vector<float>& patches, Size canvas, std::vector<float>* out_f32, const TapFn& tap = {});

    /// The rows of the last encode.
    int rows() const;
    /// Copies the last encode's rows (rows() x 2048 bf16) to `dst`: host memory when dst_device < 0, else device memory on that device.
    bool copy_rows(void* dst, int dst_device, std::string& err);
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Runs one empty kernel on the current device: false with the CUDA text when this build has no code for it.
bool probe_device(std::string& err);

}  // namespace bfuzed::vision
