// encoder_cuda.cu - see encoder_cuda.hpp.
#include "encoder_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

#include "det_math.hpp"
#include "tower.hpp"
#include "vision_kernels.cuh"
#include "weights.hpp"

namespace bfuzed::vision {
namespace {
constexpr size_t kAlign = 256;
constexpr size_t kWorkspaceBytes = size_t(32) << 20;
constexpr int E = kEmbd;

size_t up(size_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

// Makes `device` current for the life of the object.
struct DeviceScope {
    int prev = -1;
    bool changed = false;
    explicit DeviceScope(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            prev = -1;
        }
        if (dev >= 0 && dev != prev) {
            cudaSetDevice(dev);
            changed = true;
        }
    }
    ~DeviceScope() {
        if (changed && prev >= 0) cudaSetDevice(prev);
    }
};

std::string cuda_text(cudaError_t e) {
    (void) cudaGetLastError();
    return cudaGetErrorString(e);
}

// Buffer sizes for N patches, in the order they are placed (each rounded up to 256 bytes).
struct Sizes {
    size_t weights, x, act, g, q, k, v, rope_y, rope_x, out, out16, workspace;
    size_t total() const { return weights + x + act + g + q + k + v + rope_y + rope_x + out + out16 + workspace; }
};

Sizes sizes_for(size_t weight_bytes, size_t N) {
    Sizes s;
    s.weights = up(weight_bytes);
    s.x = up(N * E * 4);
    s.act = up(N * kFfn * 2);
    s.g = up(N * kFfn * 4);
    s.q = s.k = s.v = up(16 * N * 80 * 2);
    s.rope_y = s.rope_x = up((N / 2 + 2) * 18 * 2 * 4);
    s.out = up(N / 4 * 2048 * 4);
    s.out16 = up(N / 4 * 2048 * 2);
    s.workspace = kWorkspaceBytes;
    return s;
}

}  // namespace

struct CudaEncoder::Impl {
    int device = -1;
    const WeightImage* weights = nullptr;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::string error;

    // the attached region
    bool attached = false;
    int max_patches = 0;
    uint8_t* w = nullptr;
    float* x = nullptr;
    uint16_t* act = nullptr;
    float* g = nullptr;
    uint16_t *q = nullptr, *k = nullptr, *v = nullptr;
    float *rope_y = nullptr, *rope_x = nullptr;
    float* out = nullptr;
    uint16_t* out16 = nullptr;
    void* workspace = nullptr;
    int rows = 0;

    bool fail(const std::string& what) {
        error = what;
        return false;
    }
    bool check(cudaError_t e, const char* call) {
        if (e == cudaSuccess) return true;
        return fail(std::string(call) + ": " + cuda_text(e));
    }
    bool check_launch(const char* kernel) {
        const cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? true : fail(std::string(kernel) + ": " + cudaGetErrorString(e));
    }

    // Y[M][N] = X[M][K] . W[N][K]^T, one cublasGemmEx: the weight as the transposed first operand.
    bool gemm(cudaDataType type, const void* W, const void* X, void* Y, int M, int N, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, type, K, X, type, K, &beta, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return fail("cublasGemmEx failed: " + std::to_string((int) st));
        return true;
    }
    bool gemm_bf16(const void* W, const void* X, void* Y, int M, int N, int K) { return gemm(CUDA_R_16BF, W, X, Y, M, N, K); }
    bool gemm_f32(const void* W, const void* X, void* Y, int M, int N, int K) { return gemm(CUDA_R_32F, W, X, Y, M, N, K); }

    template <class T>
    const T* wt(size_t offset) const { return reinterpret_cast<const T*>(w + offset); }

    bool tap_floats(const TapFn& tap, const std::string& name, const float* dev, size_t count) {
        std::vector<float> h(count);
        if (!check(cudaMemcpyAsync(h.data(), dev, count * 4, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync")) return false;
        if (!check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) return false;
        tap(name, h.data(), count);
        return true;
    }
    bool tap_bf16(const TapFn& tap, const std::string& name, const uint16_t* dev, size_t count) {
        std::vector<uint16_t> h(count);
        if (!check(cudaMemcpyAsync(h.data(), dev, count * 2, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync")) return false;
        if (!check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) return false;
        std::vector<float> f(count);
        for (size_t i = 0; i < count; ++i) f[i] = fv_bf16_to_f32(h[i]);
        tap(name, f.data(), count);
        return true;
    }

    bool run(const std::vector<float>& patches, Size canvas, std::vector<float>* out_f32, const TapFn& tap);
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}

CudaEncoder::~CudaEncoder() {
    Impl& I = *impl_;
    DeviceScope dev(I.device);
    if (I.stream) cudaStreamSynchronize(I.stream);
    if (I.blas) cublasDestroy(I.blas);
    if (I.stream) cudaStreamDestroy(I.stream);
    (void) cudaGetLastError();
}

bool CudaEncoder::create(int device, const WeightImage& w, std::string& err) {
    Impl& I = *impl_;
    DeviceScope dev(device);
    if (cudaStreamCreateWithFlags(&I.stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        I.stream = nullptr;
        err = "cannot create the encoder's stream on GPU " + std::to_string(device);
        return false;
    }
    if (cublasCreate(&I.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(I.blas, I.stream) != CUBLAS_STATUS_SUCCESS) {
        I.blas = nullptr;
        err = "cannot create the encoder's product handle on GPU " + std::to_string(device);
        return false;
    }
    I.device = device;
    I.weights = &w;
    return true;
}

int CudaEncoder::device() const { return impl_->device; }

size_t CudaEncoder::arena_bytes(int max_patches) const {
    if (max_patches <= 0 || max_patches >= INT_MAX / 8) return 0;
    return sizes_for(impl_->weights ? impl_->weights->bytes() : 0, (size_t) max_patches).total();
}

bool CudaEncoder::attach(void* arena, size_t bytes, int max_patches, std::string& err) {
    Impl& I = *impl_;
    DeviceScope dev(I.device);
    if (!I.weights || !I.blas) {
        err = "the encoder is not created";
        return false;
    }
    if (max_patches <= 0 || max_patches > INT_MAX / 8 || max_patches % 4 != 0) {
        err = "invalid image size";
        return false;
    }
    const Sizes S = sizes_for(I.weights->bytes(), (size_t) max_patches);
    if (bytes < S.total()) {
        err = "the encoder's device region is too small";
        return false;
    }
    if (reinterpret_cast<uintptr_t>(arena) % kAlign != 0) {
        err = "the encoder's device region is not 256-byte aligned";
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(arena);
    I.w = p;
    p += S.weights;
    I.x = reinterpret_cast<float*>(p);
    p += S.x;
    I.act = reinterpret_cast<uint16_t*>(p);
    p += S.act;
    I.g = reinterpret_cast<float*>(p);
    p += S.g;
    I.q = reinterpret_cast<uint16_t*>(p);
    p += S.q;
    I.k = reinterpret_cast<uint16_t*>(p);
    p += S.k;
    I.v = reinterpret_cast<uint16_t*>(p);
    p += S.v;
    I.rope_y = reinterpret_cast<float*>(p);
    p += S.rope_y;
    I.rope_x = reinterpret_cast<float*>(p);
    p += S.rope_x;
    I.out = reinterpret_cast<float*>(p);
    p += S.out;
    I.out16 = reinterpret_cast<uint16_t*>(p);
    p += S.out16;
    I.workspace = p;
    I.max_patches = max_patches;
    I.rows = 0;
    auto undo = [&] {
        I.attached = false;
        I.w = nullptr;
        I.workspace = nullptr;
    };
    if (cublasSetWorkspace(I.blas, I.workspace, kWorkspaceBytes) != CUBLAS_STATUS_SUCCESS) {
        undo();
        err = "cannot give the product library its workspace";
        return false;
    }
    // the weights go up unchanged; the padding columns of q, k and v stay zero for ever
    cudaError_t e = cudaMemcpyAsync(I.w, I.weights->data(), I.weights->bytes(), cudaMemcpyHostToDevice, I.stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(I.q, 0, (size_t) 16 * max_patches * 80 * 2, I.stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(I.k, 0, (size_t) 16 * max_patches * 80 * 2, I.stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(I.v, 0, (size_t) 16 * max_patches * 80 * 2, I.stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(I.stream);
    if (e != cudaSuccess) {
        err = "uploading the vision weights: " + cuda_text(e);
        undo();
        return false;
    }
    I.attached = true;
    return true;
}

void CudaEncoder::detach() {
    Impl& I = *impl_;
    DeviceScope dev(I.device);
    if (I.stream) cudaStreamSynchronize(I.stream);
    (void) cudaGetLastError();
    if (I.blas) cublasSetWorkspace(I.blas, nullptr, 0);
    I.attached = false;
    I.w = nullptr;
    I.workspace = nullptr;
    I.rows = 0;
}

bool CudaEncoder::attached() const { return impl_->attached; }
int CudaEncoder::rows() const { return impl_->rows; }
std::string CudaEncoder::last_error() const { return impl_->error; }

bool CudaEncoder::copy_rows(void* dst, int dst_device, std::string& err) {
    Impl& I = *impl_;
    DeviceScope dev(I.device);
    if (!I.attached || I.rows <= 0) {
        err = "copying the embedding rows: no rows";
        return false;
    }
    const size_t bytes = (size_t) I.rows * 2048 * 2;
    cudaError_t e;
    if (dst_device < 0) e = cudaMemcpyAsync(dst, I.out16, bytes, cudaMemcpyDeviceToHost, I.stream);
    else if (dst_device == I.device) e = cudaMemcpyAsync(dst, I.out16, bytes, cudaMemcpyDeviceToDevice, I.stream);
    else e = cudaMemcpyPeerAsync(dst, dst_device, I.out16, I.device, bytes, I.stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(I.stream);
    if (e != cudaSuccess) {
        err = "copying the embedding rows: " + cuda_text(e);
        return false;
    }
    return true;
}

bool CudaEncoder::Impl::run(const std::vector<float>& patches, Size canvas, std::vector<float>* out_f32, const TapFn& tap) {
    const int gx = canvas.w / 16, gy = canvas.h / 16;
    const int n = gx * gy, m = n / 4;
    const bool pair = patches.size() == (size_t) n * 1536;
    const WeightLayout& L = weight_layout();
    namespace K = kern;

    std::vector<float> ry, rx;
    rope_axis_table(gy, ry);
    rope_axis_table(gx, rx);
    if (!check(cudaMemcpyAsync(rope_y, ry.data(), ry.size() * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync")) return false;
    if (!check(cudaMemcpyAsync(rope_x, rx.data(), rx.size() * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync")) return false;
    if (!check(cudaMemcpyAsync(g, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync")) return false;

    // patch embedding (fp32 product), then the bias and position table
    if (pair) {
        if (!gemm_f32(wt<float>(L.wpatch2), g, x, n, E, 1536)) return false;
    } else if (!gemm_f32(wt<float>(L.wpatch), g, x, n, E, 768)) {
        return false;
    }
    K::embed_finish(x, wt<float>(L.bpatch), wt<float>(L.pos), n, gx, gy, stream);
    if (!check_launch("embed_finish")) return false;
    if (tap && !tap_floats(tap, "embed", x, (size_t) n * E)) return false;

    const float kq = 1.0f / std::sqrt(72.0f);
    const float scale_log2 = kq * 1.4426950408889634f;
    for (int l = 0; l < kLayers; ++l) {
        const LayerOffsets& Y = L.layer[l];
        K::layer_norm(x, wt<float>(Y.ln1w), wt<float>(Y.ln1b), act, n, stream);
        if (!check_launch("layer_norm")) return false;
        if (!gemm_bf16(wt<void>(Y.wqkv), act, g, n, 3 * E, E)) return false;
        K::qkv_epilogue(g, wt<float>(Y.bqkv), rope_y, rope_x, n, gx, q, k, v, stream);
        if (!check_launch("qkv_epilogue")) return false;
        K::attention(q, k, v, n, scale_log2, act, stream);
        if (!check_launch("attention")) return false;
        if (!gemm_bf16(wt<void>(Y.wo), act, g, n, E, E)) return false;
        K::bias_residual(x, g, wt<float>(Y.bo), n, stream);
        if (!check_launch("bias_residual")) return false;
        K::layer_norm(x, wt<float>(Y.ln2w), wt<float>(Y.ln2b), act, n, stream);
        if (!check_launch("layer_norm")) return false;
        if (!gemm_bf16(wt<void>(Y.wup), act, g, n, kFfn, E)) return false;
        K::bias_gelu(g, wt<float>(Y.bup), act, n, kFfn, false, stream);
        if (!check_launch("bias_gelu")) return false;
        if (!gemm_bf16(wt<void>(Y.wdown), act, g, n, E, kFfn)) return false;
        K::bias_residual(x, g, wt<float>(Y.bdown), n, stream);
        if (!check_launch("bias_residual")) return false;
        if (tap && !tap_floats(tap, "layer_out." + std::to_string(l), x, (size_t) n * E)) return false;
    }

    // the merger: four consecutive patch rows are one token
    K::layer_norm(x, wt<float>(L.postw), wt<float>(L.postb), act, n, stream);
    if (!check_launch("layer_norm")) return false;
    if (tap && !tap_bf16(tap, "post_ln", act, (size_t) n * E)) return false;
    if (!gemm_bf16(wt<void>(L.wm0), act, g, m, 4 * E, 4 * E)) return false;
    K::bias_gelu(g, wt<float>(L.bm0), act, m, 4 * E, true, stream);
    if (!check_launch("bias_gelu")) return false;
    if (!gemm_bf16(wt<void>(L.wm2), act, g, m, 2048, 4 * E)) return false;
    K::bias_out(g, wt<float>(L.bm2), out, out16, m, 2048, stream);
    if (!check_launch("bias_out")) return false;
    rows = m;
    if (out_f32) {
        out_f32->resize((size_t) m * 2048);
        if (!check(cudaMemcpyAsync(out_f32->data(), out, out_f32->size() * 4, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync")) return false;
        if (!check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) return false;
        if (tap) tap("out", out_f32->data(), out_f32->size());
    }
    return true;
}

bool CudaEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>* out_f32, const TapFn& tap) {
    Impl& I = *impl_;
    DeviceScope dev(I.device);
    I.rows = 0;
    I.error.clear();
    if (!I.attached || canvas.w <= 0 || canvas.h <= 0 || canvas.w % 32 != 0 || canvas.h % 32 != 0) return I.fail("image outside the sized range");
    const int64_t n = (int64_t) (canvas.w / 16) * (canvas.h / 16);
    if (n > I.max_patches || (patches.size() != (size_t) n * 1536 && patches.size() != (size_t) n * 768)) return I.fail("image outside the sized range");
    const bool ok = I.run(patches, canvas, out_f32, tap);
    const cudaError_t e = cudaStreamSynchronize(I.stream);   // also after a failure: nothing may still be running on the region
    if (!ok) {
        I.rows = 0;
        (void) cudaGetLastError();
        return false;
    }
    if (e != cudaSuccess) {
        I.rows = 0;
        return I.fail("cudaStreamSynchronize: " + cuda_text(e));
    }
    return true;
}

bool probe_device(std::string& err) {
    kern::probe(nullptr);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        err = cuda_text(e);
        return false;
    }
    return true;
}

}  // namespace bfuzed::vision
