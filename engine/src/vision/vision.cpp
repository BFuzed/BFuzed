// vision.cpp - the module's public side (vision.hpp): mode, preprocessing, the encoders and the lent region.
#include "vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "det_math.hpp"
#include "encoder_cpu.hpp"
#include "encoder_cuda.hpp"
#include "preprocess.hpp"
#include "weights.hpp"

namespace bfuzed::vision {
namespace {
struct DeviceGuard {
    int prev = -1;
    explicit DeviceGuard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = -1; }
        if (dev >= 0 && dev != prev) cudaSetDevice(dev);
    }
    ~DeviceGuard() { if (prev >= 0) cudaSetDevice(prev); }
};

std::string cuda_text(cudaError_t e) {
    (void) cudaGetLastError();
    return cudaGetErrorString(e);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Mode

bool ModeSetting::parse(const std::string& text, ModeSetting& out, std::string& err) {
    ModeSetting m;
    if (text == "off") m.mode = Mode::Off;
    else if (text == "dynamic") m.mode = Mode::Dynamic;
    else if (text == "cpu") m.mode = Mode::Cpu;
    else if (!text.empty() && text.size() <= 3 && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        m.mode = Mode::Gpu;
        m.gpu = std::stoi(text);
    } else {
        err = "--vision takes off, dynamic, cpu or a GPU number, not '" + text + "'";
        return false;
    }
    out = m;
    return true;
}

std::string ModeSetting::text() const {
    switch (mode) {
        case Mode::Off: return "off";
        case Mode::Dynamic: return "dynamic";
        case Mode::Cpu: return "cpu";
        case Mode::Gpu: return std::to_string(gpu);
    }
    return "off";
}

// ---------------------------------------------------------------------------------------------------------------------
// Preprocessing

bool preprocess_image(const uint8_t* data, size_t len, PreparedPicture& out, std::string& err, int max_tokens) {
    out = PreparedPicture{};
    Image img;
    if (!decode_image(data, len, img, err, kMaxImagePixels)) return false;
    const double ratio = (double) std::max(img.w, img.h) / (double) std::min(img.w, img.h);
    if (ratio > 200.0) {
        err = "the image is " + std::to_string(img.w) + "x" + std::to_string(img.h) + ": its aspect ratio is above 200";
        return false;
    }
    Geometry geo;
    geo.max_tokens = std::max(max_tokens, geo.min_tokens);
    const Size sz = fit_size(img.w, img.h, geo);
    if (sz.w <= 0 || sz.h <= 0) { err = "the image has no usable size"; return false; }
    std::vector<float> planar;
    normalize_planar(to_canvas(img, sz), planar);
    patchify(planar, sz, geo, out.patches);
    out.grid = {1, sz.h / 32, sz.w / 32};
    out.canvas_w = sz.w;
    out.canvas_h = sz.h;
    out.src_w = img.w;
    out.src_h = img.h;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Embeddings

Embeddings::Embeddings(Embeddings&& o) noexcept { *this = std::move(o); }

Embeddings& Embeddings::operator=(Embeddings&& o) noexcept {
    if (this != &o) {
        reset();
        grids = std::move(o.grids);
        tokens = o.tokens;
        hidden = o.hidden;
        device = o.device;
        d_rows = o.d_rows;
        host_rows = std::move(o.host_rows);
        capacity_tokens = o.capacity_tokens;
        o.d_rows = nullptr;
        o.tokens = 0;
        o.capacity_tokens = 0;
        o.grids.clear();
    }
    return *this;
}

Embeddings::~Embeddings() { reset(); }

void Embeddings::reset() {
    if (d_rows) {
        DeviceGuard dg(device);
        cudaFree(d_rows);
        (void) cudaGetLastError();
    }
    d_rows = nullptr;
    capacity_tokens = 0;
    grids.clear();
    tokens = 0;
    host_rows.clear();
    device = -1;
}

bool Embeddings::reserve(int dev, int total_tokens, std::string& err) {
    if (d_rows && device != dev) { err = "the embeddings are on another device"; return false; }
    if (capacity_tokens >= total_tokens) return true;
    DeviceGuard dg(dev);
    void* nb = nullptr;
    const size_t bytes = (size_t) total_tokens * hidden * 2;
    if (cudaMalloc(&nb, bytes) != cudaSuccess) {
        err = "no device memory for the embedding rows (" + std::to_string(bytes >> 20) + " MiB): " + cuda_text(cudaGetLastError());
        return false;
    }
    if (d_rows) {
        const cudaError_t e = cudaMemcpy(nb, d_rows, (size_t) tokens * hidden * 2, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) {
            cudaFree(nb);
            err = "copying the embedding rows: " + cuda_text(e);
            return false;
        }
        cudaFree(d_rows);
    }
    d_rows = nb;
    device = dev;
    capacity_tokens = total_tokens;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// The module

struct VisionModule::Impl {
    Options opt;
    WeightImage weights;
    std::unique_ptr<CpuEncoder> cpu;
    std::unique_ptr<CudaEncoder> cuda;
    int main_device = 0;     // dynamic mode: the engine's main GPU (current at create)
    RegionLender lender;
    // the open device region (dynamic and gpu modes)
    void* region = nullptr;
    size_t region_size = 0;
    int region_patches = 0;
    bool region_lent = false;   // `region` came from the lender
    bool lender_out = false;    // the lender's memory is out (give_back not yet called)

    void close_region() {
        if (cuda && cuda->attached()) cuda->detach();
        if (region && !region_lent) {
            DeviceGuard dg(cuda ? cuda->device() : -1);
            cudaFree(region);
            (void) cudaGetLastError();
        }
        region = nullptr;
        region_size = 0;
        region_patches = 0;
        region_lent = false;
    }

    bool open_region(int patches, std::string& err) {
        if (region && region_patches >= patches) return true;
        const bool was_lent = lender_out;
        close_region();
        if (was_lent && lender.give_back) { lender.give_back(); lender_out = false; }
        const size_t bytes = cuda->arena_bytes(patches);
        if (bytes == 0) { err = "the image is too large for the encoder"; return false; }
        if (opt.mode.mode == Mode::Dynamic && lender.lend) {
            DeviceGuard dg(cuda->device());
            void* p = lender.lend(bytes, err);
            if (p == nullptr) {
                if (err.empty()) err = "the engine could not lend " + std::to_string(bytes >> 20) + " MiB for the image encoder";
                return false;
            }
            lender_out = true;
            region = p;
            region_lent = true;
        } else {
            DeviceGuard dg(cuda->device());
            if (cudaMalloc(&region, bytes) != cudaSuccess) {
                region = nullptr;
                err = "no device memory for the image encoder (" + std::to_string(bytes >> 20) + " MiB): " + cuda_text(cudaGetLastError());
                return false;
            }
            region_lent = false;
        }
        region_size = bytes;
        if (!cuda->attach(region, bytes, patches, err)) {
            close_region();
            if (lender_out && lender.give_back) { lender.give_back(); lender_out = false; }
            return false;
        }
        region_patches = patches;
        return true;
    }
};

VisionModule::VisionModule() : impl_(new Impl) {}
VisionModule::~VisionModule() {
    if (impl_) {
        impl_->close_region();
        if (impl_->lender_out && impl_->lender.give_back) impl_->lender.give_back();
    }
}

bool VisionModule::create(const std::string& pack_path, const Options& opt, std::unique_ptr<VisionModule>& out, std::string& err) {
    if (opt.mode.mode == Mode::Off) { err = "the vision module is not created in mode off"; return false; }
    std::unique_ptr<VisionModule> m(new VisionModule);
    Impl& I = *m->impl_;
    I.opt = opt;
    const bool uses_gpu = opt.mode.mode != Mode::Cpu;
    int dev = -1;
    if (uses_gpu) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { (void) cudaGetLastError(); err = "no CUDA device for the vision encoder"; return false; }
        if (opt.mode.mode == Mode::Gpu) {
            if (opt.mode.gpu < 0 || opt.mode.gpu >= count) {
                err = "--vision " + std::to_string(opt.mode.gpu) + ": this machine has " + std::to_string(count) + " GPU(s)";
                return false;
            }
            dev = opt.mode.gpu;
        } else {
            if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); err = "no current CUDA device for the vision encoder"; return false; }
            I.main_device = dev;
        }
        DeviceGuard dg(dev);
        std::string perr;
        if (!probe_device(perr)) { err = "this build cannot run on GPU " + std::to_string(dev) + ": " + perr; return false; }
    }
    {
        DeviceGuard dg(dev);   // the pinned image belongs to the encoder's device context
        if (!I.weights.load(pack_path, opt.pinned && uses_gpu, err)) return false;
    }
    if (uses_gpu) {
        I.cuda.reset(new CudaEncoder);
        if (!I.cuda->create(dev, I.weights, err)) return false;
    } else {
        I.cpu.reset(new CpuEncoder);
        if (!I.cpu->init(I.weights, opt.threads, err)) return false;
    }
    out = std::move(m);
    return true;
}

void VisionModule::set_lender(RegionLender lender) { impl_->lender = std::move(lender); }

size_t VisionModule::region_bytes(int tokens) const { return impl_->cuda ? impl_->cuda->arena_bytes(tokens * 4) : 0; }
size_t VisionModule::host_weight_bytes() const { return impl_->weights.bytes(); }
Mode VisionModule::mode() const { return impl_->opt.mode.mode; }
int VisionModule::gpu() const { return impl_->opt.mode.mode == Mode::Gpu ? impl_->opt.mode.gpu : -1; }

std::string VisionModule::describe() const {
    const Impl& I = *impl_;
    std::string s = "vision " + I.opt.mode.text() + ": " + std::to_string(I.weights.bytes() >> 20) + " MiB of weights in " +
                    (I.weights.pinned() ? "pinned " : "") + "host memory";
    if (I.opt.mode.mode == Mode::Dynamic) s += ", an image borrows up to " + std::to_string(region_bytes(kMaxImageTokens) >> 20) + " MiB of device memory while it is read";
    else if (I.opt.mode.mode == Mode::Gpu) s += ", encoder on GPU " + std::to_string(I.opt.mode.gpu);
    else s += ", encoder on the CPU";
    return s;
}

bool VisionModule::warm_up(std::string& err) {
    PreparedPicture pic;
    pic.grid = {1, 16, 16};
    pic.canvas_w = pic.canvas_h = 512;
    pic.patches.assign((size_t) 32 * 32 * 768, 0.0f);
    Embeddings e;
    EncodeTarget t;
    t.device = impl_->cuda ? impl_->cuda->device() : 0;
    t.want_device = false;
    t.want_host = true;
    const bool ok = encode_picture(pic, t, e, err);
    finish_request();
    return ok;
}

bool VisionModule::encode_picture(const PreparedPicture& pic, const EncodeTarget& target, Embeddings& out, std::string& err) {
    Impl& I = *impl_;
    const int tokens = pic.grid.tokens();
    const int patches_n = tokens * 4;
    const size_t per_patch = pic.video_group ? 1536 : 768;
    if (tokens <= 0 || pic.patches.size() != (size_t) patches_n * per_patch || pic.canvas_w != pic.grid.w * 32 || pic.canvas_h != pic.grid.h * 32) {
        err = "the prepared image is inconsistent";
        return false;
    }
    if (!target.want_host && !target.want_device) { err = "the encode target asks for neither host nor device rows"; return false; }
    const Size canvas{pic.canvas_w, pic.canvas_h};
    std::vector<uint16_t> rows16;   // CPU mode
    if (I.cpu) {
        std::vector<float> f;
        if (!I.cpu->encode(pic.patches, canvas, f, {})) { err = "the CPU vision encoder failed"; return false; }
        rows16.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) rows16[i] = fv_bf16_bits(f[i]);
    } else {
        if (!I.open_region(patches_n, err)) return false;
        if (!I.cuda->encode(pic.patches, canvas, nullptr, {})) { err = "the vision encoder failed: " + I.cuda->last_error(); return false; }
    }
    const size_t row_bytes = (size_t) kHidden * 2;
    const size_t at = (size_t) out.tokens;
    if (target.want_host) {
        out.host_rows.resize((at + (size_t) tokens) * kHidden);
        if (I.cpu) std::memcpy(out.host_rows.data() + at * kHidden, rows16.data(), (size_t) tokens * row_bytes);
        else if (!I.cuda->copy_rows(out.host_rows.data() + at * kHidden, -1, err)) return false;
    }
    if (target.want_device) {
        // grow to what is already known: a caller that reserved gets no reallocation
        if (!out.reserve(target.device, std::max(out.capacity_tokens, out.tokens + tokens), err)) return false;
        uint8_t* dst = (uint8_t*) out.d_rows + at * row_bytes;
        if (I.cpu) {
            DeviceGuard dg(target.device);
            const cudaError_t e = cudaMemcpy(dst, rows16.data(), (size_t) tokens * row_bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = "copying the embedding rows: " + cuda_text(e); return false; }
        } else if (!I.cuda->copy_rows(dst, target.device, err)) {
            return false;
        }
    }
    out.grids.push_back(pic.grid);
    out.tokens += tokens;
    return true;
}

void VisionModule::finish_request() {
    Impl& I = *impl_;
    if (I.opt.mode.mode != Mode::Dynamic) return;
    I.close_region();
    if (I.lender_out && I.lender.give_back) I.lender.give_back();
    I.lender_out = false;
}

}  // namespace bfuzed::vision
