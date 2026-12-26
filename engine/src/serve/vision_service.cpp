#include "serve/vision_service.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "vision/vision.hpp"

#include <cuda_runtime.h>

namespace bfuzed {
namespace {
uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

// A 64-bit hash of a byte string: 8 bytes at a time, each mixed in.
uint64_t hash_bytes(const uint8_t* p, size_t n, uint64_t seed) {
    uint64_t h = mix64(seed ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ull));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x9fb21c651e98df25ull;
        h ^= h >> 29;
    }
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h = (h ^ tail) * 0x9fb21c651e98df25ull;
    return mix64(h);
}

}  // namespace

struct VisionService::Item {
    MediaRef::Kind kind = MediaRef::Image;
    uint64_t hash = 0;                              // of the source bytes and what the preprocessing read besides them
    std::vector<vision::PreparedPicture> pics;      // an image: one; a video: its groups
};

VisionService::VisionService(const VisionConfig& cfg) : MediaService(cfg.policy, cfg.max_concurrent_prepares), cfg_(cfg) {}
VisionService::~VisionService() = default;

bool VisionService::create(const VisionConfig& cfg, std::unique_ptr<VisionService>& out, std::string& err) {
    out.reset();
    vision::ModeSetting mode;
    if (!vision::ModeSetting::parse(cfg.mode, mode, err)) return false;
    if (mode.mode == vision::Mode::Off) return true;
    if (!cfg.ffmpeg_dir.empty()) vision::set_ffmpeg_dir(cfg.ffmpeg_dir);
    std::unique_ptr<VisionService> s(new VisionService(cfg));
    vision::Options opt;
    opt.mode = mode;
    if (!vision::VisionModule::create(cfg.pack_path, opt, s->module_, err)) return false;
    s->dynamic_ = mode.mode == vision::Mode::Dynamic;
    out = std::move(s);
    return true;
}

bool VisionService::start(const VisionConfig& cfg, std::shared_ptr<VisionService>& out, std::string& err) {
    out.reset();
    std::unique_ptr<VisionService> s;
    cudaFree(nullptr);   // the context exists before the measurement: it is not the encoder's
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    if (!create(cfg, s, err)) return false;
    if (!s) return true;
    void* temp = nullptr;
    if (s->dynamic()) {   // the first encode, in a block of its own that goes back to the driver
        s->set_lender(
            [&temp](uint64_t bytes, std::string& e) -> void* {
                if (cudaMalloc(&temp, bytes + 256) != cudaSuccess) { cudaGetLastError(); temp = nullptr; e = "not enough device memory for the encoder's first run"; return nullptr; }
                return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(temp) + 255) & ~uintptr_t{255});
            },
            [&temp] { if (temp) cudaFree(temp); temp = nullptr; });
    }
    const bool ok = s->warm_up(err);
    s->set_lender(nullptr, nullptr);
    if (temp) cudaFree(temp);
    if (!ok) return false;
    size_t free1 = 0;
    cudaMemGetInfo(&free1, &total);
    s->resident_vram_ = free0 > free1 ? free0 - free1 : 0;
    out = std::move(s);
    return true;
}

void VisionService::set_lender(std::function<void*(uint64_t, std::string&)> lend, std::function<void()> give_back) {
    vision::RegionLender l;
    l.lend = std::move(lend);
    l.give_back = std::move(give_back);
    module_->set_lender(std::move(l));
}

bool VisionService::warm_up(std::string& err) { return module_->warm_up(err); }

std::string VisionService::describe() const {
    std::string why;
    const bool v = video_on(why);
    return module_->describe() + "\n  video " + (v ? "on, " : "off, ") + why;
}

bool VisionService::video_on(std::string& why) const {
    std::string status;
    const bool on = vision::video_available(status);
    why = status;
    return on;
}

uint64_t VisionService::host_bytes() const { return module_->host_weight_bytes(); }

bool VisionService::prepare_item(const MediaRef& ref, const std::vector<uint8_t>& bytes, MediaLayout& lay, std::shared_ptr<void>& out, MediaError& err) {
    const bool video = lay.video;
    auto item = std::make_shared<Item>();
    item->kind = ref.kind;
    vision::VideoParams vp;
    vp.max_tokens = cfg_.video_max_tokens;
    if (ref.fps > 0) vp.fps = ref.fps;
    if (ref.max_frames > 0) vp.max_frames = ref.max_frames;
    item->hash = hash_bytes(bytes.data(), bytes.size(), video ? mix64(static_cast<uint64_t>(vp.max_tokens) * 1000003ull + static_cast<uint64_t>(vp.max_frames) * 7919ull + static_cast<uint64_t>(vp.fps * 1000.0)) : 1);
    if (video) {
        vision::VideoClip clip;
        if (!vision::decode_video_bytes(bytes.data(), bytes.size(), vp, clip, err.message)) return false;
        for (size_t g = 0; g < clip.groups.size(); ++g) {
            const vision::MediaGrid mg = vision::media_grid(clip.groups[g].grid);
            lay.groups.push_back({static_cast<int>(mg.rows), static_cast<int>(mg.nx), static_cast<int>(mg.ny), clip.times[g], mix64(item->hash + g)});
        }
        item->pics = std::move(clip.groups);
    } else {
        vision::PreparedPicture pic;
        if (!vision::preprocess_image(bytes.data(), bytes.size(), pic, err.message)) return false;
        const vision::MediaGrid mg = vision::media_grid(pic.grid);
        lay.groups.push_back({static_cast<int>(mg.rows), static_cast<int>(mg.nx), static_cast<int>(mg.ny), 0.0, item->hash});
        item->pics.push_back(std::move(pic));
    }
    if (dynamic_ && lendable_) {   // the encoder borrows expert-cache slots for the largest picture of the request
        int biggest = 0;
        for (const MediaGroup& g : lay.groups) biggest = std::max(biggest, g.rows);
        const uint64_t need = module_->region_bytes(biggest), can = lendable_();
        if (need > can) {
            err.message = std::string("this ") + (video ? "video" : "image") + " needs " + std::to_string((need + (1ull << 20) - 1) >> 20) +
                          " MiB of expert-cache memory to be read and this server can lend " + std::to_string(can >> 20) +
                          " MiB: use a smaller " + (video ? "video or a lower --video-max-tokens" : "image") + ", or start the server with --vision cpu or a GPU number";
            err.code = "image_too_large";
            return false;
        }
    }
    out = std::move(item);
    return true;
}

std::shared_ptr<const std::vector<uint16_t>> VisionService::cache_get(uint64_t key) {
    auto it = cache_.find(key);
    if (it == cache_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second.second);
    return it->second.first;
}

void VisionService::cache_put(uint64_t key, std::shared_ptr<const std::vector<uint16_t>> rows) {
    const uint64_t bytes = rows->size() * sizeof(uint16_t);
    if (bytes > cfg_.row_cache_bytes || cache_.count(key)) return;
    while (cache_bytes_ + bytes > cfg_.row_cache_bytes && !lru_.empty()) {
        auto victim = cache_.find(lru_.back());
        cache_bytes_ -= victim->second.first->size() * sizeof(uint16_t);
        cache_.erase(victim);
        lru_.pop_back();
    }
    lru_.push_front(key);
    cache_[key] = {std::move(rows), lru_.begin()};
    cache_bytes_ += bytes;
}

bool VisionService::encode_group(Item& item, size_t group, std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err) {
    const uint64_t key = item.kind == MediaRef::Video ? mix64(item.hash + group) : item.hash;
    if ((rows = cache_get(key))) return true;
    vision::PreparedPicture& pic = item.pics[group];
    if (pic.patches.empty()) {
        err = "the image's patches were released before it was encoded";
        return false;
    }
    vision::Embeddings emb;
    vision::EncodeTarget target;
    target.device = 0;
    target.want_host = true;
    target.want_device = false;
    if (!module_->encode_picture(pic, target, emb, err)) return false;
    std::vector<float>().swap(pic.patches);
    auto r = std::make_shared<std::vector<uint16_t>>(std::move(emb.host_rows));
    cache_put(key, r);
    rows = std::move(r);
    return true;
}

void VisionService::attach(MediaPrompt& prompt, std::vector<std::pair<std::shared_ptr<void>, size_t>> owner) {
    prompt.resolve = [this, owner = std::move(owner)](int part, std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err) {
        const auto& [item, group] = owner[static_cast<size_t>(part)];
        return encode_group(*static_cast<Item*>(item.get()), group, rows, err);
    };
    prompt.finish = [this] { module_->finish_request(); };
}

}  // namespace bfuzed
