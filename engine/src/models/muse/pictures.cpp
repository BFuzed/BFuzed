#include "models/muse/pictures.hpp"

#include <algorithm>

#include <cuda_runtime.h>

namespace bfuzed::muse {
using Groups = std::vector<MediaFrames>;                          // an item: a picture, or a video's groups of frames
static constexpr size_t kKeep = 512ull << 20;                     // 19,000 rows

bool PictureService::open(const std::string& model_file, bool in_ram, const std::string& ffmpeg_dir, std::string& err) {
    if (!ffmpeg_dir.empty()) vision::set_ffmpeg_dir(ffmpeg_dir);
    vision_ = MuseVision::open(model_file, in_ram, err);
    return vision_ && vision_->warm_up(err);
}

std::string PictureService::describe() const {
    std::string why;
    const bool video = video_on(why);
    return vision_->describe() + "\n  video " + (video ? "on, " : "off, ") + why;
}

bool PictureService::prepare_item(const MediaRef& ref, const std::vector<uint8_t>& bytes, MediaLayout& layout, std::shared_ptr<void>& item, MediaError& err) {
    auto groups = std::make_shared<Groups>();
    std::vector<double> times = {0.0};
    if (layout.video) {
        VideoRequest ask;
        if (ref.fps > 0) ask.fps = ref.fps;
        if (ref.max_frames > 0) ask.max_frames = std::min(ref.max_frames, kMaxVideoFrames);
        MuseVideo v;
        if (!prepare_video(bytes.data(), bytes.size(), ask, v, err.message)) return false;
        *groups = std::move(v.groups);
        times = std::move(v.times);
    } else {
        groups->emplace_back();
        if (!prepare_image(bytes.data(), bytes.size(), groups->back(), err.message)) return false;
    }
    for (size_t g = 0; g < groups->size(); ++g) {
        const MediaFrames& f = (*groups)[g];
        layout.groups.push_back({f.tokens(), f.cols, f.rows, times[g], f.hash});
    }
    item = std::move(groups);
    return true;
}

void PictureService::attach(MediaPrompt& prompt, std::vector<std::pair<std::shared_ptr<void>, size_t>> owner) {
    prompt.encode = [this, owner = std::move(owner)](const std::vector<int>& parts, const std::vector<float*>& out, std::string& err) {
        std::vector<const MediaFrames*> pics;
        for (int p : parts) {
            const auto& [item, group] = owner[static_cast<size_t>(p)];
            pics.push_back(&(*static_cast<const Groups*>(item.get()))[group]);
        }
        return encode(pics, out, err);
    };
    prompt.finish = [this] { if (vision_) vision_->release(); };
}

// `out` may lie on the card or in the host's memory: cudaMemcpy finds out.
bool PictureService::encode(const std::vector<const MediaFrames*>& pics, const std::vector<float*>& out, std::string& err) {
    const auto kept = [&](const MediaFrames& f) { return std::find_if(kept_.begin(), kept_.end(), [&](const Rows& r) { return r.hash == f.hash; }); };
    const auto copied = [&](void* to, const void* from, const MediaFrames& f) { return cudaMemcpy(to, from, static_cast<size_t>(f.tokens()) * kWidth * sizeof(float), cudaMemcpyDefault) == cudaSuccess; };
    std::vector<const MediaFrames*> todo;
    std::vector<float*> to;
    bool ok = true;
    for (size_t i = 0; i < pics.size(); ++i) {
        const auto r = kept(*pics[i]);
        if (r == kept_.end()) { todo.push_back(pics[i]), to.push_back(out[i]); continue; }
        ok = ok && copied(out[i], r->x.data(), *pics[i]);
        kept_.splice(kept_.begin(), kept_, r);
    }
    if (!todo.empty() && !vision_) { err = "the image encoder is not loaded"; return false; }
    if (!todo.empty() && !vision_->encode(todo, to, err)) return false;
    for (size_t i = 0; i < todo.size(); ++i) {
        if (kept(*todo[i]) != kept_.end()) continue;              // twice in one prompt
        kept_.push_front({todo[i]->hash, std::vector<float>(static_cast<size_t>(todo[i]->tokens()) * kWidth)});
        ok = ok && copied(kept_.front().x.data(), to[i], *todo[i]);
        kept_bytes_ += kept_.front().x.size() * sizeof(float);
        for (; kept_bytes_ > kKeep; kept_.pop_back()) kept_bytes_ -= kept_.back().x.size() * sizeof(float);
    }
    ok = ok && cudaStreamSynchronize(nullptr) == cudaSuccess;    // the prompt's stream does not wait for the default one
    if (!ok) kept_.clear(), kept_bytes_ = 0, err = "copying the rows of an image failed";
    return ok;
}

}  // namespace bfuzed::muse
