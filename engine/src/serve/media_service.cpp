#include "serve/media_service.hpp"
#include "util/console.hpp"

#include <cstdio>

namespace bfuzed {
namespace {
constexpr uint64_t kRequestMediaBytes = 1ull << 30;   // the sources of one request, as read
}

MediaService::Turn::Turn(MediaService& m) : s(m) {
    std::unique_lock<std::mutex> lk(s.prep_mu_);
    s.prep_cv_.wait(lk, [&] { return s.prep_room_ > 0; });
    --s.prep_room_;
}
MediaService::Turn::~Turn() {
    { std::lock_guard<std::mutex> lk(s.prep_mu_); ++s.prep_room_; }
    s.prep_cv_.notify_one();
}

bool MediaService::prepare(const std::vector<MediaRef>& order, const MediaOrigin& origin, Prepared& out, MediaError& err) {
    out = Prepared{};
    uint64_t total = 0;
    MediaLimits limits;
    for (const MediaRef& ref : order) {
        const bool video = ref.kind == MediaRef::Video;
        if (video) {
            std::string why;
            if (!video_on(why)) {
                err.message = "this server cannot read video: " + why;
                return false;
            }
        }
        std::vector<uint8_t> bytes;
        std::string client, log;
        if (!read_media_source(ref.source, video ? MediaKind::Video : MediaKind::Image, policy_, origin, limits, bytes, client, log)) {
            console::detail("%s\n", console::reason(log));
            err.message = client;
            return false;
        }
        total += bytes.size();
        if (total > kRequestMediaBytes) {
            err.message = std::string("the request's ") + (video ? "videos" : "images") + " are larger than " + std::to_string(kRequestMediaBytes >> 20) + " MiB";
            return false;
        }
        MediaLayout layout;
        layout.video = video;
        std::shared_ptr<void> item;
        {
            const Turn turn(*this);
            if (!prepare_item(ref, bytes, layout, item, err)) return false;
        }
        out.layout.push_back(std::move(layout));
        out.items.push_back(std::move(item));
    }
    return true;
}

std::shared_ptr<MediaPrompt> MediaService::make_prompt(const Prepared& prep, const std::vector<MediaRun>& runs) {
    auto mp = std::make_shared<MediaPrompt>();
    std::vector<std::pair<std::shared_ptr<void>, size_t>> owner;
    size_t k = 0;
    for (size_t i = 0; i < prep.items.size(); ++i)
        for (size_t g = 0; g < prep.layout[i].groups.size(); ++g, ++k) {
            const MediaRun& r = runs[k];
            MediaPart part;
            part.start = r.start;
            part.rows = r.group.rows;
            part.nx = r.group.nx;
            part.ny = r.group.ny;
            part.hash = r.group.hash;
            mp->parts.push_back(std::move(part));
            owner.emplace_back(prep.items[i], g);
        }
    attach(*mp, std::move(owner));
    return mp;
}

}  // namespace bfuzed
