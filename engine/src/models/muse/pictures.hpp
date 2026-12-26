#pragma once
// Pictures and videos of Muse Glimmer for the server. Their files become frames on the connection threads. Their rows are made when the prompt path asks a job's MediaPrompt for them
// (MediaPrompt::encode), by the tower (vision/vision.hpp), and the latest ones are kept: a conversation whose cells were given up is read again without encoding its pictures again.
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "models/muse/vision/vision.hpp"
#include "serve/media_service.hpp"

namespace bfuzed::muse {
class PictureService : public MediaService {
public:
    explicit PictureService(const MediaPolicy& policy) : MediaService(policy, 4) {}

    // The tower: on the engine's thread, before the engine counts the card's free memory. `in_ram`: its weights stay in pinned RAM (2.7 GB); otherwise every pass reads them from the
    // model file. `ffmpeg_dir`: where video input looks for FFmpeg first.
    bool open(const std::string& model_file, bool in_ram, const std::string& ffmpeg_dir, std::string& err);
    // What the card must have free while pictures are encoded; nothing of it is held between requests.
    static uint64_t card_bytes() { return MuseVision::region_bytes(MuseVision::kPassPatches); }

    bool video_on(std::string& why) const override { return vision::video_available(why); }
    std::string describe() const;                                 // after open(): two lines for the log

private:
    struct Rows { uint64_t hash; std::vector<float> x; };

    bool prepare_item(const MediaRef& ref, const std::vector<uint8_t>& bytes, MediaLayout& layout, std::shared_ptr<void>& item, MediaError& err) override;
    void attach(MediaPrompt& prompt, std::vector<std::pair<std::shared_ptr<void>, size_t>> owner) override;
    bool encode(const std::vector<const MediaFrames*>& pics, const std::vector<float*>& out, std::string& err);

    std::unique_ptr<MuseVision> vision_;
    std::list<Rows> kept_;                                        // the latest first; engine thread
    size_t kept_bytes_ = 0;
};

}  // namespace bfuzed::muse
