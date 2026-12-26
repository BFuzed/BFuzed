#pragma once
// The pictures and videos of chat requests, as the API uses them: their sources are read under the image-source policy (serve/media_source.hpp) and prepared on the connection threads; the encoder runs
// later, on the engine thread, when the prompt reaches them (the MediaPrompt of the job). What a picture becomes is the model's: one implementation per encoder.
//   VisionService          serve/vision_service.hpp, the MoE model's
//   muse::PictureService   models/muse/pictures.hpp
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "prefill/media_prompt.hpp"
#include "serve/media_source.hpp"

namespace bfuzed {
struct MediaError {
    int status = 400;
    std::string code = "invalid_image";
    std::string message;
};

class MediaService {
public:
    virtual ~MediaService() = default;
    virtual bool video_on(std::string& why) const = 0;            // whether this process can read video (FFmpeg found)
    const MediaPolicy& policy() const { return policy_; }         // source / size limits used by prepare()

    // A request's pictures after reading and preprocessing.
    struct Prepared {
        std::vector<MediaLayout> layout;                          // in prompt order, for the prompt builder
        std::vector<std::shared_ptr<void>> items;                 // what the encoder reads of each
    };
    // Connection thread. `order` = ChatDialect::prompt_media. False with the client's error.
    bool prepare(const std::vector<MediaRef>& order, const MediaOrigin& origin, Prepared& out, MediaError& err);
    // After the prompt ids exist: the MediaPrompt of the job (`runs` from ChatDialect::build_prompt).
    std::shared_ptr<MediaPrompt> make_prompt(const Prepared& prep, const std::vector<MediaRun>& runs);

protected:
    MediaService(MediaPolicy policy, int max_concurrent_prepares) : policy_(std::move(policy)), prep_room_(max_concurrent_prepares) {}
    // The bytes of one source as groups for the prompt and an item for the encoder; not more than `max_concurrent_prepares` at a time.
    virtual bool prepare_item(const MediaRef& ref, const std::vector<uint8_t>& bytes, MediaLayout& layout, std::shared_ptr<void>& item, MediaError& err) = 0;
    // Gives the parts of a prompt their encoder: part i shows group owner[i].second of item owner[i].first.
    virtual void attach(MediaPrompt& prompt, std::vector<std::pair<std::shared_ptr<void>, size_t>> owner) = 0;

private:
    struct Turn {                                                 // to prepare a source; given back also when the preparation throws
        explicit Turn(MediaService& s);
        ~Turn();
        MediaService& s;
    };
    MediaPolicy policy_;
    std::mutex prep_mu_;
    std::condition_variable prep_cv_;
    int prep_room_;
};

}  // namespace bfuzed
