#pragma once
// Pictures and videos in chat requests: reading and preparing them on the connection threads, encoding them on the engine thread.
//
//   connection thread   prepare(): the sources of a request are read under the image-source policy (serve/media_source.hpp), decoded and cut into
//                       patches (vision/vision.hpp). What the prompt needs is known from that alone: every picture's grid, so its number of pad
//                       tokens, and a video group's time. The prompt is built, and a MediaPrompt (prefill/media_prompt.hpp) is attached to the job.
//   engine thread      the MediaPrompt's `resolve` encodes a picture when the prefill reaches for its rows (only the pictures beyond the point a
//                       cached prefix resumes from), through the VisionModule. In `dynamic` mode the encoder's device memory is lent by the engine
//                       (`set_lender`) for the pictures of one prompt.
// Encoded rows are kept in a small cache (host RAM) by the content hash of the picture, so a repeated question about the same picture does not
// encode it again even when no prompt prefix can be reused.
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "serve/media_service.hpp"

namespace bfuzed {
namespace vision { class VisionModule; }

struct VisionConfig {
    std::string mode = "off";               // --vision off|dynamic|cpu|<gpu index>
    std::string pack_path;                  // the model file the encoder weights are read from
    int video_max_tokens = 12288;           // --video-max-tokens: merged tokens of one video over all its groups
    std::string ffmpeg_dir;                 // --ffmpeg-dir
    MediaPolicy policy;                     // --image-url-host, --image-dir, --image-remote-only
    int max_concurrent_prepares = 4;        // pictures decoded and cut into patches at once (host memory)
    uint64_t row_cache_bytes = 512ull << 20;
};

class VisionService : public MediaService {
public:
    ~VisionService() override;
    // False with `err` for a bad mode, a pack without the vision tensors, or a failed encoder start. mode "off" makes no service (null).
    static bool create(const VisionConfig& cfg, std::unique_ptr<VisionService>& out, std::string& err);
    // create() and the first full-size encode, BEFORE the engine sizes its expert cache: the encoder's libraries load, and what the driver keeps
    // for them (cuBLAS and its fixed workspace, the weights on a GPU of their own) is then part of what the cache is sized around. In dynamic
    // mode the encode runs in a temporary device block; `set_lender` replaces it with the expert cache's slots afterwards.
    static bool start(const VisionConfig& cfg, std::shared_ptr<VisionService>& out, std::string& err);
    // Device memory the driver keeps for the encoder at rest, measured by start() (0 in the cpu mode).
    uint64_t resident_vram_bytes() const { return resident_vram_; }

    // Dynamic mode: where the encoder's device memory comes from (the engine's expert cache).
    void set_lender(std::function<void*(uint64_t, std::string&)> lend, std::function<void()> give_back);
    // The most device memory the lender can hand over now (bytes); a picture that needs more is refused with a clear message.
    void set_capacity(std::function<uint64_t()> lendable) { lendable_ = std::move(lendable); }
    // One full-size encode so that the first request pays no start-up (the lender must be set in dynamic mode).
    bool warm_up(std::string& err);

    bool dynamic() const { return dynamic_; }
    std::string describe() const;                 // start-up log: the mode, the weights, the video state
    bool video_on(std::string& why) const override;
    uint64_t host_bytes() const;                  // pinned host memory of the encoder weights

private:
    struct Item;
    explicit VisionService(const VisionConfig& cfg);
    bool prepare_item(const MediaRef& ref, const std::vector<uint8_t>& bytes, MediaLayout& layout, std::shared_ptr<void>& item, MediaError& err) override;
    void attach(MediaPrompt& prompt, std::vector<std::pair<std::shared_ptr<void>, size_t>> owner) override;
    bool encode_group(Item& item, size_t group, std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err);
    std::shared_ptr<const std::vector<uint16_t>> cache_get(uint64_t key);
    void cache_put(uint64_t key, std::shared_ptr<const std::vector<uint16_t>> rows);

    VisionConfig cfg_;
    std::unique_ptr<vision::VisionModule> module_;
    bool dynamic_ = false;
    uint64_t resident_vram_ = 0;
    std::function<uint64_t()> lendable_;
    // the encoded rows by content hash (the engine thread only)
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, std::pair<std::shared_ptr<const std::vector<uint16_t>>, std::list<uint64_t>::iterator>> cache_;
    uint64_t cache_bytes_ = 0;
};

}  // namespace bfuzed
