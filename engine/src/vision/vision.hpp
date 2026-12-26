#pragma once
// The vision module: images and video -> embedding rows for the language model.
//
// A picture is decoded (stb_image), fitted to the processor's size rules, normalised and cut into 16x16 patches
// (`preprocess_image`); the vision encoder (27 layers, width 1152, 2x2 merge, out width 2048) turns the patches of one
// picture into `tokens` rows of BF16 values, `hidden` (2048) per row, which the engine puts in the prompt in place of the
// picture's pad tokens. A video is decoded with FFmpeg's shared libraries loaded at run time (`decode_video`), sampled and
// cut into groups of two frames; each group is one picture with its own grid and its time in the prompt.
//
// The encoder weights (`model.visual.*`, BF16) are read raw from the model pack into page-locked host RAM. Where the encoder
// runs is the `--vision` mode:
//   off          no encoder; the module is never created.
//   dynamic      in this process, on the engine's main GPU, in a device region lent by the caller for the length of a
//                request (`RegionLender`: the engine lends a block of its own VRAM, e.g. the last slots of its expert cache, and takes it back);
//                no VRAM at rest, only the pinned RAM.
//   cpu          on the CPU (AVX2 and FMA); no VRAM at all, much slower.
//   <gpu index>  in this process, on that GPU, with the weights resident there; no lender needed.
// The two GPU modes give bitwise identical embeddings (same picture, same rows, whatever the region); the CPU rows agree to rounding
// (cosine above 0.9998, differences in the last bf16 bits).
//
// Threading: `VisionModule::encode_*` calls are serialised by the caller (one picture at a time); `preprocess_image` and
// `decode_video` are pure host work and may run on any thread, also in parallel with an encode.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::vision {
// ---------------------------------------------------------------------------------------------------------------------
// The model's vision constants (config.json `vision_config`, preprocessor_config.json, video_preprocessor_config.json).

inline constexpr int kHidden = 2048;                 ///< width of an output row (`out_hidden_size`)
inline constexpr int kPatch = 16;                    ///< pixels per patch side
inline constexpr int kMerge = 2;                     ///< patches per merged token side
inline constexpr int kMaxImageTokens = 16384;        ///< image `longest_edge` 16,777,216 px = 16,384 merged tokens
inline constexpr int kMinImageTokens = 64;           ///< image `shortest_edge` 65,536 px = 64 merged tokens
inline constexpr int kDefaultVideoMaxTokens = 12288; ///< video `longest_edge` 25,165,824 = 12,288 merged tokens (`--video-max-tokens`)
inline constexpr int64_t kMaxImagePixels = 64ll << 20;   ///< a decode guard: a larger picture is refused before any pixel is allocated

/// Token ids of the model (config.json).
inline constexpr int32_t kImagePadId = 248056;
inline constexpr int32_t kVideoPadId = 248057;
inline constexpr int32_t kVisionStartId = 248053;
inline constexpr int32_t kVisionEndId = 248054;

// ---------------------------------------------------------------------------------------------------------------------
// Mode.

enum class Mode { Off, Dynamic, Cpu, Gpu };

struct ModeSetting {
    Mode mode = Mode::Off;
    int gpu = -1;   ///< Mode::Gpu: the CUDA device index
    /// "off", "dynamic", "cpu" or a decimal GPU index. False with `err` for anything else.
    static bool parse(const std::string& text, ModeSetting& out, std::string& err);
    std::string text() const;   ///< the flag value that parses back to this setting
};

// ---------------------------------------------------------------------------------------------------------------------
// The lent device room (dynamic mode).

/// Where a region's device memory comes from: `lend(bytes, err)` returns a device pointer (aligned to 256 bytes) to at least `bytes`
/// of memory the caller does not use meanwhile, valid until `give_back()`; nullptr with `err` when it cannot. `give_back()` runs
/// once the region is released, after the last picture of a request. Both run on the thread that calls `encode_*` /
/// `finish_request`, with the main GPU current. Without a lender the region is cudaMalloc'ed (and freed) by the module.
/// In dynamic mode every device buffer of the module (weights copy and work buffers) lives inside the lent region, and only during a
/// request; the product library's own context stays (see `warm_up`).
struct RegionLender {
    std::function<void*(uint64_t, std::string&)> lend;
    std::function<void()> give_back;
};

// ---------------------------------------------------------------------------------------------------------------------
// Preprocessing: pictures.

/// What the encoder reads for one picture: patch rows and the canvas, plus the picture's grid in merged tokens.
struct Grid {
    int t = 1;   ///< frames of the group in merged units (1: an image, and each video group is one picture)
    int h = 0;   ///< merged rows    = canvas height / 32
    int w = 0;   ///< merged columns = canvas width  / 32
    int tokens() const { return t * h * w; }
};

struct PreparedPicture {
    Grid grid;
    int canvas_w = 0, canvas_h = 0;   ///< pixels after the resize (multiples of 32)
    int src_w = 0, src_h = 0;         ///< the decoded picture's size
    /// [grid.h*2 * grid.w*2 patches][768] floats in merge order for an image, [..][1536] for a video group (channel, frame of
    /// the pair, row, column), normalised to [-1, 1].
    std::vector<float> patches;
    bool video_group = false;
};

/// JPEG, PNG, BMP or GIF (first frame) bytes -> one prepared picture (smart resize: a multiple of 32 pixels per side, area
/// within [kMinImageTokens, `max_tokens`] merged tokens, bicubic; the Qwen processor's rules). False with `err` for an
/// undecodable picture, one over kMaxImagePixels, or an aspect ratio past 200.
bool preprocess_image(const uint8_t* data, size_t len, PreparedPicture& out, std::string& err, int max_tokens = kMaxImageTokens);

// ---------------------------------------------------------------------------------------------------------------------
// Video.

struct VideoParams {
    double fps = 2.0;               ///< frames sampled per second of the source (a request may set 0 < fps <= 60)
    int min_frames = 4;
    int max_frames = 768;           ///< a request may set 4..768
    int max_tokens = kDefaultVideoMaxTokens;   ///< merged tokens over all groups (`--video-max-tokens`)
};

/// A decoded, sampled video: its groups as prepared pictures (patches already cut) and each group's time in seconds.
struct VideoClip {
    std::vector<PreparedPicture> groups;
    std::vector<double> times;      ///< one per group: the mean of its two frames' `index / fps`
    int canvas_w = 0, canvas_h = 0; ///< every frame's size after the resize
    int src_w = 0, src_h = 0;
    int64_t source_frames = 0;
    double source_fps = 0;
    std::vector<int64_t> indices;   ///< the sampled source frame indices
    int tokens() const;             ///< merged tokens over all groups
};

/// Whether this process can read video (FFmpeg 6..9 shared libraries found). The same text is what `decode_video` returns as
/// its error when video is off. `ffmpeg_dir` (the `--ffmpeg-dir` flag) is searched first, then the directory of the
/// executable, then PATH; set it before the first call (the libraries stay loaded for the process).
void set_ffmpeg_dir(const std::string& dir);
bool video_available(std::string& status);

/// Decodes the video file at `path` (UTF-8), samples frames as the model's processor does (`params.fps` per second, between
/// `min_frames` and `max_frames`, evenly spaced; every frame scaled to one canvas so that the whole video fits
/// `params.max_tokens`; the two frames of a group are one picture) and cuts them into patch rows. False with `err` for a file
/// FFmpeg cannot read, a video past a guard, or when video is off (the reason is in `err`).
bool decode_video(const std::string& path, const VideoParams& params, VideoClip& out, std::string& err);

/// Spools `bytes` to a temporary file (deleted afterwards) and calls `decode_video`.
bool decode_video_bytes(const uint8_t* bytes, size_t len, const VideoParams& params, VideoClip& out, std::string& err);

// ---------------------------------------------------------------------------------------------------------------------
// M-RoPE positions (Qwen3-VL get_rope_index).

struct MediaGrid {
    int64_t rows = 0, nx = 0, ny = 0;   ///< merged tokens of one picture or video group: nx columns, ny rows, rows = nx * ny
};

/// The grid of a prepared picture, in merged tokens.
inline MediaGrid media_grid(const Grid& g) { return {(int64_t) g.tokens(), g.w, (int64_t) g.h * g.t}; }

// ---------------------------------------------------------------------------------------------------------------------
// The module.

struct Options {
    ModeSetting mode;
    int threads = 0;                    ///< CPU encoder threads (<= 0: all cores)
    int max_image_tokens = kMaxImageTokens;
    bool pinned = true;                 ///< page-locked host copy of the weights (dynamic and gpu modes)
};

/// BF16 rows of one encode, on a device and optionally on the host.
struct Embeddings {
    std::vector<Grid> grids;            ///< one per picture encoded, in order
    int tokens = 0;                     ///< sum of the grids' tokens
    int hidden = kHidden;
    int device = -1;                    ///< the device `d_rows` lives on
    void* d_rows = nullptr;             ///< [tokens][hidden] BF16 on `device`; owned by this object (freed on destruction / reset)
    std::vector<uint16_t> host_rows;    ///< [tokens][hidden] BF16 bits, filled when `want_host` was set
    Embeddings() = default;
    Embeddings(const Embeddings&) = delete;
    Embeddings& operator=(const Embeddings&) = delete;
    Embeddings(Embeddings&& o) noexcept;
    Embeddings& operator=(Embeddings&& o) noexcept;
    ~Embeddings();
    /// Makes room for `total_tokens` rows on `dev` (keeps the rows already there).
    bool reserve(int dev, int total_tokens, std::string& err);
    int capacity_tokens = 0;
    void reset();
};

struct EncodeTarget {
    int device = 0;                     ///< where `d_rows` is wanted (the engine's main GPU); a peer copy is made when the encoder ran elsewhere
    void* stream = nullptr;             ///< cudaStream_t of the caller on `device`: the rows are complete on it when the call returns
                                        ///< (the encoder itself runs on its own stream and synchronises before returning)
    bool want_host = false;             ///< also fill `host_rows`
    bool want_device = true;            ///< fill `d_rows` (a cudaMalloc'ed buffer on `device`, made while the call runs). Dynamic mode with a lender:
                                        ///< the lent block is the only device memory available during a call, so ask for the host rows only
};

class VisionModule {
public:
    ~VisionModule();
    VisionModule(const VisionModule&) = delete;
    VisionModule& operator=(const VisionModule&) = delete;

    /// Reads `model.visual.*` raw from the pack at `pack_path` (models/model_d16.bfuzed) into host RAM and, for the gpu mode,
    /// uploads them; refuses a pack whose vision tensors do not match the model's vision_config (names, shapes, dtypes; the
    /// reason in `err`). The mode must not be Off.
    static bool create(const std::string& pack_path, const Options& opt, std::unique_ptr<VisionModule>& out, std::string& err);

    /// One small encode of a grey picture so that the first real picture pays no library start-up (the product library's first use
    /// takes about 5 s and a few tens of MiB of device memory for its context and kernels, which come from the driver, not from the
    /// lent block: call it before the engine sizes its device memory). Dynamic mode needs the lender: call `set_lender` first. False
    /// with `err` when it fails.
    bool warm_up(std::string& err);

    /// Dynamic mode: where the device memory comes from.
    void set_lender(RegionLender lender);

    /// Device bytes the encoder needs for a picture of `tokens` merged tokens (dynamic mode: what `lend` is asked for).
    size_t region_bytes(int tokens) const;
    /// Page-locked / ordinary host bytes held by the weights.
    size_t host_weight_bytes() const;
    Mode mode() const;
    int gpu() const;                    ///< Mode::Gpu: the device; else -1
    std::string describe() const;      ///< one line for the log: mode, weights MiB, device bytes at rest

    /// Encodes one prepared picture (an image, or one video group). Appends its rows to `out` (rows of earlier pictures of the
    /// same request stay): call once per picture of a request, with the same `out`, then `finish_request`. Dynamic mode opens
    /// (or grows) the device region through the lender on the first picture of a request.
    bool encode_picture(const PreparedPicture& pic, const EncodeTarget& target, Embeddings& out, std::string& err);

    /// After the last picture of a request: drops the device region and runs the lender's `give_back` (dynamic mode); a no-op
    /// otherwise. Safe to call with no region open.
    void finish_request();

private:
    VisionModule();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bfuzed::vision
