#pragma once
// The pictures of a prompt while it is read (prompt.hpp). Their rows are made just before the chunk that needs them, several pictures in one pass of the tower, and dropped behind it:
// a long video never lies in RAM as a whole.
#include "models/muse/prompt.hpp"
#include "models/muse/prompt_reuse.hpp"
#include "prefill/media_prompt.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
// How a prompt of n tokens with these pictures (null: none) is read.
inline PromptShape shape_of(int64_t n, const MediaPrompt* media) {
    return PromptShape(n, media && !media->parts.empty() ? int64_t{media->parts.back().start} + media->parts.back().rows : 0);
}

class PromptPictures {
public:
    // `media`: of the job; null for text. The caches hold the tokens before `from`: what lies there is not made. All other positions here count from `from`.
    PromptPictures(MediaPrompt* media, int64_t from) : media_(media) {
        if (!media) return;
        for (size_t i = 0; i < media->parts.size(); ++i) {
            const MediaPart& p = media->parts[i];
            if (p.start + p.rows <= from) continue;
            part_.push_back(static_cast<int>(i));
            rows_.push_back({static_cast<int>(p.start - from), p.rows, nullptr});      // one that begins before `from` has a negative place
        }
        x_.resize(rows_.size());
    }
    ~PromptPictures() { if (media_ && media_->finish) media_->finish(); }              // the tower gives its memory back
    PromptPictures(const PromptPictures&) = delete;
    PromptPictures& operator=(const PromptPictures&) = delete;

    bool any() const { return !rows_.empty(); }
    const std::vector<PromptRows>& rows() const { return rows_; }                     // for PromptPath::read; x is set by ready()
    // Before the chunk that begins at `done` and ends at `end` at the latest.
    bool ready(int64_t done, int64_t end, std::string& err) {
        std::vector<int> parts;
        std::vector<float*> out;
        for (size_t i = 0; i < rows_.size(); ++i) {
            PromptRows& r = rows_[i];
            if (int64_t{r.at} + r.rows <= done) x_[i].reset(), r.x = nullptr;          // the copies of earlier chunks have read it: from memory that is not pinned they do so before they return
            else if (r.at < end && !r.x) {
                x_[i].reset(new float[static_cast<size_t>(r.rows) * kWidth]);
                r.x = x_[i].get();
                parts.push_back(part_[i]);
                out.push_back(x_[i].get());
            }
        }
        return parts.empty() || media_->encode(parts, out, err);
    }

private:
    MediaPrompt* media_;
    std::vector<int> part_;                                   // of media_->parts
    std::vector<PromptRows> rows_;
    std::vector<std::unique_ptr<float[]>> x_;
};

}  // namespace bfuzed::muse
