#pragma once
// Stop-string matching over a stream of text pieces: text that could still turn into a stop string is held back until it is decided.
#include <string>
#include <vector>

namespace bfuzed {
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops);
    // Returns the text that is safe to emit after `text` was appended to the stream. After a hit it returns the text before the match and then
    // nothing more.
    std::string push(const std::string& text);
    // Releases the held tail when the stream ends without a hit.
    std::string flush();
    bool hit() const { return hit_; }
    // The stop string that was hit (empty before a hit).
    const std::string& matched() const { return matched_; }
    bool empty() const { return stops_.empty(); }

private:
    void note_match(const std::string& buf, size_t at);
    std::vector<std::string> stops_;
    std::string held_;
    std::string matched_;
    bool hit_ = false;
};

}  // namespace bfuzed
