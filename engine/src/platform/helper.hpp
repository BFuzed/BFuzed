#pragma once
// A program of ours that works for this one for a while: it says lines on its standard output, and ends when its standard input does. It has no window, and it never outlives this process.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed {
class Helper {
public:
    // `line`: each line it says; `ended`: its exit code, the last word. Both on a thread of the helper.
    Helper(std::function<void(const std::string& line)> line, std::function<void(int code)> ended = {});
    ~Helper();                                                // lets go of it. One that has not ended after a second is ended by force
    Helper(const Helper&) = delete;
    Helper& operator=(const Helper&) = delete;

    bool start(const std::string& program, const std::vector<std::string>& words, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Everything that it says until it ends; empty: it could not be started, or it took longer than so many seconds.
std::optional<std::string> ask_helper(const std::string& program, const std::vector<std::string>& words, double seconds);

}  // namespace bfuzed
