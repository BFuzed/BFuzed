#include "server/log_topic.hpp"

#include "util/json_out.hpp"

namespace bfuzed {
namespace {
constexpr size_t kFirst = 500;                                // lines that a new reader gets; older ones he asks for

std::string list(const std::vector<runlog::Line>& lines) {
    JsonArray a;
    for (const runlog::Line& l : lines) a(Raw{to_json(l)});
    return a.str();
}

}  // namespace

std::string to_json(const runlog::Line& l) {
    return JsonObject()("n", l.n)("time", l.time)("level", console::level_name(l.level))("from", l.engine ? "engine" : "server")("text", l.text).str();
}

LogTopic::LogTopic(Board& board) : board_(board) {
    board_.grows("log", {
        [](uint64_t& newest) {
            const std::vector<runlog::Line> lines = runlog::after(0, kFirst);
            newest = lines.empty() ? 0 : lines.back().n;
            return "{\"lines\":" + list(lines) + "}";
        },
        [](uint64_t behind, uint64_t& newest) -> std::string {
            const std::vector<runlog::Line> lines = runlog::after(behind, runlog::kKept);
            if (!lines.empty() && behind > 0 && lines.front().n != behind + 1) return {};                  // what came between is not in memory any more
            newest = lines.empty() ? behind : lines.back().n;
            return list(lines);
        }});
    board_.on_wanted("log", [this](const std::string&, bool on) {
        if (heard_) runlog::forget(std::exchange(heard_, 0));
        if (on) heard_ = runlog::listen([this](const runlog::Line&) { board_.grown("log"); });
    });
}

LogTopic::~LogTopic() {
    if (heard_) runlog::forget(heard_);
}

}  // namespace bfuzed
