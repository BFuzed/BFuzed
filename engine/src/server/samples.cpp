#include "server/samples.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "util/whole_file.hpp"

namespace bfuzed {
Samples::Samples(Board& board) : board_(board) {
}

std::string Samples::read(const std::string& name) const {
    std::string text, err;
    Json j;
    if (name.find_first_of("/\\:") != std::string::npos || read_whole(folder_ + "/" + name + ".json", text, err) != FileRead::Yes || !json_parse(text, j, err)) return {};
    return json_dumps(j);                                     // in one line
}

void Samples::fill() {
    if (folder_.empty()) return;
    for (const TopicKind& k : Board::kinds()) {
        const std::string name = k.name, json = k.grows || !board_.get(name).empty() ? std::string() : read(name);
        if (json.empty()) continue;
        if (!k.live) board_.put(name, json);
        else board_.on_wanted(name, [this, json](const std::string& topic, bool on) {
            if (on && board_.get(topic).empty()) board_.put(topic, json);
        });
    }
}

bool Samples::answer(Asked& a) const {
    if (folder_.empty() || a.req.method != "GET" || a.path.compare(0, 4, "/v1/") != 0) return false;
    std::string name = a.path.substr(4);
    std::replace(name.begin(), name.end(), '/', '_');
    const std::string json = read(name);
    if (json.empty()) return false;
    Json j;
    std::string err;
    if (json_parse(json, j, err) && j.get("throws")) throw std::runtime_error(j.get("throws")->s);
    a.reply(json);
    return true;
}

}  // namespace bfuzed
