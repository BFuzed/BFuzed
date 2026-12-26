#include <string>
#include <vector>

#include "serve/dialects.hpp"

namespace bfuzed {
void LogprobBuf::add(LogprobEntry::Channel channel, int call, std::string entry) {
    switch (channel) {
        case LogprobEntry::Content: content.push_back(std::move(entry)); break;
        case LogprobEntry::Reasoning: reasoning.push_back(std::move(entry)); break;
        case LogprobEntry::Tool: tools[call].push_back(std::move(entry)); break;
    }
}

bool LogprobBuf::empty() const {
    if (!content.empty() || !reasoning.empty()) return false;
    for (const auto& kv : tools)
        if (!kv.second.empty()) return false;
    return true;
}

std::string json_list(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ',';
        out += items[i];
    }
    out += ']';
    return out;
}

std::string logprobs_object(const LogprobBuf& buf, bool refusal) {
    std::string out = "{\"content\":" + json_list(buf.content);
    if (!buf.reasoning.empty()) out += ",\"reasoning_content\":" + json_list(buf.reasoning);
    if (!buf.tools.empty()) {
        out += ",\"tool_calls\":[";
        bool first = true;
        for (const auto& kv : buf.tools) {   // the map keeps the calls in ascending order
            if (!first) out += ',';
            first = false;
            out += "{\"index\":" + std::to_string(kv.first) + ",\"content\":" + json_list(kv.second) + "}";
        }
        out += ']';
    }
    if (refusal) out += ",\"refusal\":null";
    out += '}';
    return out;
}

}  // namespace bfuzed
