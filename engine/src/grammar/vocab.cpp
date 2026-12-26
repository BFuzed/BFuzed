// vocab.cpp - the vocabulary's byte trie.
#include <algorithm>
#include <atomic>

#include "grammar/grammar.hpp"

namespace bfuzed::grammar {
Vocab::Vocab(std::vector<std::string> bytes, std::vector<int32_t> end_ids) : bytes_(std::move(bytes)), end_ids_(std::move(end_ids)) {
    static std::atomic<uint64_t> counter{0};
    id_ = ++counter;

    const size_t n = bytes_.size();
    std::vector<uint8_t> is_end(n, 0);
    for (int32_t e : end_ids_)
        if (e >= 0 && static_cast<size_t>(e) < n) is_end[static_cast<size_t>(e)] = 1;

    // tokens that can be text, in byte order: the trie is then built in one pass over the common prefixes
    std::vector<uint32_t> order;
    order.reserve(n);
    for (size_t id = 0; id < n; ++id)
        if (!bytes_[id].empty() && !is_end[id]) order.push_back(static_cast<uint32_t>(id));
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const int c = bytes_[a].compare(bytes_[b]);
        return c != 0 ? c < 0 : a < b;
    });

    std::vector<uint32_t> parent{0};   // node 0: the root
    std::vector<uint8_t> parent_byte{0};
    std::vector<std::pair<uint32_t, int32_t>> token_node;   // (node, token id)
    token_node.reserve(order.size());
    std::vector<uint32_t> path{0};   // nodes along the previous token
    const std::string* prev = nullptr;
    for (uint32_t id : order) {
        const std::string& s = bytes_[id];
        size_t lcp = 0;
        if (prev) {
            const size_t m = std::min(prev->size(), s.size());
            while (lcp < m && (*prev)[lcp] == s[lcp]) ++lcp;
        }
        path.resize(lcp + 1);
        for (size_t i = lcp; i < s.size(); ++i) {
            const uint32_t node = static_cast<uint32_t>(parent.size());
            parent.push_back(path.back());
            parent_byte.push_back(static_cast<uint8_t>(s[i]));
            path.push_back(node);
        }
        token_node.emplace_back(path.back(), static_cast<int32_t>(id));
        prev = &s;
    }

    const size_t nodes = parent.size();
    trie_.child_begin.assign(nodes + 1, 0);
    for (size_t v = 1; v < nodes; ++v) ++trie_.child_begin[parent[v] + 1];
    for (size_t v = 0; v < nodes; ++v) trie_.child_begin[v + 1] += trie_.child_begin[v];
    trie_.child_byte.resize(nodes ? nodes - 1 : 0);
    trie_.child_node.resize(nodes ? nodes - 1 : 0);
    {
        std::vector<uint32_t> fill(trie_.child_begin.begin(), trie_.child_begin.end() - 1);
        for (size_t v = 1; v < nodes; ++v) {
            const uint32_t at = fill[parent[v]]++;
            trie_.child_byte[at] = parent_byte[v];
            trie_.child_node[at] = static_cast<uint32_t>(v);
        }
    }
    trie_.tok_begin.assign(nodes + 1, 0);
    for (const auto& tn : token_node) ++trie_.tok_begin[tn.first + 1];
    for (size_t v = 0; v < nodes; ++v) trie_.tok_begin[v + 1] += trie_.tok_begin[v];
    trie_.tok.resize(token_node.size());
    {
        std::vector<uint32_t> fill(trie_.tok_begin.begin(), trie_.tok_begin.end() - 1);
        for (const auto& tn : token_node) trie_.tok[fill[tn.first]++] = tn.second;
    }
}

}  // namespace bfuzed::grammar
