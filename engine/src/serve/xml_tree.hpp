#pragma once
// A small tolerant XML reader for the parts of Office files: elements, attributes, namespaces and the character data of an element
// that comes before its first child element. It is not a validating parser; nothing is fetched and only the five predefined entities
// and numeric character references are expanded.
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bfuzed::xml {
using NodeId = int32_t;
constexpr NodeId kNone = -1;

struct Limits {
    uint32_t max_depth = 200;         // open elements at once
    uint32_t max_nodes = 4000000;     // elements in one document
};

class Tree {
public:
    // Reads a whole document. False with a message in `err` for malformed input. The source is copied where needed: it may be
    // released afterwards.
    bool parse(std::string_view source, std::string& err, const Limits& limits = Limits());

    NodeId root() const { return root_; }
    size_t size() const { return nodes_.size(); }
    NodeId first_child(NodeId n) const { return nodes_[n].first_child; }
    NodeId next_sibling(NodeId n) const { return nodes_[n].next; }

    // True when the local name is `local` and the namespace URI is `ns` (the empty URI matches elements in no namespace).
    bool is(NodeId n, std::string_view ns, std::string_view local) const;
    std::string_view local_name(NodeId n) const;
    std::string_view namespace_uri(NodeId n) const { return uris_[nodes_[n].ns]; }
    // The character data between the element's start tag and its first child element (entities decoded, CDATA included).
    std::string_view text(NodeId n) const;
    // The first attribute with that local name and namespace URI (the empty URI = no namespace); false when there is none.
    bool attr(NodeId n, std::string_view ns, std::string_view local, std::string& value) const;

    // Calls fn(id) for `n` and then for all its descendants in document order.
    template <class Fn>
    void walk(NodeId n, Fn&& fn) const {
        const NodeId end = nodes_[n].last;
        for (NodeId id = n; id <= end; ++id) fn(id);
    }

private:
    friend class Reader;
    struct Node {
        uint32_t name_off = 0, name_len = 0;     // local name, in pool_
        uint32_t text_off = 0, text_len = 0;     // character data, in pool_
        uint32_t ns = 0;                         // index into uris_
        uint32_t attr_begin = 0, attr_count = 0;
        NodeId first_child = kNone;
        NodeId next = kNone;
        NodeId last = 0;                         // the last node of this element's subtree (nodes are numbered in document order)
    };
    struct Attr {
        uint32_t name_off, name_len;
        uint32_t ns;
        uint32_t value_off, value_len;
    };
    std::vector<Node> nodes_;
    std::vector<Attr> attrs_;
    std::string pool_;
    std::vector<std::string> uris_;
    NodeId root_ = kNone;
};

}  // namespace bfuzed::xml
