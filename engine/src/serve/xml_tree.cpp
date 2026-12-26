#include "xml_tree.hpp"

#include "doc_text.hpp"

namespace bfuzed::xml {
namespace {
inline bool is_blank(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

}  // namespace

// The state of one parse. Lives only inside Tree::parse().
class Reader {
public:
    Reader(Tree& t, std::string_view src, std::string& err, const Limits& lim) : t_(t), s_(src), err_(err), lim_(lim) {}

    bool run();

private:
    struct Open {
        NodeId node;
        size_t qname_off, qname_len;     // the qualified name as written, in the source
        size_t scope_mark;               // size of scope_ before the element's own declarations
        NodeId last_child;
        bool text_open;                  // no child element has started yet
    };
    struct Binding {
        std::string prefix;
        bool is_default;
        uint32_t uri;
    };
    struct RawAttr {
        size_t name_off, name_len, value_off, value_len;
    };

    bool fail(const char* msg) {
        err_ = msg;
        return false;
    }
    bool fail(const std::string& msg) {
        err_ = msg;
        return false;
    }

    bool decode(std::string_view in, std::string& out);
    uint32_t intern(const std::string& uri);
    uint32_t lookup_prefix(std::string_view prefix) const;
    uint32_t lookup_default() const;
    bool add_text(size_t from, size_t to);
    bool comment(size_t& i);
    bool cdata(size_t& i);
    bool instruction(size_t& i);
    bool declaration(size_t& i);
    bool closing_tag(size_t& i);
    bool start_tag(size_t& i);

    Tree& t_;
    std::string_view s_;
    std::string& err_;
    Limits lim_;
    std::vector<Open> open_;
    std::vector<Binding> scope_;
    std::vector<RawAttr> raw_;      // the attributes of the start tag being read (kept between tags to avoid allocations)
    std::string decoded_;
    std::unordered_map<std::string, uint32_t> uri_ids_;
    bool root_seen_ = false;
    bool root_closed_ = false;
};

bool Reader::decode(std::string_view in, std::string& out) {
    size_t i = 0;
    while (i < in.size()) {
        const size_t amp = in.find('&', i);
        if (amp == std::string_view::npos) {
            out.append(in.substr(i));
            return true;
        }
        out.append(in.substr(i, amp - i));
        const size_t semi = in.find(';', amp + 1);
        if (semi == std::string_view::npos || semi - amp > 12) return fail("an entity is not terminated");
        const std::string_view body = in.substr(amp + 1, semi - amp - 1);
        if (body == "lt") out.push_back('<');
        else if (body == "gt") out.push_back('>');
        else if (body == "amp") out.push_back('&');
        else if (body == "quot") out.push_back('"');
        else if (body == "apos") out.push_back('\'');
        else if (body.size() >= 2 && body[0] == '#') {
            const bool hex = body[1] == 'x' || body[1] == 'X';
            const std::string_view digits = body.substr(hex ? 2 : 1);
            if (digits.empty()) return fail("an empty character reference");
            uint32_t value = 0;
            for (const char c : digits) {
                int d = -1;
                if (c >= '0' && c <= '9') d = c - '0';
                else if (hex && c >= 'a' && c <= 'f') d = c - 'a' + 10;
                else if (hex && c >= 'A' && c <= 'F') d = c - 'A' + 10;
                if (d < 0) return fail("a bad character reference");
                value = value * (hex ? 16u : 10u) + static_cast<uint32_t>(d);
                if (value > 0x10FFFF) return fail("a character reference is out of range");
            }
            if (value == 0 || (value >= 0xD800 && value <= 0xDFFF)) return fail("a character reference is not a character");
            doctext::append_utf8(out, value);
        } else {
            return fail("undefined entity &" + std::string(body) + ";");
        }
        i = semi + 1;
    }
    return true;
}

uint32_t Reader::intern(const std::string& uri) {
    if (uri.empty()) return 0;
    auto it = uri_ids_.find(uri);
    if (it != uri_ids_.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(t_.uris_.size());
    t_.uris_.push_back(uri);
    uri_ids_.emplace(uri, id);
    return id;
}

uint32_t Reader::lookup_prefix(std::string_view prefix) const {
    for (size_t k = scope_.size(); k-- > 0;)
        if (!scope_[k].is_default && scope_[k].prefix == prefix) return scope_[k].uri;
    return 0;
}

uint32_t Reader::lookup_default() const {
    for (size_t k = scope_.size(); k-- > 0;)
        if (scope_[k].is_default) return scope_[k].uri;
    return 0;
}

bool Reader::add_text(size_t from, size_t to) {
    if (open_.empty() || !open_.back().text_open || from >= to) return true;
    Tree::Node& node = t_.nodes_[open_.back().node];
    if (node.text_len == 0) node.text_off = static_cast<uint32_t>(t_.pool_.size());
    const size_t before = t_.pool_.size();
    if (!decode(s_.substr(from, to - from), t_.pool_)) return false;
    node.text_len += static_cast<uint32_t>(t_.pool_.size() - before);
    return true;
}

bool Reader::comment(size_t& i) {
    const size_t end = s_.find("-->", i + 4);
    if (end == std::string_view::npos) return fail("a comment is not terminated");
    i = end + 3;
    return true;
}

bool Reader::cdata(size_t& i) {
    const size_t from = i + 9;
    const size_t end = s_.find("]]>", from);
    if (end == std::string_view::npos) return fail("a CDATA section is not terminated");
    if (!open_.empty() && open_.back().text_open && end > from) {
        Tree::Node& node = t_.nodes_[open_.back().node];
        if (node.text_len == 0) node.text_off = static_cast<uint32_t>(t_.pool_.size());
        t_.pool_.append(s_.substr(from, end - from));
        node.text_len += static_cast<uint32_t>(end - from);
    }
    i = end + 3;
    return true;
}

bool Reader::instruction(size_t& i) {
    const size_t end = s_.find("?>", i + 2);
    if (end == std::string_view::npos) return fail("a processing instruction is not terminated");
    i = end + 2;
    return true;
}

bool Reader::declaration(size_t& i) {
    int depth = 0;
    for (size_t k = i + 2; k < s_.size(); ++k) {
        const char c = s_[k];
        if (c == '[') ++depth;
        else if (c == ']') { if (depth > 0) --depth; }
        else if (c == '>' && depth == 0) {
            i = k + 1;
            return true;
        }
    }
    return fail("a declaration is not terminated");
}

bool Reader::closing_tag(size_t& i) {
    const size_t gt = s_.find('>', i + 2);
    if (gt == std::string_view::npos) return fail("a closing tag is not terminated");
    size_t end = gt;
    while (end > i + 2 && is_blank(s_[end - 1])) --end;
    const std::string_view name = s_.substr(i + 2, end - (i + 2));
    if (open_.empty() || s_.substr(open_.back().qname_off, open_.back().qname_len) != name)
        return fail("a closing tag does not match its element");
    scope_.resize(open_.back().scope_mark);
    t_.nodes_[open_.back().node].last = static_cast<NodeId>(t_.nodes_.size()) - 1;
    open_.pop_back();
    if (open_.empty()) root_closed_ = true;
    i = gt + 1;
    return true;
}

bool Reader::start_tag(size_t& i) {
    if (open_.empty() && root_closed_) return fail("more than one top-level element");
    const size_t n = s_.size();
    size_t p = i + 1;
    const size_t name_off = p;
    while (p < n && !is_blank(s_[p]) && s_[p] != '/' && s_[p] != '>') ++p;
    if (p == name_off || p >= n) return fail("a tag is not terminated");
    const size_t name_len = p - name_off;
    if (open_.size() + 1 > lim_.max_depth) return fail("elements are nested deeper than " + std::to_string(lim_.max_depth));
    if (t_.nodes_.size() >= lim_.max_nodes) return fail("the document has more than " + std::to_string(lim_.max_nodes) + " elements");

    // attributes
    std::vector<RawAttr>& raw = raw_;
    raw.clear();
    bool self_closing = false;
    for (;;) {
        while (p < n && is_blank(s_[p])) ++p;
        if (p >= n) return fail("a tag is not terminated");
        if (s_[p] == '>') {
            ++p;
            break;
        }
        if (s_[p] == '/') {
            if (p + 1 < n && s_[p + 1] == '>') {
                self_closing = true;
                p += 2;
                break;
            }
            return fail("a tag is malformed");
        }
        const size_t an = p;
        while (p < n && !is_blank(s_[p]) && s_[p] != '=' && s_[p] != '/' && s_[p] != '>') ++p;
        if (p == an) return fail("an attribute has no name");
        const size_t alen = p - an;
        while (p < n && is_blank(s_[p])) ++p;
        if (p >= n || s_[p] != '=') return fail("an attribute has no value");
        ++p;
        while (p < n && is_blank(s_[p])) ++p;
        if (p >= n || (s_[p] != '"' && s_[p] != '\'')) return fail("an attribute value is not quoted");
        const char quote = s_[p++];
        const size_t vo = p;
        const size_t close = s_.find(quote, p);
        if (close == std::string_view::npos) return fail("an attribute value is not terminated");
        raw.push_back({an, alen, vo, close - vo});
        p = close + 1;
    }

    // namespace declarations first: they apply to this very element
    const size_t scope_mark = scope_.size();
    std::string& decoded = decoded_;
    for (const RawAttr& a : raw) {
        const std::string_view name = s_.substr(a.name_off, a.name_len);
        const bool is_default = name == "xmlns";
        if (!is_default && name.substr(0, 6) != "xmlns:") continue;
        decoded.clear();
        if (!decode(s_.substr(a.value_off, a.value_len), decoded)) return false;
        scope_.push_back({is_default ? std::string() : std::string(name.substr(6)), is_default, intern(decoded)});
    }

    if (t_.pool_.size() > 0xFFFFFF00u) return fail("the part is too large");
    Tree::Node node;
    const std::string_view qname = s_.substr(name_off, name_len);
    const size_t colon = qname.find(':');
    const std::string_view local = colon == std::string_view::npos ? qname : qname.substr(colon + 1);
    node.ns = colon == std::string_view::npos ? lookup_default() : lookup_prefix(qname.substr(0, colon));
    node.name_off = static_cast<uint32_t>(t_.pool_.size());
    node.name_len = static_cast<uint32_t>(local.size());
    t_.pool_.append(local);
    node.attr_begin = static_cast<uint32_t>(t_.attrs_.size());
    for (const RawAttr& a : raw) {
        const std::string_view name = s_.substr(a.name_off, a.name_len);
        if (name == "xmlns" || name.substr(0, 6) == "xmlns:") continue;
        Tree::Attr attr;
        const size_t ac = name.find(':');
        const std::string_view alocal = ac == std::string_view::npos ? name : name.substr(ac + 1);
        attr.ns = ac == std::string_view::npos ? 0 : lookup_prefix(name.substr(0, ac));
        attr.name_off = static_cast<uint32_t>(t_.pool_.size());
        attr.name_len = static_cast<uint32_t>(alocal.size());
        t_.pool_.append(alocal);
        attr.value_off = static_cast<uint32_t>(t_.pool_.size());
        if (!decode(s_.substr(a.value_off, a.value_len), t_.pool_)) return false;
        attr.value_len = static_cast<uint32_t>(t_.pool_.size() - attr.value_off);
        t_.attrs_.push_back(attr);
        ++node.attr_count;
    }

    const NodeId id = static_cast<NodeId>(t_.nodes_.size());
    node.last = id;
    t_.nodes_.push_back(node);
    if (open_.empty()) {
        t_.root_ = id;
        root_seen_ = true;
    } else {
        Open& parent = open_.back();
        if (parent.last_child == kNone) t_.nodes_[parent.node].first_child = id;
        else t_.nodes_[parent.last_child].next = id;
        parent.last_child = id;
        parent.text_open = false;
    }
    if (self_closing) {
        scope_.resize(scope_mark);
        if (open_.empty()) root_closed_ = true;
    } else {
        open_.push_back({id, name_off, name_len, scope_mark, kNone, true});
    }
    i = p;
    return true;
}

bool Reader::run() {
    t_.nodes_.clear();
    t_.attrs_.clear();
    t_.pool_.clear();
    t_.uris_.assign(1, std::string());
    t_.root_ = kNone;
    if (s_.size() >= 0xFFFFFFFFull) return fail("the part is too large");
    size_t i = 0;
    if (s_.size() >= 3 && s_.compare(0, 3, "\xEF\xBB\xBF") == 0) i = 3;
    const size_t n = s_.size();
    while (i < n) {
        if (s_[i] != '<') {
            size_t lt = s_.find('<', i);
            if (lt == std::string_view::npos) lt = n;
            if (!add_text(i, lt)) return false;
            i = lt;
            continue;
        }
        bool ok;
        if (s_.compare(i, 4, "<!--") == 0) ok = comment(i);
        else if (s_.compare(i, 9, "<![CDATA[") == 0) ok = cdata(i);
        else if (s_.compare(i, 2, "<?") == 0) ok = instruction(i);
        else if (s_.compare(i, 2, "<!") == 0) ok = declaration(i);
        else if (s_.compare(i, 2, "</") == 0) ok = closing_tag(i);
        else ok = start_tag(i);
        if (!ok) return false;
    }
    if (!open_.empty()) return fail("the document ends inside an element");
    if (!root_seen_) return fail("the document has no element");
    return true;
}

bool Tree::parse(std::string_view source, std::string& err, const Limits& limits) {
    Reader reader(*this, source, err, limits);
    return reader.run();
}

std::string_view Tree::local_name(NodeId n) const {
    const Node& node = nodes_[n];
    return std::string_view(pool_).substr(node.name_off, node.name_len);
}

std::string_view Tree::text(NodeId n) const {
    const Node& node = nodes_[n];
    return std::string_view(pool_).substr(node.text_off, node.text_len);
}

bool Tree::is(NodeId n, std::string_view ns, std::string_view local) const {
    return local_name(n) == local && uris_[nodes_[n].ns] == ns;
}

bool Tree::attr(NodeId n, std::string_view ns, std::string_view local, std::string& value) const {
    const Node& node = nodes_[n];
    for (uint32_t k = 0; k < node.attr_count; ++k) {
        const Attr& a = attrs_[node.attr_begin + k];
        if (std::string_view(pool_).substr(a.name_off, a.name_len) == local && uris_[a.ns] == ns) {
            value.assign(pool_, a.value_off, a.value_len);
            return true;
        }
    }
    return false;
}

}  // namespace bfuzed::xml
