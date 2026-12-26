#include "office_reader.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <utility>
#include <vector>

#include "doc_text.hpp"
#include "util/zip_reader.hpp"
#include "xml_tree.hpp"

namespace bfuzed {
namespace {
constexpr const char* kNsW = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
constexpr const char* kNsA = "http://schemas.openxmlformats.org/drawingml/2006/main";
constexpr const char* kNsR = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
constexpr const char* kNsPackageRels = "http://schemas.openxmlformats.org/package/2006/relationships";
constexpr const char* kNsS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";

constexpr const char* kPathDocx = "word/document.xml";
constexpr const char* kPathPptx = "ppt/presentation.xml";
constexpr const char* kPathXlsx = "xl/workbook.xml";

bool has_zip_signature(const uint8_t* data, size_t n) { return n >= 4 && data[0] == 'P' && data[1] == 'K' && data[2] == 3 && data[3] == 4; }

bool has_entry(const bz::zip::Archive& archive, const std::string& path) {
    uint64_t size = 0;
    std::string ignored;
    return bz::zip::size(archive, path, size, ignored);
}

// A failure while reading: `whole` says the message stands on its own (a limit), otherwise it explains why the file could not be read.
struct Failure {
    bool whole = false;
    std::string message;
};

// The archive plus the budget of one file: every XML part goes through load().
class PartLoader {
public:
    PartLoader(const bz::zip::Archive& archive, const OfficeLimits& limits) : archive_(archive), limits_(limits) {}

    bool has(const std::string& path) const { return has_entry(archive_, path); }

    bool load(const std::string& path, xml::Tree& tree, Failure& failure) {
        if (++parts_ > limits_.max_parts) return fail(failure, true, "an Office file has more than " + std::to_string(limits_.max_parts) + " XML parts");
        uint64_t declared = 0;
        std::string why;
        if (!bz::zip::size(archive_, path, declared, why)) return fail(failure, false, "no entry named '" + path + "' in the archive");
        if (declared > limits_.max_part_bytes)
            return fail(failure, true, "an Office part is larger than " + std::to_string(limits_.max_part_bytes >> 20) + " MiB unpacked");
        const uint64_t remaining = total_ >= limits_.max_total_bytes ? 0 : limits_.max_total_bytes - total_;
        if (declared > remaining)
            return fail(failure, true, "an Office file is larger than " + std::to_string(limits_.max_total_bytes >> 20) + " MiB unpacked");
        if (!bz::zip::read(archive_, path, buffer_, why)) return fail(failure, false, "the entry '" + path + "' cannot be unpacked");
        total_ += buffer_.size();
        std::string parse_error;
        if (!tree.parse(std::string_view(reinterpret_cast<const char*>(buffer_.data()), buffer_.size()), parse_error)) return fail(failure, false, parse_error);
        return true;
    }

private:
    static bool fail(Failure& f, bool whole, std::string message) {
        f.whole = whole;
        f.message = std::move(message);
        return false;
    }
    const bz::zip::Archive& archive_;
    const OfficeLimits& limits_;
    size_t parts_ = 0;
    uint64_t total_ = 0;
    std::vector<uint8_t> buffer_;
};

// ---- helpers over the XML tree ----

std::string attr_or_empty(const xml::Tree& tree, xml::NodeId n, const char* ns, const char* local) {
    std::string v;
    tree.attr(n, ns, local, v);
    return v;
}

// The nodes below `n` (not `n` itself) with that namespace and local name, in document order.
std::vector<xml::NodeId> descendants(const xml::Tree& tree, xml::NodeId n, const char* ns, const char* local) {
    std::vector<xml::NodeId> out;
    tree.walk(n, [&](xml::NodeId id) {
        if (id != n && tree.is(id, ns, local)) out.push_back(id);
    });
    return out;
}

// All the character data of the elements `local` (in `ns`) inside `n`, `n` included.
std::string joined_text(const xml::Tree& tree, xml::NodeId n, const char* ns, const char* local) {
    std::string out;
    tree.walk(n, [&](xml::NodeId id) {
        if (tree.is(id, ns, local)) out.append(tree.text(id));
    });
    return out;
}

// ---- targets (PowerPoint slides, Excel sheets) ----

struct Target {
    std::string name;
    std::string path;
};

std::vector<Target> list_targets(const xml::Tree& rels, const xml::Tree& main, const std::string& base, const char* list_name) {
    std::map<std::string, std::string> by_id;
    rels.walk(rels.root(), [&](xml::NodeId id) {
        if (!rels.is(id, kNsPackageRels, "Relationship")) return;
        std::string mode;
        if (rels.attr(id, "", "TargetMode", mode)) {
            for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (mode == "external") return;
        }
        by_id[attr_or_empty(rels, id, "", "Id")] = attr_or_empty(rels, id, "", "Target");
    });
    xml::NodeId list = xml::kNone;
    main.walk(main.root(), [&](xml::NodeId id) {
        if (list == xml::kNone && main.local_name(id) == list_name && !main.namespace_uri(id).empty()) list = id;
    });
    std::vector<Target> out;
    if (list == xml::kNone) return out;
    for (xml::NodeId child = main.first_child(list); child != xml::kNone; child = main.next_sibling(child)) {
        const auto it = by_id.find(attr_or_empty(main, child, kNsR, "id"));
        if (it == by_id.end() || it->second.empty()) continue;
        std::string path = resolve_office_target(base, it->second);
        if (path.empty()) continue;
        out.push_back({attr_or_empty(main, child, "", "name"), std::move(path)});
    }
    return out;
}

// ---- Word ----

std::string word_paragraph(const xml::Tree& tree, xml::NodeId p) {
    std::string out;
    tree.walk(p, [&](xml::NodeId id) {
        if (tree.is(id, kNsW, "t")) out.append(tree.text(id));
        else if (tree.is(id, kNsW, "tab")) out.push_back('\t');
        else if (tree.is(id, kNsW, "br") || tree.is(id, kNsW, "cr")) out.push_back('\n');
    });
    return out;
}

std::string word_body(const xml::Tree& tree) {
    xml::NodeId body = xml::kNone;
    for (xml::NodeId c = tree.first_child(tree.root()); c != xml::kNone; c = tree.next_sibling(c))
        if (tree.is(c, kNsW, "body")) {
            body = c;
            break;
        }
    if (body == xml::kNone) return std::string();
    std::vector<std::string> lines;
    for (xml::NodeId c = tree.first_child(body); c != xml::kNone; c = tree.next_sibling(c)) {
        if (tree.is(c, kNsW, "p")) {
            lines.push_back(word_paragraph(tree, c));
        } else if (tree.is(c, kNsW, "tbl")) {
            for (const xml::NodeId row : descendants(tree, c, kNsW, "tr")) {
                std::string line;
                bool first_cell = true;
                for (const xml::NodeId cell : descendants(tree, row, kNsW, "tc")) {
                    std::string text;
                    bool first_par = true;
                    for (const xml::NodeId par : descendants(tree, cell, kNsW, "p")) {
                        if (!first_par) text.push_back(' ');
                        first_par = false;
                        text += word_paragraph(tree, par);
                    }
                    if (!first_cell) line += " | ";
                    first_cell = false;
                    line += doctext::strip(text);
                }
                lines.push_back(std::move(line));
            }
        }
    }
    std::string joined;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i) joined.push_back('\n');
        joined += lines[i];
    }
    return doctext::clean(joined);
}

// ---- PowerPoint ----

std::string slide_text(const xml::Tree& tree, size_t number) {
    std::string out = "[slide " + std::to_string(number) + "]\n";
    bool first = true;
    tree.walk(tree.root(), [&](xml::NodeId id) {
        if (!tree.is(id, kNsA, "p")) return;
        const std::string text = joined_text(tree, id, kNsA, "t");
        if (doctext::strip(text).empty()) return;
        if (!first) out.push_back('\n');
        first = false;
        out += text;
    });
    return out;
}

// ---- Excel ----

std::vector<std::string> shared_strings(const xml::Tree& tree) {
    std::vector<std::string> out;
    tree.walk(tree.root(), [&](xml::NodeId id) {
        if (tree.is(id, kNsS, "si")) out.push_back(joined_text(tree, id, kNsS, "t"));
    });
    return out;
}

std::string cell_text(const xml::Tree& tree, xml::NodeId cell, const std::vector<std::string>& strings) {
    xml::NodeId value = xml::kNone;
    for (xml::NodeId c = tree.first_child(cell); c != xml::kNone; c = tree.next_sibling(c))
        if (tree.is(c, kNsS, "v")) {
            value = c;
            break;
        }
    const std::string type = attr_or_empty(tree, cell, "", "t");
    const std::string_view vt = value == xml::kNone ? std::string_view() : tree.text(value);
    if (type == "s" && value != xml::kNone && !vt.empty() && vt.size() <= 9 &&
        std::all_of(vt.begin(), vt.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        size_t index = 0;
        for (const char c : vt) index = index * 10 + static_cast<size_t>(c - '0');
        if (index < strings.size()) return strings[index];
    }
    if (type == "inlineStr") return joined_text(tree, cell, kNsS, "t");
    if (type == "b" && value != xml::kNone) return vt == "1" ? "TRUE" : "FALSE";
    return std::string(vt);
}

std::string sheet_text(const xml::Tree& tree, const std::string& name, const std::vector<std::string>& strings) {
    std::string out = "[sheet " + name + "]\n";
    bool first_row = true;
    tree.walk(tree.root(), [&](xml::NodeId id) {
        if (!tree.is(id, kNsS, "row")) return;
        std::string line;
        bool any = false, first_cell = true;
        for (const xml::NodeId cell : descendants(tree, id, kNsS, "c")) {
            const std::string text = cell_text(tree, cell, strings);
            if (!text.empty()) any = true;
            if (!first_cell) line += " | ";
            first_cell = false;
            line += text;
        }
        if (!any) return;
        if (!first_row) out.push_back('\n');
        first_row = false;
        out += line;
    });
    return out;
}

const char* kind_name(OfficeKind kind) {
    switch (kind) {
        case OfficeKind::Docx: return "docx";
        case OfficeKind::Pptx: return "pptx";
        case OfficeKind::Xlsx: return "xlsx";
        default: return "";
    }
}

}  // namespace

std::string resolve_office_target(const std::string& base, const std::string& target) {
    std::string path = target;
    std::replace(path.begin(), path.end(), '\\', '/');
    if (!path.empty() && path[0] == '/') path.erase(0, path.find_first_not_of('/') == std::string::npos ? path.size() : path.find_first_not_of('/'));
    else path = base + path;
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos <= path.size()) {
        size_t slash = path.find('/', pos);
        if (slash == std::string::npos) slash = path.size();
        const std::string seg = path.substr(pos, slash - pos);
        pos = slash + 1;
        if (seg.empty() || seg == ".") continue;
        if (seg == "..") {
            if (parts.empty()) return std::string();
            parts.pop_back();
            continue;
        }
        parts.push_back(seg);
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out.push_back('/');
        out += parts[i];
    }
    return out;
}

bool detect_office(const uint8_t* data, size_t n, const OfficeLimits& limits, OfficeKind& kind, std::string& err) {
    kind = OfficeKind::None;
    if (!has_zip_signature(data, n)) return true;
    bz::zip::Archive archive;
    std::string ignored;
    if (!bz::zip::open(archive, data, n, ignored)) return true;
    if (archive.entries.size() > limits.max_entries) {
        err = "an Office archive has too many entries (more than " + std::to_string(limits.max_entries) + ")";
        return false;
    }
    if (has_entry(archive, kPathDocx)) kind = OfficeKind::Docx;
    else if (has_entry(archive, kPathPptx)) kind = OfficeKind::Pptx;
    else if (has_entry(archive, kPathXlsx)) kind = OfficeKind::Xlsx;
    return true;
}

bool read_office(const uint8_t* data, size_t n, OfficeKind kind, const std::string& name, const OfficeLimits& limits, std::string& body,
                 std::string& count_attr, std::string& err) {
    body.clear();
    count_attr.clear();
    const std::string label = doctext::repr(name);
    const std::string kn = kind_name(kind);
    auto not_read = [&](const Failure& f) {
        err = f.whole ? "document " + label + ": " + f.message : "document " + label + " could not be read as a " + kn + " file: " + f.message;
        return false;
    };
    bz::zip::Archive archive;
    std::string why;
    if (!bz::zip::open(archive, data, n, why)) {
        err = "document " + label + " could not be read as a " + kn + " file: the archive is damaged";
        return false;
    }
    if (archive.entries.size() > limits.max_entries) {
        err = "document " + label + ": too many entries in the " + kn + " archive (limit " + std::to_string(limits.max_entries) + ")";
        return false;
    }
    PartLoader loader(archive, limits);
    Failure failure;
    xml::Tree tree;

    if (kind == OfficeKind::Docx) {
        if (!loader.load(kPathDocx, tree, failure)) return not_read(failure);
        body = word_body(tree);
        return true;
    }

    // PowerPoint and Excel: relationships part, main part, (shared strings), then the listed parts in order
    const bool pptx = kind == OfficeKind::Pptx;
    const std::string base = pptx ? "ppt/" : "xl/";
    xml::Tree rels;
    if (!loader.load(pptx ? "ppt/_rels/presentation.xml.rels" : "xl/_rels/workbook.xml.rels", rels, failure)) return not_read(failure);
    if (!loader.load(pptx ? kPathPptx : kPathXlsx, tree, failure)) return not_read(failure);
    std::vector<std::string> strings;
    if (!pptx && loader.has("xl/sharedStrings.xml")) {
        xml::Tree sst;
        if (!loader.load("xl/sharedStrings.xml", sst, failure)) return not_read(failure);
        strings = shared_strings(sst);
    }
    const std::vector<Target> targets = list_targets(rels, tree, base, pptx ? "sldIdLst" : "sheets");
    for (size_t k = 0; k < targets.size(); ++k) {
        xml::Tree part;
        if (!loader.load(targets[k].path, part, failure)) return not_read(failure);
        if (k) body += "\n\n";
        body += pptx ? slide_text(part, k + 1) : sheet_text(part, targets[k].name, strings);
    }
    count_attr = std::string(pptx ? "slides=\"" : "sheets=\"") + std::to_string(targets.size()) + "\"";
    return true;
}

}  // namespace bfuzed
