#include "documents.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <iterator>

#include "doc_pages.hpp"
#include "doc_text.hpp"
#include "pdf_reader.hpp"
#include "pdfium_loader.hpp"
#include "serve/dialects.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr const char* kDocxType = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
constexpr const char* kPptxType = "application/vnd.openxmlformats-officedocument.presentationml.presentation";
constexpr const char* kXlsxType = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

// ---- small JSON helpers ----

Json make_string(const std::string& s) {
    Json j;
    j.type = Json::Str;
    j.s = s;
    return j;
}

Json make_object(std::vector<std::pair<std::string, Json>> members) {
    Json j;
    j.type = Json::Obj;
    j.o = std::move(members);
    return j;
}

const std::string* string_member(const Json& obj, const char* key) {
    const Json* v = obj.get(key);
    return v && v->type == Json::Str ? &v->s : nullptr;
}

// Python truthiness of a JSON value.
bool truthy(const Json* v) {
    if (!v) return false;
    switch (v->type) {
        case Json::Null: return false;
        case Json::Bool: return v->b;
        case Json::Num: return std::strtod(v->s.c_str(), nullptr) != 0.0;
        case Json::Str: return !v->s.empty();
        case Json::Arr: return !v->a.empty();
        case Json::Obj: return !v->o.empty();
    }
    return false;
}

bool is_document_part(const Json& part) {
    const std::string* type = part.type == Json::Obj ? string_member(part, "type") : nullptr;
    return type && (*type == "document" || *type == "file" || *type == "input_file");
}

bool is_text_part(const Json& part) {
    if (part.type != Json::Obj) return false;
    const std::string* type = string_member(part, "type");
    return type && *type == "text" && string_member(part, "text");
}

DocItem text_item(std::string text) {
    DocItem it;
    it.kind = DocItem::Text;
    it.text = std::move(text);
    return it;
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20); }

// ---- the frame around a document ----

std::string context_line(const std::string* context) {
    return context && !context->empty() ? "<context>" + *context + "</context>\n" : std::string();
}

std::string frame_open(const std::string& name, const std::string& count_attr, const std::string* context) {
    return "<document name=" + doctext::quoted(name) + (count_attr.empty() ? "" : " " + count_attr) + ">\n" + context_line(context);
}

std::string framed_text(const std::string& name, const std::string& count_attr, const std::string* context, const std::string& body) {
    return frame_open(name, count_attr, context) + body + "\n</document>";
}

std::string hex_digest(const std::vector<uint8_t>& data) {
    uint8_t digest[32];
    sha256(data.data(), data.size(), digest);
    static const char* kHex = "0123456789abcdef";
    std::string out;
    for (const uint8_t b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 15]);
    }
    return out;
}

bool equals_ignore_case(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return true;
}

// Does the text at the start of `data` (after at most 1023 white space bytes) begin with %PDF- ?
bool looks_like_pdf(const std::vector<uint8_t>& data) {
    size_t skip = 0;
    while (skip < data.size() && skip < 1024) {
        const uint8_t c = data[skip];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\v' && c != '\f') break;
        ++skip;
    }
    return skip < 1024 && data.size() >= skip + 5 && std::memcmp(data.data() + skip, "%PDF-", 5) == 0;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

DocumentService::DocumentService(const DocumentConfig& config) : cfg_(config) { set_pdfium_dir(cfg_.pdfium_dir); }

std::string DocumentService::describe() const {
    std::string why;
    const PdfiumApi* api = pdfium(why);
    return std::string("documents  Word, PowerPoint, Excel and text on; PDF ") + (api ? "on, PDFium from '" + api->path + "'" : "off, " + why);
}

// ---- the cache ----

std::shared_ptr<const DocumentService::ParsedPdf> DocumentService::cache_find(const std::string& key) {
    std::lock_guard<std::mutex> lock(cache_mu_);
    const auto it = cache_index_.find(key);
    if (it == cache_index_.end()) return nullptr;
    lru_.splice(lru_.end(), lru_, it->second);   // now the most recently used
    return it->second->pdf;
}

void DocumentService::cache_store(const std::string& key, std::shared_ptr<const ParsedPdf> pdf) {
    std::lock_guard<std::mutex> lock(cache_mu_);
    ++parses_;
    if (pdf->bytes > cfg_.limits.cache_bytes || cache_index_.count(key)) return;
    cache_total_ += pdf->bytes;
    lru_.push_back({key, std::move(pdf)});
    cache_index_[key] = std::prev(lru_.end());
    while (!lru_.empty() && (lru_.size() > cfg_.limits.cache_entries || cache_total_ > cfg_.limits.cache_bytes)) {
        cache_total_ -= lru_.front().pdf->bytes;
        cache_index_.erase(lru_.front().key);
        lru_.pop_front();
    }
}

// ---- PDF ----

bool DocumentService::parse_pdf(const std::vector<uint8_t>& data, const std::string& name, const Json* want, std::shared_ptr<const ParsedPdf>& out,
                                std::string& err) {
    const DocumentLimits& lim = cfg_.limits;
    const std::string label = doctext::repr(name);
    std::string why;
    const PdfiumApi* api = pdfium(why);
    if (!api) {
        err = "this server cannot read PDF documents: " + why;
        return false;
    }
    std::lock_guard<std::mutex> lock(pdfium_lock());
    const auto started = std::chrono::steady_clock::now();
    PdfReader reader(*api);
    std::string detail;
    switch (reader.open(data.data(), data.size(), detail)) {
        case PdfReader::Status::Ok: break;
        case PdfReader::Status::Password: err = "document " + label + " is a password-protected PDF"; return false;
        case PdfReader::Status::Damaged: err = "document " + label + " could not be read as a PDF: " + detail; return false;
    }
    auto pdf = std::make_shared<ParsedPdf>();
    pdf->total_pages = reader.page_count();
    std::vector<int> chosen;
    if (!select_pages(want, pdf->total_pages, name, lim.max_pages, chosen, pdf->read_attr, err)) return false;

    std::vector<std::string> pending;   // page entries still waiting for the picture that follows them
    auto flush_pending = [&]() {
        std::string joined;
        for (size_t i = 0; i < pending.size(); ++i) {
            if (i) joined.push_back('\n');
            joined += pending[i];
        }
        pdf->items.push_back(text_item(std::move(joined)));
        pending.clear();
    };
    size_t with_pictures = 0, chars = 0;
    for (const int page_number : chosen) {
        const int index = page_number - 1;
        auto page_failed = [&](const std::string& what) {
            err = "document " + label + ": page " + std::to_string(page_number) + " could not be read: " + what;
            return false;
        };
        std::string raw, problem;
        if (!reader.page_text(index, raw, problem)) return page_failed(problem);
        const std::string body = doctext::clean(raw);
        const size_t length = doctext::count_codepoints(body);
        chars += length;
        std::string url;
        if (length < lim.sparse_text &&
            !reader.page_image(index, body.empty() ? lim.min_scan_pixels : lim.min_picture_pixels, lim.picture_bytes, url, problem))
            return page_failed(problem);
        const std::string n = std::to_string(page_number);
        std::string entry;
        if (url.empty()) entry = body.empty() ? "[page " + n + ": no text]\n" : "[page " + n + "]\n" + body + "\n";
        else entry = body.empty() ? "[page " + n + ": scanned, as an image]\n" : "[page " + n + ", with its image]\n" + body + "\n";
        pending.push_back(std::move(entry));
        if (!url.empty()) {
            flush_pending();
            DocItem image;
            image.kind = DocItem::Image;
            image.text = std::move(url);
            pdf->items.push_back(std::move(image));
            ++with_pictures;
        }
    }
    if (!pending.empty()) flush_pending();
    for (const DocItem& it : pdf->items) pdf->bytes += it.text.size();

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::string read_part = pdf->read_attr.empty() ? std::string() : ", read " + pdf->read_attr;
    console::detail("[server] document: %s %d pages%s, %zu as images, %zu chars of text, %.2fs\n", doctext::quoted(name).c_str(), pdf->total_pages,
                console::ours(read_part), with_pictures, chars, seconds);
    std::fflush(stdout);
    out = std::move(pdf);
    return true;
}

bool DocumentService::read_pdf(const std::vector<uint8_t>& data, const std::string& name, const std::string* context, const Json* want,
                               std::vector<DocItem>& items, std::string& err) {
    const std::string key = "pdf:" + hex_digest(data) + ":" + pages_key_text(want);
    std::shared_ptr<const ParsedPdf> pdf = cache_find(key);
    if (!pdf) {
        std::string why;
        if (!pdfium(why)) {
            err = "this server cannot read PDF documents: " + why;
            return false;
        }
        if (!parse_pdf(data, name, want, pdf, err)) return false;
        cache_store(key, pdf);
    }
    // the frame is made for each request: the name and the context are not part of the cached parse
    std::string header = "<document name=" + doctext::quoted(name) + " pages=\"" + std::to_string(pdf->total_pages) + "\"";
    if (!pdf->read_attr.empty()) header += " read=\"" + pdf->read_attr + "\"";
    header += ">\n" + context_line(context);
    items = pdf->items;
    if (items.empty() || items.front().kind != DocItem::Text) items.insert(items.begin(), text_item(header));
    else items.front().text.insert(0, header);
    DocItem& last = items.back();
    if (last.kind == DocItem::Text) {
        while (!last.text.empty() && last.text.back() == '\n') last.text.pop_back();
        last.text += "\n</document>";
    } else {
        items.push_back(text_item("</document>"));
    }
    return true;
}

// ---- read ----

bool DocumentService::read(const std::vector<uint8_t>& data, const std::string& media_in, const std::string& name, const std::string* context,
                           const Json* want, std::vector<DocItem>& items, std::string& err) {
    items.clear();
    const DocumentLimits& lim = cfg_.limits;
    const std::string label = doctext::repr(name);
    std::string media = media_in.substr(0, media_in.find(';'));
    media = to_lower(std::string(doctext::trim_ascii(media)));

    if (data.size() > lim.max_bytes) {
        err = "document " + label + ": a document is limited to " + mib(lim.max_bytes) + " MiB";
        return false;
    }
    const bool is_pdf = looks_like_pdf(data);
    const bool generic = media.empty() || media == "application/octet-stream";
    if (media == "application/pdf" || (is_pdf && generic)) {
        if (!is_pdf) {
            err = "document " + label + " is not a PDF (it does not start with %PDF-)";
            return false;
        }
        return read_pdf(data, name, context, want, items, err);
    }
    if (want && want->type != Json::Null) {
        err = "document " + label + ": pages are named in PDF documents only";
        return false;
    }

    const bool office_type = media == kDocxType || media == kPptxType || media == kXlsxType;
    if (generic || office_type) {
        OfficeKind kind = OfficeKind::None;
        if (!detect_office(data.data(), data.size(), lim.office, kind, err)) return false;
        if (kind != OfficeKind::None) {
            std::string body, count;
            if (!read_office(data.data(), data.size(), kind, name, lim.office, body, count, err)) return false;
            items.push_back(text_item(framed_text(name, count, context, body)));
            return true;
        }
    }
    if (office_type) {
        const char* what = media == kDocxType ? "Word (.docx)" : media == kPptxType ? "PowerPoint (.pptx)" : "Excel (.xlsx)";
        err = "document " + label + " is not a " + what + " file";
        return false;
    }

    const bool text_type = media.compare(0, 5, "text/") == 0 || media == "application/json" || media == "application/xml" ||
                           media == "application/x-yaml" || media == "application/yaml" || media == "application/csv" ||
                           media == "application/javascript" || media == "application/x-sh" || generic;
    if (text_type) {
        const std::string body = doctext::strip_bom(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()));
        if (!doctext::valid_utf8(body)) {
            err = "document " + label + " is not UTF-8 text";
            return false;
        }
        items.push_back(text_item(framed_text(name, std::string(), context, doctext::clean(body))));
        return true;
    }
    err = "document " + label + ": media type " + doctext::repr(media) + " is not read (PDF, Word, PowerPoint, Excel and text documents are)";
    return false;
}

// ---- named by URL or path ----

bool DocumentService::fetch(const std::string& source, const std::string& name, const MediaOrigin& origin, std::vector<uint8_t>& bytes,
                            std::string& err) {
    MediaLimits limits;
    limits.max_bytes_image = cfg_.limits.max_bytes;
    std::string client, log;
    if (read_media_source(source, MediaKind::Image, cfg_.policy, origin, limits, bytes, client, log)) return true;
    console::detail("document %s: %s\n", doctext::quoted(name).c_str(), console::reason(log));
    std::fflush(stdout);
    err = "document " + doctext::repr(name) + ": " + client;
    return false;
}

// ---- the API shapes ----

bool DocumentService::anthropic_document(const Json& part, const MediaOrigin& origin, std::vector<DocItem>& items, std::string& err) {
    const Json* source = part.get("source");
    if (!source || source->type != Json::Obj) {
        err = "a document block needs a source object";
        return false;
    }
    const std::string* title = string_member(part, "title");
    std::string name = title && !title->empty() ? *title : std::string("document");
    const std::string* context = string_member(part, "context");
    const Json* pages = part.get("pages");
    const std::string* type_ptr = string_member(*source, "type");
    const std::string type = type_ptr ? *type_ptr : std::string();
    const uint64_t max_bytes = cfg_.limits.max_bytes;

    if (type == "base64") {
        std::string media;
        if (const Json* m = source->get("media_type"); m && m->type != Json::Null) {
            if (m->type != Json::Str) {
                err = "a document's source.media_type must be a string";
                return false;
            }
            media = m->s;
        }
        const Json* data = source->get("data");
        if (!data || data->type != Json::Str) {
            err = "document source.data must be a base64 string";
            return false;
        }
        if (data->s.size() > max_bytes * 4 / 3 + 4) {
            err = "document source.data: a document is limited to " + mib(max_bytes) + " MiB";
            return false;
        }
        std::vector<uint8_t> bytes;
        if (!base64_decode(data->s, bytes)) {
            err = "document source.data is not valid base64";
            return false;
        }
        return read(bytes, media, name, context, pages, items, err);
    }
    if (type == "text") {
        const std::string* data = string_member(*source, "data");
        if (!data) {
            err = "a text document's source.data must be a string";
            return false;
        }
        items.push_back(text_item(framed_text(name, std::string(), context, doctext::clean(*data))));
        return true;
    }
    if (type == "content") {
        const Json* content = source->get("content");
        if (content && content->type == Json::Str) {
            items.push_back(text_item(framed_text(name, std::string(), context, content->s)));
            return true;
        }
        if (!content || content->type != Json::Arr) {
            err = "a content document's source.content must be a string or a list of blocks";
            return false;
        }
        items.push_back(text_item(frame_open(name, std::string(), context)));
        for (const Json& block : content->a) {
            const std::string* block_type = block.type == Json::Obj ? string_member(block, "type") : nullptr;
            if (block_type && *block_type == "text") {
                const Json* text = block.get("text");
                if (text && text->type != Json::Null && text->type != Json::Str) {
                    err = "a content document's text block must have a string text";
                    return false;
                }
                items.push_back(text_item(text && text->type == Json::Str ? text->s : std::string()));
            } else if (block_type && *block_type == "image") {
                DocItem item;
                item.kind = DocItem::Part;
                if (!media_block_to_chat_part(block, item.part, err)) return false;
                items.push_back(std::move(item));
            } else {
                err = "a content document holds text and image blocks only";
                return false;
            }
        }
        items.push_back(text_item("\n</document>"));
        return true;
    }
    if (type == "file") {
        err = "document: this server keeps no files, so a file_id cannot be read; send the file's bytes as a base64 source";
        return false;
    }
    if (type == "url") {
        const std::string* url = string_member(*source, "url");
        if (!url || url->empty()) {
            err = "a url document needs source.url";
            return false;
        }
        if (title && !title->empty()) name = *title;
        else name = doctext::url_name(*url);
        std::vector<uint8_t> bytes;
        if (!fetch(*url, name, origin, bytes, err)) return false;
        return read(bytes, std::string(), name, context, pages, items, err);
    }
    err = "document source type " + doctext::repr(type) + " is not supported (base64, text and content are)";
    return false;
}

bool DocumentService::decode_file_data(const Json& value, const std::string& kind, std::vector<uint8_t>& bytes, std::string& media,
                                       std::string& err) const {
    const uint64_t max_bytes = cfg_.limits.max_bytes;
    media.clear();
    if (value.type != Json::Str) {
        err = kind + ": file_data must be a string";
        return false;
    }
    const std::string& s = value.s;
    const size_t comma = s.find(',');
    const bool data_url = s.size() >= 5 && equals_ignore_case(std::string_view(s).substr(0, 5), "data:") && comma != std::string::npos;
    bool base64 = true;
    std::string payload;
    if (!data_url) {
        payload = s;
    } else {
        const std::string head = s.substr(5, comma - 5);
        const size_t semi = head.find(';');
        media = head.substr(0, semi);
        base64 = false;
        size_t pos = semi;
        while (pos != std::string::npos) {   // the parameters after the media type
            const size_t next = head.find(';', pos + 1);
            const std::string param = to_lower(std::string(doctext::trim_ascii(std::string_view(head).substr(pos + 1, next == std::string::npos ? std::string::npos : next - pos - 1))));
            if (param == "base64") base64 = true;
            pos = next;
        }
        payload = s.substr(comma + 1);
    }
    if (base64) {
        if (payload.size() > max_bytes * 4 / 3 + 4) {
            err = kind + " file_data: a document is limited to " + mib(max_bytes) + " MiB";
            return false;
        }
        if (!base64_decode(payload, bytes)) {
            err = kind + " file_data is not valid base64";
            return false;
        }
    } else {
        const std::string raw = doctext::percent_decode(payload);
        if (raw.size() > max_bytes) {
            err = kind + " file_data: a document is limited to " + mib(max_bytes) + " MiB";
            return false;
        }
        bytes.assign(raw.begin(), raw.end());
    }
    return true;
}

bool DocumentService::file_part(const Json& part, const std::string& kind, const MediaOrigin& origin, std::vector<DocItem>& items, std::string& err) {
    const Json* spec = &part;
    if (kind == "file") {
        spec = part.get("file");
        if (!spec || spec->type != Json::Obj) {
            err = "a file part needs a \"file\" object with file_data";
            return false;
        }
    }
    const std::string* filename = string_member(*spec, "filename");
    std::string name = filename && !filename->empty() ? *filename : std::string("document");
    const Json* pages = spec->get("pages");
    if (const Json* file_data = spec->get("file_data"); truthy(file_data)) {
        std::vector<uint8_t> bytes;
        std::string media;
        if (!decode_file_data(*file_data, kind, bytes, media, err)) return false;
        return read(bytes, media, name, nullptr, pages, items, err);
    }
    if (truthy(spec->get("file_id"))) {
        err = kind + ": this server keeps no files, so a file_id cannot be read; send the file's bytes as file_data (a data: URL)";
        return false;
    }
    const std::string* url = string_member(*spec, "file_url");
    if (url && !url->empty()) {
        if (!filename || filename->empty()) name = doctext::url_name(*url);
        std::vector<uint8_t> bytes;
        if (!fetch(*url, name, origin, bytes, err)) return false;
        return read(bytes, std::string(), name, nullptr, pages, items, err);
    }
    err = "a " + kind + " part needs file_data (a data: URL with the file's bytes) or file_url";
    return false;
}

bool DocumentService::expand(Json& messages, const MediaOrigin& origin, std::string& err) {
    if (messages.type != Json::Arr) return true;
    for (Json& message : messages.a) {
        if (message.type != Json::Obj) continue;
        Json* content = nullptr;
        for (auto& member : message.o)
            if (member.first == "content") {
                content = &member.second;
                break;
            }
        if (!content || content->type != Json::Arr) continue;
        if (std::none_of(content->a.begin(), content->a.end(), is_document_part)) continue;

        std::vector<Json> rebuilt;
        const size_t count = content->a.size();
        for (size_t k = 0; k < count; ++k) {
            Json& part = content->a[k];
            if (!is_document_part(part)) {
                rebuilt.push_back(std::move(part));
                continue;
            }
            const std::string type = *string_member(part, "type");
            std::vector<DocItem> items;
            const bool ok = type == "document" ? anthropic_document(part, origin, items, err) : file_part(part, type, origin, items, err);
            if (!ok) return false;
            if (!items.empty()) {
                if (items.front().kind == DocItem::Text && k > 0) items.front().text.insert(0, "\n\n");
                if (items.back().kind == DocItem::Text && k + 1 < count) items.back().text += "\n\n";
            }
            for (DocItem& item : items) {
                if (item.kind == DocItem::Text) {
                    rebuilt.push_back(make_object({{"type", make_string("text")}, {"text", make_string(item.text)}}));
                } else if (item.kind == DocItem::Image) {
                    rebuilt.push_back(make_object({{"type", make_string("image_url")}, {"image_url", make_object({{"url", make_string(item.text)}})}}));
                } else {
                    rebuilt.push_back(std::move(item.part));
                }
            }
        }
        // adjacent text parts become one
        std::vector<Json> merged;
        for (Json& part : rebuilt) {
            if (!merged.empty() && is_text_part(part) && is_text_part(merged.back())) {
                for (auto& member : merged.back().o)
                    if (member.first == "text") {
                        member.second.s += part.get("text")->s;
                        break;
                    }
            } else {
                merged.push_back(std::move(part));
            }
        }
        content->a = std::move(merged);
    }
    return true;
}

}  // namespace bfuzed
