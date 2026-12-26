#pragma once
// Documents in chat requests: PDF, Word, PowerPoint, Excel and text files (and the text / content sources of the Messages API) become
// text and picture parts of the message before the chat reader sees it.
//
// The three API shapes handled by expand(): Messages `document` blocks, Chat Completions `file` parts and Responses `input_file` parts.
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "chat_format.hpp"
#include "office_reader.hpp"
#include "serve/media_source.hpp"

namespace bfuzed {
struct DocumentLimits {
    uint64_t max_bytes = 64ull << 20;           // one document
    size_t max_pages = 600;                     // pages read from one PDF
    uint64_t min_scan_pixels = 64 * 64;         // a picture of a page without text must be at least this large
    size_t sparse_text = 200;                   // a page with fewer characters of text gets its main picture considered
    uint64_t min_picture_pixels = 512 * 512;    // ... which must then be at least this large
    uint64_t picture_bytes = 24ull << 20;       // a page picture is at most this large (the base64 form must fit the media limit)
    size_t cache_entries = 32;                  // parsed PDFs kept
    uint64_t cache_bytes = 256ull << 20;
    OfficeLimits office;
};

struct DocumentConfig {
    std::string pdfium_dir;                     // --pdfium-dir
    MediaPolicy policy;                         // where a document named by URL or path may come from
    DocumentLimits limits;
};

// One piece of a document's content.
struct DocItem {
    enum Kind { Text, Image, Part } kind = Text;
    std::string text;       // Text: the text; Image: the data: URL
    Json part;              // Part: a ready chat content part
};

class DocumentService {
public:
    explicit DocumentService(const DocumentConfig& config);

    const MediaPolicy& policy() const { return cfg_.policy; }

    // The start-up line (it loads PDFium when that has not happened yet).
    std::string describe() const;

    // Replaces the document parts of the `messages` array in place. False with a message for the client on the first document that
    // cannot be read.
    bool expand(Json& messages, const MediaOrigin& origin, std::string& err);

    // Reads one document's bytes into its items inside the document frame. `context` and `want` (the `pages` value) may be null.
    bool read(const std::vector<uint8_t>& data, const std::string& media, const std::string& name, const std::string* context, const Json* want,
              std::vector<DocItem>& items, std::string& err);

private:
    struct ParsedPdf {
        int total_pages = 0;
        std::string read_attr;
        std::vector<DocItem> items;
        uint64_t bytes = 0;
    };
    struct CacheEntry {
        std::string key;
        std::shared_ptr<const ParsedPdf> pdf;
    };

    bool read_pdf(const std::vector<uint8_t>& data, const std::string& name, const std::string* context, const Json* want,
                  std::vector<DocItem>& items, std::string& err);
    bool parse_pdf(const std::vector<uint8_t>& data, const std::string& name, const Json* want, std::shared_ptr<const ParsedPdf>& out, std::string& err);
    std::shared_ptr<const ParsedPdf> cache_find(const std::string& key);
    void cache_store(const std::string& key, std::shared_ptr<const ParsedPdf> pdf);

    bool fetch(const std::string& source, const std::string& name, const MediaOrigin& origin, std::vector<uint8_t>& bytes, std::string& err);
    bool anthropic_document(const Json& part, const MediaOrigin& origin, std::vector<DocItem>& items, std::string& err);
    bool file_part(const Json& part, const std::string& kind, const MediaOrigin& origin, std::vector<DocItem>& items, std::string& err);
    bool decode_file_data(const Json& value, const std::string& kind, std::vector<uint8_t>& bytes, std::string& media, std::string& err) const;

    DocumentConfig cfg_;
    mutable std::mutex cache_mu_;
    std::list<CacheEntry> lru_;     // front = least recently used
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> cache_index_;
    uint64_t cache_total_ = 0;
    uint64_t parses_ = 0;
};

}  // namespace bfuzed
