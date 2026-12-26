#include "server/pages.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "server/download_sum.hpp"

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

// Nothing from elsewhere, no script inside the page, in no frame of another site.
constexpr const char* kPolicy = "Content-Security-Policy: default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
                                "frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nCross-Origin-Resource-Policy: same-origin\r\n";

const char* type_of(const std::string& name) {
    static constexpr struct { const char *ext, *type; } kTypes[] = {
        {".html", "text/html; charset=utf-8"}, {".css", "text/css; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"}, {".mjs", "text/javascript; charset=utf-8"}, {".json", "application/json; charset=utf-8"},
        {".webmanifest", "application/manifest+json; charset=utf-8"}, {".md", "text/markdown; charset=utf-8"}, {".txt", "text/plain; charset=utf-8"}, {".svg", "image/svg+xml"}, {".png", "image/png"},
        {".webp", "image/webp"}, {".jpg", "image/jpeg"}, {".ico", "image/x-icon"}, {".woff2", "font/woff2"}};
    const size_t dot = name.rfind('.');
    for (const auto& t : kTypes)
        if (dot != std::string::npos && name.compare(dot, std::string::npos, t.ext) == 0) return t.type;
    return nullptr;
}

// A name of ours, and nothing that leads out of the folder.
bool plain(const std::string& name) {
    return !name.empty() && name.size() < 200 && name.front() != '/' && name.find("..") == std::string::npos && name.find("//") == std::string::npos &&
           std::all_of(name.begin(), name.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-' || c == '/'; });
}

}  // namespace

std::vector<Route> Pages::routes() {
    return {{"GET", "/", Right::Open, [this](Asked& a) { file(a, web_, "index.html"); }},
            {"GET", "/web/*", Right::Open, [this](Asked& a) { file(a, web_, a.rest); }},
            {"GET", "/docs/", Right::Open, [this](Asked& a) { file(a, docs_, "contents.json"); }},
            {"GET", "/docs/*", Right::Open, [this](Asked& a) { file(a, docs_, a.rest); }},
            {"GET", "/v1/documents/licenses", Right::Open, [this](Asked& a) { file(a, licenses_, "THIRD_PARTY_LICENSES.md"); }}};
}

void Pages::file(Asked& a, const std::string& folder, const std::string& name) const {
    const char* const type = plain(name) ? type_of(name) : nullptr;
    const fs::path path = type ? fs::path(reinterpret_cast<const char8_t*>(folder.c_str())) / name : fs::path();
    std::error_code ec;
    if (!type || !fs::is_regular_file(path, ec)) {
        if (a.path == "/")
            return a.send(200, "text/plain; charset=utf-8", "The server runs, but the files of its page are not there" + (a.who.local ? ": the folder '" + folder + "' is missing or incomplete" : std::string()) + ". Unpack the archive again, over this folder: your models and settings stay. The API works without them.\n");
        return a.refuse(404, "not_here", "There is no such file.");
    }
    std::ifstream f(path, std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f.is_open()) return a.refuse(404, "not_here", "There is no such file.");
    // Known by its content, not by size and date: all files of a package carry the date of its version, so that a mended one of the same length would pass for the old one.
    Sha256 sum;
    sum.add(content.data(), content.size());
    const std::string tag = "\"" + sum.hex().substr(0, 32) + "\"", head = "ETag: " + tag + "\r\nCache-Control: no-cache\r\n" + kPolicy;
    if (a.req.header("if-none-match").find(tag) != std::string::npos) return a.send(304, type, {}, head);
    a.send(200, type, content, head);
}

}  // namespace bfuzed
