#include "server/page_original.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "util/console.hpp"

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

fs::path path_of(const std::string& s) { return fs::path(reinterpret_cast<const char8_t*>(s.c_str())); }
std::string text_of(const fs::path& p) {
    const std::u8string s = p.generic_u8string();
    return std::string(reinterpret_cast<const char*>(s.data()), s.size());
}

std::string shown(fs::path p) {                               // as this system writes it
    const std::u8string s = p.make_preferred().u8string();
    return std::string(reinterpret_cast<const char*>(s.data()), s.size());
}

bool same(const fs::path& a, const fs::path& b) {
    std::error_code ec, ed;
    if (fs::file_size(a, ec) != fs::file_size(b, ed) || ec || ed) return false;
    std::ifstream x(a, std::ios::binary), y(b, std::ios::binary);
    return x && y && std::equal(std::istreambuf_iterator<char>(x), std::istreambuf_iterator<char>(), std::istreambuf_iterator<char>(y), std::istreambuf_iterator<char>());
}

std::string escaped(const std::string& s) {
    std::string out;
    for (const char c : s) c == '&' ? out += "&amp;" : c == '<' ? out += "&lt;" : c == '>' ? out += "&gt;" : c == '"' ? out += "&quot;" : out += c;
    return out;
}

// No script, and nothing from any folder. A form may say where it comes from (same-origin): by that the server knows that it is its own.
constexpr const char* kHeaders = "Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'\r\nCache-Control: no-store\r\n"
                                 "X-Content-Type-Options: nosniff\r\nReferrer-Policy: same-origin\r\n";

// In the window of BFuzed Studio a page is the title bar, too: a strip by which the window is moved, and the signs of its four keys. That somebody presses one the window finds out by itself.
constexpr const char* kTitleBar = "<div class=\"bar\" aria-hidden=\"true\"><svg viewBox=\"0 0 16 16\"><path d=\"M2.5 3.5h11v9h-11zM8.5 8.5h3v2h-3z\"/></svg><svg viewBox=\"0 0 16 16\"><path d=\"M3.5 8h9\"/></svg>"
                                  "<svg viewBox=\"0 0 16 16\"><path d=\"M3.5 3.5h9v9h-9z\"/></svg><svg viewBox=\"0 0 16 16\"><path d=\"M4 4l8 8M12 4l-8 8\"/></svg></div>";

std::string page(const std::string& title, const std::string& body, bool in_window) {
    return "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>" + title + " - BFuzed</title><style>\n"
           ":root { color-scheme: dark; } body { margin: 0; min-height: 100vh; display: grid; place-content: center; padding: 72px 20px 40px; box-sizing: border-box; background: light-dark(#fbeedd, #0b0705); "
           "color: light-dark(#23150b, #f6ead9); font: 16px/1.5 system-ui, sans-serif; } main { max-width: 34rem; } h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; } p { margin: 0 0 14px; } "
           "ul { margin: 0 0 16px; padding: 12px 16px 12px 34px; border: 1px solid light-dark(#e2c9ab, #3a2a20); border-radius: 10px; font: 14px/1.7 ui-monospace, Consolas, monospace; overflow-wrap: anywhere; } "
           "code { font: 14px ui-monospace, Consolas, monospace; overflow-wrap: anywhere; } form { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; margin-top: 22px; } "
           "button, .key { padding: 11px 20px; border: 0; border-radius: 8px; background: #ffa62e; color: #1c0f04; font: 600 16px/1.3 system-ui, sans-serif; text-decoration: none; cursor: pointer; } p > .key { display: inline-block; margin-top: 10px; } a { color: inherit; } "
           ":focus-visible { outline: 2px solid currentColor; outline-offset: 3px; } .bar { position: fixed; inset: 0 0 auto; height: 56px; display: flex; justify-content: flex-end; -webkit-app-region: drag; app-region: drag; } "
           ".bar svg { width: 16px; height: 16px; padding: 20px 15px; fill: none; stroke: currentColor; stroke-width: 1.3; }\n</style></head><body>" + (in_window ? kTitleBar : "") + "<main><h1>" + title + "</h1>" + body + "</main></body></html>\n";
}

std::string count(size_t n, const char* one, const char* many) { return std::to_string(n) + " " + (n == 1 ? one : many); }
constexpr const char* kOpen = "<p><a class=\"key\" href=\"/\">Open the interface</a></p>";

}  // namespace

bool OriginalPage::there() const {
    std::error_code ec;
    return fs::is_regular_file(path_of(original_) / "index.html", ec);
}

std::vector<OriginalPage::Differs> OriginalPage::differ() const {
    std::vector<Differs> out;
    const fs::path from = path_of(original_), at = path_of(web_);
    std::error_code ec;
    for (fs::recursive_directory_iterator it(from, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (!it->is_regular_file(e)) continue;
        const fs::path rel = it->path().lexically_relative(from);
        if (!fs::is_regular_file(at / rel, e)) out.push_back({text_of(rel), true});
        else if (!same(it->path(), at / rel)) out.push_back({text_of(rel), false});
    }
    std::sort(out.begin(), out.end(), [](const Differs& a, const Differs& b) { return a.name < b.name; });
    return out;
}

bool OriginalPage::put_back(size_t& n, std::string& kept, std::string& err) {
    const std::lock_guard<std::mutex> lock(one_);
    n = 0, kept.clear();
    const std::vector<Differs> list = differ();
    std::error_code ec;
    if (std::any_of(list.begin(), list.end(), [](const Differs& d) { return !d.missing; })) {
        const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm t{};
#ifdef _WIN32
        localtime_s(&t, &now);
#else
        localtime_r(&now, &t);
#endif
        char when[32];
        std::strftime(when, sizeof when, "_%Y-%m-%d_%H-%M", &t);
        fs::path to = path_of(edited_) / path_of(version_ + when);
        for (int i = 2; fs::exists(to, ec); ++i) to = path_of(edited_) / path_of(version_ + when + "_" + std::to_string(i));
        // all of them first: before one is replaced, every one is safe
        for (const Differs& d : list) {
            if (d.missing) continue;
            const fs::path a = path_of(web_) / path_of(d.name), b = to / path_of(d.name);
            fs::create_directories(b.parent_path(), ec);
            if (!ec) fs::copy_file(a, b, fs::copy_options::overwrite_existing, ec);
            if (ec || !same(a, b)) return err = "Your file '" + d.name + "' could not be kept in '" + shown(to) + "', so nothing was changed. Is the drive full, or the folder write-protected?", false;
        }
        kept = shown(to);
    }
    for (const Differs& d : list) {
        const fs::path a = path_of(original_) / path_of(d.name), b = path_of(web_) / path_of(d.name);
        fs::path fresh = b;
        fresh += ".new";
        std::error_code none;
        fs::create_directories(b.parent_path(), none);
        fs::copy_file(a, fresh, fs::copy_options::overwrite_existing, ec);
        if (!ec) fs::rename(fresh, b, ec);                    // in one step: whoever reads it meanwhile gets the old one or the new one
        if (ec || !same(a, b)) {
            fs::remove(fresh, none);
            return err = "The file '" + d.name + "' of the interface could not be written. Another program may be using it, or the folder is write-protected.", false;
        }
        ++n;
    }
    return true;
}

std::vector<Route> OriginalPage::routes() {
    const auto send = [](Asked& a, const std::string& title, const std::string& body, int status = 200) { a.send(status, "text/html; charset=utf-8", page(title, body, a.req.header("cookie").find("bfuzed-door=") != std::string::npos), kHeaders); };
    const auto none = [this, send](Asked& a) {
        send(a, "There is no second copy of the interface", "<p>This BFuzed " + std::string(version_) + " has none beside it: it was built from its source, or the folder <code>original</code> is missing.</p><p>Unpack the archive "
                "again, over this folder. Your models and settings stay.</p>" + kOpen);
    };
    return {{"GET", "/original", Right::Open, [this, send, none](Asked& a) {
                 if (!there()) return none(a);
                 const std::vector<Differs> list = differ();
                 if (list.empty()) return send(a, "These are the original files", "<p>No file of the interface has been changed.</p>" + std::string(kOpen));
                 std::string rows;
                 for (size_t i = 0; i < std::min<size_t>(list.size(), 12); ++i) rows += "<li>" + escaped(list[i].name) + (list[i].missing ? " (missing)" : "") + "</li>";
                 if (list.size() > 12) rows += "<li>" + std::to_string(list.size() - 12) + " more</li>";
                 send(a, "Use the original files", "<p>" + count(list.size(), "file of the interface is", "files of the interface are") + " not as " + (list.size() == 1 ? "it" : "they") + " came with BFuzed " + version_ + ":</p><ul>" + rows +
                         "</ul><p>The original ones are put back. What you have changed is kept in <code>UserData/edited</code>.</p><form method=\"post\" action=\"/original\"><button>Use the original files</button>"
                         "<a href=\"/\">Leave them as they are</a></form>");
             }},
            {"POST", "/original", Right::Manage, [this, send, none](Asked& a) {
                 if (!there()) return none(a);
                 size_t n = 0;
                 std::string kept, err;
                 if (!put_back(n, kept, err)) return send(a, "That did not work", "<p>" + escaped(err) + "</p><p><a class=\"key\" href=\"/original\">Look again</a></p>", 500);
                 if (n) console::say("original files of the interface restored (%s)%s%s\n", console::ours(count(n, "file", "files")), kept.empty() ? "" : ", yours are in ", kept.c_str());
                 send(a, "The original files are back", (kept.empty() ? std::string("<p>Nothing of yours had to be put aside.</p>") : "<p>Your changed files are in <code>" + escaped(kept) + "</code>.</p>") + kOpen);
             }, true}};
}

}  // namespace bfuzed
