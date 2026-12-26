#include "server/settings_facts.hpp"

#include <cstdlib>
#include <filesystem>
#include <sstream>

#include "util/folders.hpp"
#include "vision/ffmpeg_abi.hpp"

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

constexpr double kGB = 1073741824.0;

fs::path path_of(const std::string& utf8) { return fs::path(reinterpret_cast<const char8_t*>(utf8.c_str())); }
std::string text_of(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(reinterpret_cast<const char*>(s.c_str()), s.size());
}
bool there(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

fs::path engine_folder() { return path_of(folders::engine_program()).parent_path(); }

// The folders in which the engine looks for a library, in its order.
std::vector<fs::path> places(const std::string& folder) {
    std::vector<fs::path> p;
    if (!folder.empty()) p.push_back(path_of(folder));
    p.push_back(engine_folder());
#ifdef _WIN32
    const wchar_t* const env = _wgetenv(L"PATH");
    std::wstringstream in(env ? env : L"");
    for (std::wstring one; std::getline(in, one, L';');) {
        if (one.size() > 1 && one.front() == L'"' && one.back() == L'"') one = one.substr(1, one.size() - 2);
        if (!one.empty()) p.emplace_back(one);
    }
#else
    for (const char* system : {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/lib", "/usr/lib"}) p.emplace_back(system);
#endif
    return p;
}

}  // namespace

std::string ffmpeg_release(const std::string& folder) {
    const std::vector<fs::path> in = places(folder);
    for (int i = 0; i < ff::kAbiRowCount; ++i) {              // the newest one first, as the engine takes them
        const std::string major = std::to_string(ff::kAbiRows[i].avformat);
#ifdef _WIN32
        const std::string file = "avformat-" + major + ".dll";
#else
        const std::string file = "libavformat.so." + major;
#endif
        for (const fs::path& p : in)
            if (there(p / file)) return std::to_string(ff::kAbiRows[i].release);
    }
    return {};
}

bool pdfium_there(const std::string& folder) {
    std::vector<fs::path> in;
#ifdef _WIN32
    const char *const file = "pdfium.dll", *const inside = "bin";
#else
    const char *const file = "libpdfium.so", *const inside = "lib";
#endif
    if (!folder.empty()) in = {path_of(folder), path_of(folder) / inside};
    in.push_back(engine_folder());
#ifndef _WIN32
    for (const char* system : {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/lib", "/usr/lib"}) in.emplace_back(system);
#endif
    for (const fs::path& p : in)
        if (there(p / file)) return true;
    return false;
}

int gpu_series(const std::string& name) {
    const auto has = [&](const char* what) { return name.find(what) != std::string::npos; };
    const size_t at = name.find("RTX ");
    if (at == std::string::npos || has("Quadro")) return 0;
    if (has(" PRO ")) return 50;                              // the cards for workstations: of the same three generations under other numbers
    if (has(" Ada")) return 40;
    const std::string number = name.substr(at + 4, 5);
    if (number.size() == 5 && number[0] == 'A' && number.find_first_not_of("0123456789", 1) == std::string::npos) return 30;
    const int series = std::atoi(number.c_str()) / 100;
    return series == 30 || series == 40 || series == 50 ? series : 0;
}

DiskRoom disk_room(const std::string& folder) {
    DiskRoom r;
    std::error_code ec;
    fs::path p = path_of(folder);
    if (fs::is_directory(p, ec)) {
        double bytes = 0;
        for (fs::recursive_directory_iterator it(p, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code one;
            if (it->is_regular_file(one)) bytes += static_cast<double>(it->file_size(one));
        }
        r.used = bytes / kGB;
    } else {
        r.used = 0;
    }
    while (!p.empty() && !fs::exists(p, ec) && p.has_parent_path() && p.parent_path() != p) p = p.parent_path();            // it is made when it is needed
    if (const fs::space_info s = fs::space(p, ec); !ec) r.free = static_cast<double>(s.available) / kGB;
#ifdef _WIN32
    r.drive = text_of(p.root_name());
#endif
    return r;
}

}  // namespace bfuzed
