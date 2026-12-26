// ffmpeg_api.cpp - finds and binds FFmpeg's libraries at run time and the module's video status.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "ffmpeg_api.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#include <cstdlib>
#include "platform/os.hpp"
#endif

#include <algorithm>
#include <mutex>
#include <utility>

#include "util/folders.hpp"
#include "vision.hpp"

namespace bfuzed::vision {
namespace {
#ifdef _WIN32
std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) std::max(n, 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t) std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

#endif

// "C:\..." or "C:/..." or "\\server\..."; on Linux: "/..."
bool is_absolute_path(const std::string& p) {
#ifndef _WIN32
    return !p.empty() && p[0] == '/';
#else
    if (p.size() >= 3 && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':' && (p[2] == '\\' || p[2] == '/')) return true;
    return p.size() >= 2 && p[0] == '\\' && p[1] == '\\';
#endif
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (!dir.empty() && (dir.back() == '\\' || dir.back() == '/')) return dir + name;
#ifdef _WIN32
    return dir + "\\" + name;
#else
    return dir + "/" + name;
#endif
}

std::string dir_of(const std::string& file) {
    const size_t k = file.find_last_of("\\/");
    return k == std::string::npos ? std::string() : file.substr(0, k);
}

#ifdef _WIN32
using LibHandle = HMODULE;
#else
using LibHandle = void*;
#endif

struct Lib {
    LibHandle module = nullptr;
    std::string file;   // full path
    explicit operator bool() const { return module != nullptr; }
};

// The first directory of `dirs` from which `name` loads. The library stays loaded for the life of the process.
Lib load_from(const std::vector<std::string>& dirs, const std::string& name) {
    for (const std::string& d : dirs) {
        if (d.empty()) continue;
        const std::string full = join_path(d, name);
#ifdef _WIN32
        HMODULE h = LoadLibraryExW(widen(full).c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!h) continue;
        wchar_t buf[32768];
        const DWORD n = GetModuleFileNameW(h, buf, (DWORD) (sizeof buf / sizeof buf[0]));
        Lib l;
        l.module = h;
        l.file = n > 0 && n < sizeof buf / sizeof buf[0] ? narrow(std::wstring(buf, n)) : full;
        return l;
#else
        void* h = dlopen(full.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        Lib l;
        l.module = h;
        l.file = full;
        return l;
#endif
    }
    return {};
}

#ifdef _WIN32
std::string lib_name(const char* base, int major) { return std::string(base) + "-" + std::to_string(major) + ".dll"; }
#else
std::string lib_name(const char* base, int major) { return "lib" + std::string(base) + ".so." + std::to_string(major); }
#endif

std::string version_text(unsigned v) { return std::to_string(v >> 16) + "." + std::to_string((v >> 8) & 255) + "." + std::to_string(v & 255); }

// One function of one library: false (and the name in `missing`) when absent.
template <class Fn>
bool bind(const Lib& lib, const char* name, Fn& slot, std::string& missing) {
#ifdef _WIN32
    FARPROC p = GetProcAddress(lib.module, name);
#else
    void* p = dlsym(lib.module, name);
#endif
    if (!p) {
        missing = name;
        return false;
    }
    slot = reinterpret_cast<Fn>(p);
    return true;
}

bool bind_all(Ffmpeg& f, const Lib& util, const Lib& format, const Lib& codec, const Lib& scale, std::string& missing) {
#define FF_BIND(lib, name) \
    if (!bind(lib, #name, f.name, missing)) return false
    FF_BIND(util, avutil_version);
    FF_BIND(util, av_frame_alloc);
    FF_BIND(util, av_frame_free);
    FF_BIND(util, av_frame_unref);
    FF_BIND(util, av_frame_apply_cropping);
    FF_BIND(util, av_strerror);
    FF_BIND(util, av_dict_set);
    FF_BIND(util, av_dict_free);
    FF_BIND(util, av_log_set_level);
    FF_BIND(util, av_frame_clone);
    FF_BIND(format, avformat_version);
    FF_BIND(format, avformat_open_input);
    FF_BIND(format, avformat_find_stream_info);
    FF_BIND(format, av_find_best_stream);
    FF_BIND(format, av_read_frame);
    FF_BIND(format, avformat_close_input);
    FF_BIND(codec, avcodec_version);
    FF_BIND(codec, avcodec_alloc_context3);
    FF_BIND(codec, avcodec_parameters_to_context);
    FF_BIND(codec, avcodec_open2);
    FF_BIND(codec, avcodec_send_packet);
    FF_BIND(codec, avcodec_receive_frame);
    FF_BIND(codec, avcodec_free_context);
    FF_BIND(codec, av_packet_alloc);
    FF_BIND(codec, av_packet_free);
    FF_BIND(codec, av_packet_unref);
    FF_BIND(scale, swscale_version);
    FF_BIND(scale, sws_getContext);
    FF_BIND(scale, sws_scale);
    FF_BIND(scale, sws_freeContext);
    FF_BIND(scale, sws_getCoefficients);
    FF_BIND(scale, sws_getColorspaceDetails);
    FF_BIND(scale, sws_setColorspaceDetails);
#undef FF_BIND
    return true;
}

std::mutex g_dir_mutex;
std::string g_dir;

std::vector<std::string> search_dirs() {
    std::vector<std::string> dirs;
    std::string set;
    {
        std::lock_guard<std::mutex> lock(g_dir_mutex);
        set = g_dir;
    }
    if (!set.empty()) {
        if (is_absolute_path(set)) {
            dirs.push_back(set);
        } else {
#ifdef _WIN32
            wchar_t buf[MAX_PATH * 4];
            const DWORD n = GetFullPathNameW(widen(set).c_str(), (DWORD) (sizeof buf / sizeof buf[0]), buf, nullptr);
            if (n > 0 && n < sizeof buf / sizeof buf[0]) dirs.push_back(narrow(std::wstring(buf, n)));
#else
            char* real = realpath(set.c_str(), nullptr);
            if (real) { dirs.push_back(real); std::free(real); }
#endif
        }
    }
#ifdef _WIN32
    {
        wchar_t buf[32768];
        const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof buf / sizeof buf[0]));
        if (n > 0 && n < sizeof buf / sizeof buf[0]) {
            const std::string exe_dir = dir_of(narrow(std::wstring(buf, n)));
            if (!exe_dir.empty()) dirs.insert(dirs.end(), {exe_dir, folders::root()});       // beside bfuzed, too: there an update leaves them alone
        }
    }
#else
    {
        char buf[4096];
        const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof buf);
        if (n > 0 && n < sizeof buf) {
            const std::string exe_dir = dir_of(std::string(buf, n));
            if (!exe_dir.empty()) dirs.insert(dirs.end(), {exe_dir, folders::root()});       // beside bfuzed, too: there an update leaves them alone
        }
    }
    for (const char* sys : {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/lib", "/usr/lib"}) dirs.push_back(sys);
#endif
#ifdef _WIN32
    {
        const DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        if (need > 0) {
            std::wstring env(need, L'\0');
            const DWORD got = GetEnvironmentVariableW(L"PATH", env.data(), need);
            env.resize(got);
            const std::string path = narrow(env);
            size_t at = 0;
            while (at <= path.size()) {
                size_t semi = path.find(';', at);
                if (semi == std::string::npos) semi = path.size();
                std::string e = path.substr(at, semi - at);
                at = semi + 1;
                if (e.size() >= 2 && e.front() == '"' && e.back() == '"') e = e.substr(1, e.size() - 2);
                if (is_absolute_path(e)) dirs.push_back(e);
            }
        }
    }
#endif
    return dirs;
}

}  // namespace

int Ffmpeg::open_media(ff::AVFormatContext** format, const std::string& path) const {
    ff::AVDictionary* only = nullptr;
    av_dict_set(&only, "format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,ogg,flv,asf,mxf,dv,nut,rm,wtv,ivf,obu,h264,hevc,m4v,vc1,mjpeg,yuv4mpegpipe,gif,apng,webp,webp_pipe,tiff_pipe", 0);
    av_dict_set(&only, "protocol_whitelist", "file", 0);
    const int r = avformat_open_input(format, path.c_str(), nullptr, &only);
    av_dict_free(&only);
    if (r < 0) *format = nullptr;                             // a failed open frees the context itself
    return r;
}

std::string Ffmpeg::error_text(int code) const {
    if (av_strerror) {
        char buf[256] = {};
        if (av_strerror(code, buf, sizeof buf) >= 0 && buf[0]) return buf;
    }
    return "error " + std::to_string(code);
}

bool load_ffmpeg(const std::vector<ff::AbiRow>& rows, const std::vector<std::string>& dirs, Ffmpeg& out, std::string& why) {
    std::string last_err;
    std::vector<std::string> tried;
    for (const ff::AbiRow& row : rows) {
        const std::string fmt_name = lib_name("avformat", row.avformat);
        const Lib format = load_from(dirs, fmt_name);
        if (!format) {
            tried.push_back(fmt_name);
            continue;
        }
        const std::vector<std::string> beside = {dir_of(format.file)};
        auto companion = [&](const char* base, int major) {
            const std::string name = lib_name(base, major);
            Lib l = load_from(beside, name);
            if (!l) l = load_from(dirs, name);
            return std::make_pair(l, name);
        };
        const auto util = companion("avutil", row.avutil);
        const auto codec = companion("avcodec", row.avcodec);
        const auto scale = companion("swscale", row.swscale);
        const std::pair<Lib, std::string>* absent = !util.first ? &util : !codec.first ? &codec : !scale.first ? &scale : nullptr;
        if (absent) {
            last_err = "FFmpeg " + std::to_string(row.release) + " is incomplete: " + fmt_name + " loaded, " + absent->second + " did not";
            continue;
        }
        Ffmpeg f;
        std::string missing;
        if (!bind_all(f, util.first, format, codec.first, scale.first, missing)) {
            last_err = "FFmpeg's libraries lack " + missing;
            continue;
        }
        const unsigned vf = f.avformat_version(), vc = f.avcodec_version(), vu = f.avutil_version(), vs = f.swscale_version();
        if ((int) (vf >> 16) != row.avformat || (int) (vc >> 16) != row.avcodec || (int) (vu >> 16) != row.avutil || (int) (vs >> 16) != row.swscale) {
            last_err = "FFmpeg's libraries are from different releases (libavformat " + version_text(vf) + ", libavcodec " + version_text(vc) +
                       ", libavutil " + version_text(vu) + ", libswscale " + version_text(vs) + ")";
            continue;
        }
        f.abi = row;
        f.version = "FFmpeg " + std::to_string(row.release) + " (libavformat " + version_text(vf) + ")";
        f.path = format.file;
        f.av_log_set_level(ff::kLogQuiet);
        out = std::move(f);
        why.clear();
        return true;
    }
    if (!last_err.empty()) {
        why = last_err;
    } else {
        std::string names;
        for (size_t i = 0; i < tried.size(); ++i) names += (i ? ", " : "") + tried[i];
        why = "the FFmpeg libraries (" + names + ") were not found beside the program or on the PATH. --ffmpeg-dir names their folder.";
    }
    return false;
}

namespace {
struct Process {
    std::once_flag once;
    Ffmpeg ff;
    bool ok = false;
    std::string why;
};

Process& process() {
    static Process p;
    return p;
}

}  // namespace

const Ffmpeg* ffmpeg(std::string& why) {
    Process& p = process();
    std::call_once(p.once, [&] {
        const std::vector<ff::AbiRow> rows(ff::kAbiRows, ff::kAbiRows + ff::kAbiRowCount);
        p.ok = load_ffmpeg(rows, search_dirs(), p.ff, p.why);
    });
    if (!p.ok) {
        why = p.why;
        return nullptr;
    }
    why.clear();
    return &p.ff;
}

void set_ffmpeg_dir(const std::string& dir) {
    std::lock_guard<std::mutex> lock(g_dir_mutex);
    g_dir = dir;
}

bool video_available(std::string& status) {
    std::string why;
    const Ffmpeg* f = ffmpeg(why);
    if (!f) {
        status = why;
        return false;
    }
    status = f->version + (f->path.empty() ? "" : " from '" + f->path + "'");
    return true;
}

}  // namespace bfuzed::vision
