#include "util/folders.hpp"

#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <random>
#include <system_error>

#include "product.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace bfuzed::folders {
namespace fs = std::filesystem;

namespace {
fs::path path_of(std::string_view text) { return fs::path(std::u8string(text.begin(), text.end())); }

std::string text_of(fs::path path) {
    const std::u8string s = path.make_preferred().u8string();
    return std::string(s.begin(), s.end());
}

fs::path from_env(const char* name) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::char_traits<char>::length(name));
    std::wstring v(GetEnvironmentVariableW(wide.c_str(), nullptr, 0), L'\0');
    v.resize(v.empty() ? 0 : GetEnvironmentVariableW(wide.c_str(), v.data(), static_cast<DWORD>(v.size())));
    return fs::path(v);
#else
    const char* v = std::getenv(name);
    return fs::path(v ? v : "");
#endif
}

fs::path program_file() {
#ifdef _WIN32
    std::wstring self(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if (n < self.size()) { self.resize(n); break; }
        self.resize(self.size() * 2);
    }
    std::error_code ec;                                       // started by a link in another folder: that folder is not ours
    const fs::path real = fs::is_symlink(self, ec) ? fs::canonical(self, ec) : fs::path(self);
    return ec ? fs::path(self) : real;
#else
    std::error_code ec;
    return fs::read_symlink("/proc/self/exe", ec);
#endif
}

bool same_name(const fs::path& a, const fs::path& b) {
#ifdef _WIN32
    return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return a == b;
#endif
}

// The rest of `path` below `folder`; false when it lies elsewhere.
bool below(const fs::path& path, const fs::path& folder, fs::path& rest) {
    if (folder.empty()) return false;
    auto p = path.begin();
    for (const fs::path& f : folder) {
        if (f.empty()) continue;                              // behind a last separator
        if (p == path.end() || !same_name(*p, f)) return false;
        ++p;
    }
    rest.clear();
    for (; p != path.end(); ++p) rest /= *p;
    return true;
}

bool of_the_system(const fs::path& folder) {
#ifdef _WIN32
    static constexpr const char* kNames[] = {"ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "SystemRoot"};
    const auto place = [](const char* name) { return from_env(name); };
#else
    static constexpr const char* kNames[] = {"/usr", "/opt", "/bin", "/sbin", "/lib", "/lib64", "/snap", "/nix", "/gnu"};
    const auto place = [](const char* name) { return fs::path(name); };
#endif
    fs::path rest;
    for (const char* name : kNames)
        if (below(folder, place(name), rest)) return true;
    return false;
}

// May files be made in this folder? Only trying tells: rights, a drive that takes nothing and a guard against unknown programs all show no other way. The file goes again by itself.
bool takes_files(const fs::path& folder) {
    const fs::path file = folder / ("." + product_slug() + "-" + std::to_string(std::random_device{}()));
#ifdef _WIN32
    const HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_HIDDEN | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_DISK_FULL;               // full is another trouble: the user's files are not looked for elsewhere because of it
    CloseHandle(h);
#else
    const int fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return errno == ENOSPC || errno == EDQUOT;
    ::close(fd);
    ::unlink(file.c_str());
#endif
    return true;
}

// Can UserData/ be here? It is made when it is not.
bool can_be_home(const fs::path& at) {
    std::error_code ec;
    const fs::path data = at / kUserData;
    const bool made = !fs::is_directory(data, ec) && fs::create_directories(data, ec);
    const bool ok = fs::is_directory(data, ec) && takes_files(data);
    if (!ok && made) fs::remove(data, ec);
    return ok;
}

struct Program {
    fs::path root, parts, beside;                             // `beside`: the folder of the program file
    bool from_source = false, packaged = false;               // packaged: there is a Program/<version>/, and the program that people start lies at the top
};

const Program& program() {
    static const Program p = [] {
        Program r;
        const fs::path here = program_file().parent_path(), version = fs::path(kProgram) / kProductVersion;
        r.beside = r.root = here;
        std::error_code ec;
        if (!fs::is_directory(here / version, ec)) {
            // deeper: Program/<version>/engine/, or Program/<version>/ itself, where the programs of the version before are kept
            fs::path at = here;
            for (int up = 0; up < 2; ++up, at = at.parent_path()) {
                const std::string name = text_of(at.filename());
                if (at.parent_path().filename() != kProgram || name.empty() || name[0] < '0' || name[0] > '9') continue;
                r.root = at.parent_path().parent_path();
                r.parts = at;
                r.packaged = true;
                return r;
            }
            at = here;
            for (int up = 0; up < 4 && !at.empty(); ++up, at = at.parent_path())
                if (fs::is_regular_file(at / "engine" / "CMakeLists.txt", ec) && fs::is_directory(at / "web", ec)) {
                    r.parts = at;
                    r.from_source = true;
                    return r;
                }
        }
        r.parts = r.root / version;
        r.packaged = fs::is_directory(r.parts, ec);
        return r;
    }();
    return p;
}

struct Home {
    fs::path folder;
    HomeIs is = HomeIs::Beside;
};
std::once_flag g_home_once;
Home g_home;
bool g_home_works = true;

fs::path own_folder() {
#ifdef _WIN32
    const fs::path base = from_env("LOCALAPPDATA");
    return base.empty() ? base : base / kProductName;
#else
    const fs::path base = from_env("XDG_DATA_HOME"), user = from_env("HOME");
    if (base.is_absolute()) return base / product_slug();
    return user.empty() ? user : user / ".local" / "share" / product_slug();
#endif
}

const Home& where_home_is(const std::string& asked = {}) {
    std::call_once(g_home_once, [&] {
        if (const fs::path wanted = asked.empty() ? from_env("BFUZED_HOME") : path_of(asked); !wanted.empty()) {
            std::error_code ec;
            fs::path at = fs::absolute(wanted, ec).lexically_normal();
            if (!at.has_filename()) at = at.parent_path();    // "x/" is "x"
            g_home = {at, HomeIs::Asked};
            g_home_works = !ec && can_be_home(at);
            return;
        }
        const Program& p = program();
        const fs::path beside = p.from_source ? p.parts : p.root;
        const bool system = !p.from_source && of_the_system(beside);
        if (!system && can_be_home(beside)) { g_home = {beside, HomeIs::Beside}; return; }
        g_home = {own_folder(), system ? HomeIs::OwnSystem : HomeIs::OwnNoRight};
        if (g_home.folder.empty()) g_home = {beside, HomeIs::Beside};                       // no user to speak of
        g_home_works = can_be_home(g_home.folder);
    });
    return g_home;
}

}  // namespace

std::string root() { return text_of(program().root); }

std::string top_program() {
    const Program& p = program();
#ifdef _WIN32
    return text_of(p.packaged ? p.root / (product_slug() + ".exe") : program_file());
#else
    return text_of(p.packaged ? p.root / product_slug() : program_file());
#endif
}

std::string part(std::string_view name) { return text_of(program().parts / path_of(name)); }

std::string engine_program() {
#ifdef _WIN32
    const std::string name = product_slug() + "-engine.exe";
#else
    const std::string name = product_slug() + "-engine";
#endif
    const Program& p = program();
    return text_of(p.from_source ? p.beside / name : p.parts / "engine" / name);
}

std::string missing_part(const std::string& path) { return "A file of this program is missing: '" + path + "'. Unpack the archive again, over this folder: your models and settings stay."; }

std::string home() { return text_of(where_home_is().folder); }

HomeIs home_is() { return where_home_is().is; }

bool choose_home(const std::string& asked, std::string& err) {
    const Home& h = where_home_is(asked);
    if (!g_home_works) err = "Nothing can be written in the folder '" + text_of(h.folder) + "', where the settings and the models belong. --home names another one.";
    return g_home_works;
}

std::string user_data(std::string_view name) { return text_of(where_home_is().folder / kUserData / path_of(name)); }

std::vector<std::string> model_folders() {
    const fs::path mine = where_home_is().folder / kModels, beside = program().root / kModels;
    std::vector<std::string> all{text_of(mine)};
    std::error_code ec;
    if (!same_name(mine, beside) && fs::is_directory(beside, ec)) all.push_back(text_of(beside));
    return all;
}

std::string to_saved(const std::string& path) {
    fs::path rest;
    if (!below(path_of(path).lexically_normal(), where_home_is().folder, rest) || rest.empty()) return path;
    const std::u8string s = rest.generic_u8string();
    return std::string(s.begin(), s.end());
}

std::string from_saved(const std::string& saved) {
    const fs::path p = path_of(saved);
    return saved.empty() || p.is_absolute() ? saved : text_of((where_home_is().folder / p).lexically_normal());
}

}  // namespace bfuzed::folders
