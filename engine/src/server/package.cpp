#include "server/package.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <system_error>

#include "chat_format.hpp"
#include "server/catalog.hpp"
#include "server/download_sum.hpp"
#include "server/versions.hpp"
#include "util/zip_reader.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <fcntl.h>
#include <gnu/libc-version.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr uint64_t kMostList = 4u << 20, kMostFile = 4ull << 30, kLinkFrom = 1u << 20;         // smaller files are copied: they may be edited, and a second name would change with the first
constexpr const char* kMark = "BFuzed list ";

fs::path path_of(std::string_view text) { return fs::path(std::u8string(text.begin(), text.end())); }

std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

bool is_sum(const std::string& s) { return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos; }

// "Program/1.2.0/web/index.html": no way out, no drive, no name that a system understands in its own way.
bool good_path(const std::string& p) {
    if (p.empty() || p.size() > 200 || p.front() == '/' || p.back() == '/' || p.find("//") != std::string::npos) return false;
    if (std::any_of(p.begin(), p.end(), [](char c) { return static_cast<unsigned char>(c) < 32 || std::string_view("\\:*?\"<>|").find(c) != std::string_view::npos; })) return false;
    for (const fs::path& part : path_of(p)) {
        const std::string s = text_of(part);
        if (s == "." || s == ".." || s.back() == '.' || s.back() == ' ') return false;
    }
    return true;
}

struct Members {                                              // of a JSON object; `ok` tells whether all that was needed was there
    const Json* j;
    bool ok = true;
    std::string text(const char* key) {
        const Json* v = j->get(key);
        ok = ok && v && v->is_str();
        return v && v->is_str() ? v->s : std::string();
    }
    uint64_t number(const char* key) {
        const Json* v = j->get(key);
        const bool good = v && v->type == Json::Num && !v->s.empty() && v->s.size() < 16 && v->s.find_first_not_of("0123456789") == std::string::npos;
        ok = ok && good;
        return good ? std::strtoull(v->s.c_str(), nullptr, 10) : 0;
    }
};

const std::vector<Json>& list_of(const Json* v) {
    static const std::vector<Json> none;
    return v && v->type == Json::Arr ? v->a : none;
}

bool flush_folder(const fs::path& p) {
#ifdef _WIN32
    (void)p;                                                  // NTFS keeps names by itself
    return true;
#else
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

// A new file that is on the drive when it is closed.
class NewFile {
public:
    explicit NewFile(const fs::path& p) {
#ifdef _WIN32
        h_ = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        good_ = h_ != INVALID_HANDLE_VALUE;
#else
        fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        good_ = fd_ >= 0;
#endif
        if (!good_) remember();
    }
    ~NewFile() { close(); }
    bool write(const void* data, size_t n) {
#ifdef _WIN32
        DWORD put = 0;
        good_ = good_ && WriteFile(h_, data, static_cast<DWORD>(n), &put, nullptr) && put == n;
#else
        const char* p = static_cast<const char*>(data);
        while (good_ && n) {
            const ssize_t k = ::write(fd_, p, n);
            if (k <= 0) good_ = false;
            else p += k, n -= static_cast<size_t>(k);
        }
#endif
        if (!good_ && !ec_) remember();
        return good_;
    }
    bool close(bool run = false) {
#ifdef _WIN32
        (void)run;
        if (h_ == INVALID_HANDLE_VALUE) return good_;
        good_ = good_ && FlushFileBuffers(h_);
        CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ < 0) return good_;
        if (run) ::fchmod(fd_, 0755);
        good_ = good_ && ::fsync(fd_) == 0;
        ::close(fd_);
        fd_ = -1;
#endif
        return good_;
    }
    std::string why() const { return ec_.message(); }

private:
    void remember() {
#ifdef _WIN32
        ec_ = std::error_code(static_cast<int>(GetLastError()), std::system_category());
#else
        ec_ = std::error_code(errno, std::generic_category());
#endif
    }
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool good_ = false;
    std::error_code ec_;
};

}  // namespace

const PackagePart* PackageList::part(const std::string& id) const {
    for (const PackagePart& p : parts)
        if (p.id == id) return &p;
    return nullptr;
}

bool read_package_list(const std::string& file, const std::vector<std::string>& withdrawn, PackageList& out, std::string& err) {
    out = {};
    SignedText t;
    if (const Signature s = read_signed(file, kSignedPackage, withdrawn, t); s != Signature::Good) { err = words(s); return false; }
    Json j;
    std::string why;
    const auto bad = [&](const std::string& what) { err = "its list cannot be used (" + what + ")."; return false; };
    if (!json_parse(t.text, j, why) || j.type != Json::Obj) return bad(why);
    Members m{&j};
    if (m.number("format") != 1) return bad("it is made for a newer version of the updater");
    PackageList l;
    l.version = m.text("version"), l.date = m.text("date"), l.system = m.text("system"), l.edition = m.text("edition"), l.from = m.text("from"), l.piece = m.number("piece");
    if (const Json* n = j.get("needs"); n && n->type == Json::Obj) {
        if (Members w{n}; n->get("windows")) l.needs_windows = static_cast<int>(w.number("windows"));
        if (Members g{n}; n->get("glibc")) l.needs_glibc = g.text("glibc");
    }
    for (const Json& x : list_of(j.get("news")))
        if (x.is_str()) l.news.push_back(x.s);
    for (const Json& x : list_of(j.get("history"))) {
        Members p{&x};
        VersionNews v{p.text("version"), p.text("date"), {}};
        for (const Json& n : list_of(x.get("news")))
            if (n.is_str()) v.news.push_back(n.s);
        if (!v.version.empty()) l.history.push_back(std::move(v));
    }
    if (!m.ok || l.version.empty() || l.version.find_first_not_of("0123456789.") != std::string::npos || !l.piece || l.piece > (256u << 20)) return bad("something that every one has is missing");
    for (const Json& x : list_of(j.get("parts"))) {
        Members p{&x};
        PackagePart v;
        v.id = p.text("id"), v.sha256 = p.text("sha256"), v.at = p.number("at"), v.bytes = p.number("bytes");
        if (!p.ok || !is_sum(v.sha256) || !v.bytes || l.part(v.id) || v.id.empty() || v.id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789") != std::string::npos) return bad("a part");
        l.parts.push_back(std::move(v));
    }
    std::set<std::string> paths;
    const std::string inside = "Program/" + l.version + "/";
    for (const Json& x : list_of(j.get("files"))) {
        Members p{&x};
        PackageFile f;
        f.path = p.text("path"), f.sha256 = p.text("sha256"), f.part = p.text("part"), f.bytes = p.number("bytes"), f.at = p.number("at"), f.packed = p.number("packed");
        const std::string how = p.text("how");
        f.deflated = how == "deflate";
        if (const Json* r = x.get("run")) f.run = r->b;
        uint64_t sum = 0;
        for (const Json& n : list_of(x.get("pieces"))) {
            f.pieces.push_back(n.type == Json::Num ? std::strtoull(n.s.c_str(), nullptr, 10) : 0);
            sum += f.pieces.back();
        }
        const PackagePart* part = l.part(f.part);
        const bool ours = f.path.find('/') == std::string::npos || f.path.rfind(inside, 0) == 0 || f.path.rfind("Models/", 0) == 0;
        if (!p.ok || !good_path(f.path) || !ours || !is_sum(f.sha256) || (!f.deflated && how != "stored") || !part || f.at + f.packed > part->bytes || f.bytes > kMostFile || (!f.deflated && f.bytes != f.packed) ||
            (f.pieces.empty() ? f.deflated && f.bytes > l.piece : sum != f.packed || f.pieces.size() != (f.bytes + l.piece - 1) / l.piece) || !paths.insert(f.path).second)
            return bad(f.path);
        l.files.push_back(std::move(f));
    }
    if (l.files.empty()) return bad("it is empty");
    l.file = file;
    out = std::move(l);
    return true;
}

bool find_package_list(std::string_view end, ListPlace& where) {
    const size_t p = end.rfind(kMark);
    if (p == std::string_view::npos) return false;
    const std::string s(end.substr(p + std::char_traits<char>::length(kMark), 80));
    char* e = nullptr;
    where.at = std::strtoull(s.c_str(), &e, 10);
    where.packed = std::strtoull(e, &e, 10);
    where.bytes = std::strtoull(e, &e, 10);
    return where.at && where.packed && where.bytes && where.packed <= kMostList && where.bytes <= kMostList;
}

bool unpack_list(std::string_view packed, const ListPlace& where, std::string& file, std::string& err) {
    std::vector<uint8_t> out;
    if (packed.size() != where.packed || !bz::zip::inflate(reinterpret_cast<const uint8_t*>(packed.data()), packed.size(), static_cast<size_t>(where.bytes), out, err)) {
        err = "its list is damaged.";
        return false;
    }
    file.assign(out.begin(), out.end());
    return true;
}

bool open_package(const std::string& path, const std::vector<std::string>& withdrawn, PackageList& out, std::string& err) {
    std::ifstream f(path_of(path), std::ios::binary | std::ios::ate);
    const uint64_t size = f ? static_cast<uint64_t>(f.tellg()) : 0;
    const auto read = [&](uint64_t at, uint64_t n) {
        std::string s(static_cast<size_t>(n), '\0');
        f.clear();
        f.seekg(static_cast<std::streamoff>(at));
        f.read(s.data(), static_cast<std::streamsize>(n));
        s.resize(static_cast<size_t>(f.gcount()));
        return s;
    };
    if (!size) { err = "'" + path + "' cannot be read."; return false; }
    const uint64_t tail = std::min<uint64_t>(size, 4096);
    ListPlace where;
    if (!find_package_list(read(size - tail, tail), where) || where.at + where.packed > size) { err = "'" + path + "' is not a package of BFuzed, or it is not complete."; return false; }
    std::string file;
    return unpack_list(read(where.at, where.packed), where, file, err) && read_package_list(file, withdrawn, out, err);
}

std::vector<std::string> parts_needed(const PackageList& l, const Known& known) {
    std::set<std::string> ids;
    for (const PackageFile& f : l.files)
        if (f.path.rfind("Models/", 0) != 0 && !known.count(f.sha256)) ids.insert(f.part);
    std::vector<std::string> all;
    for (const PackagePart& p : l.parts)
        if (ids.count(p.id)) all.push_back(p.id);
    return all;
}

uint64_t unpacked_bytes(const PackageList& l, const Known& known) {
    uint64_t n = 0;
    for (const PackageFile& f : l.files)
        if (f.path.rfind("Models/", 0) != 0 && (f.bytes < kLinkFrom || !known.count(f.sha256))) n += f.bytes;
    return n;
}

bool put_together(const PackageList& l, const Known& known, const std::map<std::string, PartPlace>& parts, const std::string& to, const std::function<bool(double)>& progress, std::string& err) {
    const fs::path base = path_of(to);
    const std::string inside = "Program/" + l.version + "/";
    uint64_t all = 0, done = 0;
    for (const PackageFile& f : l.files) all += f.bytes;
    const auto step = [&](uint64_t n) {
        done += n;
        if (!progress || progress(all ? static_cast<double>(done) / static_cast<double>(all) : 1.0)) return true;
        err = "";
        return false;
    };
    std::error_code ec, none;
    std::set<fs::path> folders;
    std::vector<uint8_t> out;
    std::string in;
    for (const PackageFile& f : l.files) {
        if (f.path.rfind("Models/", 0) == 0) { done += f.bytes; continue; }
        const bool top = f.path.find('/') == std::string::npos;
        const fs::path p = top ? base / "top" / path_of(f.path) : base / path_of(f.path.substr(inside.size()));
        const auto failed = [&](const std::string& why) { err = "'" + text_of(p) + "' cannot be written: " + why; return false; };
        fs::create_directories(p.parent_path(), ec);
        folders.insert(p.parent_path());
        if (fs::is_regular_file(p, none) && fs::file_size(p, none) == f.bytes && sha256_of(text_of(p)) == f.sha256) {          // from an attempt that was cut off
            if (!step(f.bytes)) return false;
            continue;
        }
        fs::remove(p, none);
        const auto k = known.find(f.sha256);
        if (k != known.end() && sha256_of(k->second) == f.sha256) {                           // the version that is here has the same file
            ec.clear();
            if (f.bytes >= kLinkFrom) fs::create_hard_link(path_of(k->second), p, ec);
            if (f.bytes < kLinkFrom || ec) {
                ec.clear();
                fs::copy_file(path_of(k->second), p, fs::copy_options::overwrite_existing, ec);
                if (ec) return failed(ec.message());
            }
            if (!step(f.bytes)) return false;
            continue;
        }
        const auto place = parts.find(f.part);
        std::ifstream part;
        if (place != parts.end()) part.open(path_of(place->second.path), std::ios::binary);
        if (!part) { err = "The part '" + f.part + "' of the package is missing."; return false; }
        part.seekg(static_cast<std::streamoff>(place->second.at + f.at));
        NewFile file(p);
        Sha256 sum;
        const std::vector<uint64_t> whole{f.packed};
        const std::vector<uint64_t>& pieces = f.pieces.empty() ? whole : f.pieces;
        uint64_t left = f.bytes;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const bool last = i + 1 == pieces.size();
            const auto put = [&](const void* data, size_t n) { sum.add(data, n); return file.write(data, n); };
            if (f.deflated) {
                in.assign(static_cast<size_t>(pieces[i]), '\0');
                part.read(in.data(), static_cast<std::streamsize>(in.size()));
                if (!last) in.append("\x03\0", 2);            // the empty block that ends a stream: a piece is followed by others otherwise
                const size_t n = static_cast<size_t>(last ? left : l.piece);
                if (!part || !bz::zip::inflate(reinterpret_cast<const uint8_t*>(in.data()), in.size(), n, out, err)) { err = "The part '" + f.part + "' of the package is damaged."; return false; }
                if (!put(out.data(), out.size())) return failed(file.why());
                left -= n;
                if (!step(n)) return false;
                continue;
            }
            while (left) {
                in.resize(static_cast<size_t>(std::min<uint64_t>(left, 1u << 20)));
                part.read(in.data(), static_cast<std::streamsize>(in.size()));
                if (!part) { err = "The part '" + f.part + "' of the package is damaged."; return false; }
                if (!put(in.data(), in.size())) return failed(file.why());
                left -= in.size();
                if (!step(in.size())) return false;
            }
        }
        if (!file.close(f.run)) return failed(file.why());
        if (sum.hex() != f.sha256) {
            fs::remove(p, none);
            err = "'" + f.path + "' came out of the package damaged. The disk or the RAM of this computer may be at fault.";
            return false;
        }
    }
    NewFile list(base / "package.json");                      // last: with it the folder is a version
    if (!list.write(l.file.data(), l.file.size()) || !list.close()) { err = "'" + text_of(base / "package.json") + "' cannot be written: " + list.why(); return false; }
    for (const fs::path& p : folders) flush_folder(p);
    return flush_folder(base);
}

std::string this_system() {
#ifdef _WIN32
    return "windows-x64";
#else
    return "linux-x64";
#endif
}

std::string lacks(const PackageList& l) {
#ifdef _WIN32
    using Version = LONG(WINAPI*)(OSVERSIONINFOW*);
    const auto version = reinterpret_cast<Version>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")));
    OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof(v);
    if (version && version(&v) == 0 && static_cast<int>(v.dwBuildNumber) < l.needs_windows) return "BFuzed " + l.version + " needs a newer Windows: build " + std::to_string(l.needs_windows) + ", this one is " + std::to_string(v.dwBuildNumber) + ".";
#else
    if (!l.needs_glibc.empty() && compare_versions(gnu_get_libc_version(), l.needs_glibc) < 0) return "BFuzed " + l.version + " needs glibc " + l.needs_glibc + " or newer, this system has " + gnu_get_libc_version() + ".";
#endif
    return "";
}

}  // namespace bfuzed
