#include "serve/prefix_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "platform/file_facts.hpp"
#include "weights/f16sum.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr char kMagic[8] = {'F', '1', '6', 'P', 'F', 'X', '0', '1'};
constexpr uint32_t kVersion = 1;
constexpr size_t kChunk = 1u << 20;   // payload checksum granularity

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t kind;                 // 1 segment, 2 state
    PrefixHash tag;
    PrefixHash key;
    uint64_t from, to;             // segment: the token range; state: from = 1 for a shared beginning, else 0; to = the position
    uint32_t n_tokens;             // token ids that follow the header (segment: to - from)
    uint32_t page_bytes;           // segment: bytes of one page image
    uint32_t n_segs;               // state: segment keys that follow the tokens
    uint32_t n_crc;                // checksums of the payload that follow
    uint64_t vec_n[4];             // state: floats of gdn, conv, idxtail, ple
    uint64_t payload_bytes;
    uint32_t var_crc;              // CRC32C of the variable section (tokens, segment keys, payload checksums)
    uint32_t header_crc;           // CRC32C of this header up to here
};

uint32_t header_crc_of(const FileHeader& h) { return crc32c(&h, offsetof(FileHeader, header_crc)); }

bool write_file(const std::string& path, const FileHeader& hin, const std::vector<int32_t>& tokens, const std::vector<PrefixHash>& segs, const uint8_t* payload) {
    FileHeader h = hin;
    const uint64_t n = h.payload_bytes;
    const uint32_t n_crc = static_cast<uint32_t>((n + kChunk - 1) / kChunk);
    std::vector<uint32_t> crcs(n_crc);
    for (uint32_t i = 0; i < n_crc; ++i) crcs[i] = crc32c(payload + static_cast<size_t>(i) * kChunk, static_cast<size_t>(std::min<uint64_t>(kChunk, n - static_cast<uint64_t>(i) * kChunk)));
    h.n_crc = n_crc;
    h.n_tokens = static_cast<uint32_t>(tokens.size());
    h.n_segs = static_cast<uint32_t>(segs.size());
    uint32_t vcrc = 0;
    vcrc = crc32c(tokens.data(), tokens.size() * 4, vcrc);
    vcrc = crc32c(segs.data(), segs.size() * sizeof(PrefixHash), vcrc);
    vcrc = crc32c(crcs.data(), crcs.size() * 4, vcrc);
    h.var_crc = vcrc;
    h.header_crc = header_crc_of(h);
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1;
    ok = ok && (tokens.empty() || std::fwrite(tokens.data(), 4, tokens.size(), f) == tokens.size());
    ok = ok && (segs.empty() || std::fwrite(segs.data(), sizeof(PrefixHash), segs.size(), f) == segs.size());
    ok = ok && std::fwrite(crcs.data(), 4, crcs.size(), f) == crcs.size();
    ok = ok && (n == 0 || std::fwrite(payload, 1, static_cast<size_t>(n), f) == static_cast<size_t>(n));
    ok = (std::fflush(f) == 0) && ok;
    std::fclose(f);
    std::error_code ec;
    if (!ok) { fs::remove(tmp, ec); return false; }
    fs::rename(tmp, path, ec);
    if (ec) { fs::remove(tmp, ec); return false; }
    return true;
}

struct Parsed {
    FileHeader h{};
    std::vector<int32_t> tokens;
    std::vector<PrefixHash> segs;
    std::vector<uint32_t> crcs;
    long payload_off = 0;
};

// Reads and verifies the header and the variable section of a file. The payload is read by the caller.
bool read_header(FILE* f, const PrefixHash& tag, uint32_t kind, Parsed& p) {
    if (std::fread(&p.h, sizeof(p.h), 1, f) != 1) return false;
    if (std::memcmp(p.h.magic, kMagic, 8) != 0 || p.h.version != kVersion || p.h.kind != kind || !(p.h.tag == tag)) return false;
    if (p.h.header_crc != header_crc_of(p.h)) return false;
    if (p.h.n_tokens > (1u << 24) || p.h.n_segs > (1u << 20) || p.h.n_crc > (1u << 24)) return false;
    p.tokens.resize(p.h.n_tokens);
    p.segs.resize(p.h.n_segs);
    p.crcs.resize(p.h.n_crc);
    if (p.h.n_tokens && std::fread(p.tokens.data(), 4, p.h.n_tokens, f) != p.h.n_tokens) return false;
    if (p.h.n_segs && std::fread(p.segs.data(), sizeof(PrefixHash), p.h.n_segs, f) != p.h.n_segs) return false;
    if (p.h.n_crc && std::fread(p.crcs.data(), 4, p.h.n_crc, f) != p.h.n_crc) return false;
    uint32_t vcrc = crc32c(p.tokens.data(), p.tokens.size() * 4);
    vcrc = crc32c(p.segs.data(), p.segs.size() * sizeof(PrefixHash), vcrc);
    vcrc = crc32c(p.crcs.data(), p.crcs.size() * 4, vcrc);
    if (vcrc != p.h.var_crc) return false;
    if (p.h.n_crc != (p.h.payload_bytes + kChunk - 1) / kChunk) return false;
    p.payload_off = std::ftell(f);
    return true;
}

bool read_payload(FILE* f, const Parsed& p, uint8_t* dst) {
    if (p.h.payload_bytes && std::fread(dst, 1, static_cast<size_t>(p.h.payload_bytes), f) != static_cast<size_t>(p.h.payload_bytes)) return false;
    for (uint32_t i = 0; i < p.h.n_crc; ++i) {
        const size_t off = static_cast<size_t>(i) * kChunk;
        if (crc32c(dst + off, static_cast<size_t>(std::min<uint64_t>(kChunk, p.h.payload_bytes - off))) != p.crcs[i]) return false;
    }
    return true;
}

std::string hex16(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return b;
}

// A file that one store has for itself and that goes with it. The system lets go of it however the process ends: whoever can take it knows that nobody lives there.
class OwnedFile {
public:
    OwnedFile() = default;
    OwnedFile(const OwnedFile&) = delete;
    OwnedFile& operator=(const OwnedFile&) = delete;
    ~OwnedFile() { drop(); }
#ifdef _WIN32
    bool take(const std::string& path, bool create) {
        h_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, create ? OPEN_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
    }
    void drop() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    bool take(const std::string& path, bool create) {
        fd_ = ::open(path.c_str(), O_RDWR | O_CLOEXEC | (create ? O_CREAT : 0), 0600);
        if (fd_ < 0) return false;
        struct stat mine{}, named{};   // the one before us may have removed the name between our open and our lock: then we hold a file that nobody else can see
        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0 && ::fstat(fd_, &mine) == 0 && ::stat(path.c_str(), &named) == 0 && mine.st_dev == named.st_dev && mine.st_ino == named.st_ino) {
            path_ = path;
            return true;
        }
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    void drop() {
        if (fd_ < 0) return;
        ::unlink(path_.c_str());   // under the lock
        ::close(fd_);
        fd_ = -1;
    }

private:
    int fd_ = -1;
    std::string path_;
#endif
};

}  // namespace

// The folder of one store's swap images. Requests are numbered from 1 in every process, so two servers of one model must not share a folder: the file `owner` in it is held for as long as the store
// lives. Whoever takes the folder has it with all that is in it, and it is gone when he lets go: a store takes its own, and at its start those of servers that died.
struct PrefixStore::SwapHome {
    std::string dir;
    OwnedFile owner;
    bool held = false;
    bool take(const std::string& d) {
        dir = d;
        return held = owner.take(d + "/owner", true);
    }
    ~SwapHome() {
        if (!held) return;
        std::error_code ec, rc;
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (e.path().filename() != "owner") fs::remove(e.path(), rc);
        owner.drop();
        fs::remove(dir, rc);   // (stays when another store took it in this moment: it is not empty then)
    }
};

PrefixStore::PrefixStore(const PrefixStoreOptions& o) : o_(o) {}

std::string PrefixHash::hex() const {
    char b[40];
    std::snprintf(b, sizeof(b), "%016llx%016llx", static_cast<unsigned long long>(a), static_cast<unsigned long long>(this->b));
    return b;
}

std::vector<PrefixHash> prefix_hashes(const int32_t* tokens, size_t n, size_t step) {
    std::vector<PrefixHash> out;
    out.reserve(n / step + 1);
    PrefixHash h{0x243F6A8885A308D3ull, 0x13198A2E03707344ull};
    out.push_back(h);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 1;
        h.a = mix(h.a ^ (t * 0xFF51AFD7ED558CCDull));
        h.b = mix(h.b + t * 0xC4CEB9FE1A85EC53ull + (h.a >> 17));
        if ((i + 1) % step == 0) out.push_back(h);
    }
    return out;
}

PrefixHash make_prefix_tag(const void* data, size_t n) {
    PrefixHash h{0x452821E638D01377ull, 0xBE5466CF34E90C6Cull};
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h.a = mix(h.a ^ (static_cast<uint64_t>(p[i]) + 1) * 0xFF51AFD7ED558CCDull);
        h.b = mix(h.b + (static_cast<uint64_t>(p[i]) + 7) * 0xC4CEB9FE1A85EC53ull + (h.a >> 11));
    }
    return h;
}

PrefixStore::~PrefixStore() {
    {
        std::lock_guard<std::mutex> lk(qmu_);
        stop_ = true;
    }
    qcv_.notify_all();
    if (writer_.joinable()) writer_.join();
}

std::string PrefixStore::seg_path(const PrefixHash& k) const { return root_ + "/kv/" + k.hex() + ".seg"; }
std::string PrefixStore::state_path(const PrefixHash& k) const { return root_ + "/st/" + k.hex() + ".state"; }

bool PrefixStore::open(std::string& err) {
    root_ = o_.dir + "/" + o_.tag.hex();
    std::error_code ec;
    fs::create_directories(root_ + "/kv", ec);
    fs::create_directories(root_ + "/st", ec);
    fs::create_directories(root_ + "/swap", ec);
    if (ec) { err = "prompt cache: cannot create '" + root_ + "' (" + files::system_error(ec) + ")"; return false; }
    for (const auto& e : fs::directory_iterator(root_ + "/swap", ec)) {   // the images of servers that are gone; what cannot be taken belongs to one that runs
        std::error_code rc;
        const fs::file_type type = e.symlink_status(rc).type();
        if (type == fs::file_type::directory) SwapHome().take(e.path().string());
        else if (type == fs::file_type::regular) OwnedFile().take(e.path().string(), false);   // earlier versions put their images here, without a folder
    }
    std::random_device rd;
    for (int i = 0; i < 16 && !swap_home_; ++i) {   // again under another name when a store that starts now took the new folder for a dead one
        const std::string dir = root_ + "/swap/" + hex16(static_cast<uint64_t>(rd()) << 32 | rd());
        auto home = std::make_unique<SwapHome>();
        if (fs::create_directory(dir, ec) && home->take(dir)) swap_home_ = std::move(home);
    }
    if (!swap_home_) { err = "prompt cache: cannot create a folder in '" + root_ + "/swap'"; return false; }
    scan();
    writer_ = std::thread([this] { writer_main(); });
    return true;
}

// Indexes the files of the directory; a file that does not verify is deleted.
void PrefixStore::scan() {
    std::error_code ec;
    std::vector<std::pair<fs::file_time_type, std::string>> by_age;
    for (const auto& e : fs::directory_iterator(root_ + "/kv", ec)) {
        const std::string name = e.path().filename().string();
        FILE* f = std::fopen(e.path().string().c_str(), "rb");
        Parsed p;
        bool ok = f && name.size() == 36 && name.substr(32) == ".seg" && read_header(f, o_.tag, 1, p) && p.h.key.hex() == name.substr(0, 32);
        if (f) std::fclose(f);
        if (ok) segs_[p.h.key] = SegInfo{e.path().string(), static_cast<uint64_t>(e.file_size(ec))};
        else fs::remove(e.path(), ec);
    }
    for (const auto& e : fs::directory_iterator(root_ + "/st", ec)) {
        const std::string name = e.path().filename().string();
        FILE* f = std::fopen(e.path().string().c_str(), "rb");
        Parsed p;
        bool ok = f && name.size() == 38 && name.substr(32) == ".state" && read_header(f, o_.tag, 2, p) && p.h.key.hex() == name.substr(0, 32);
        if (f) std::fclose(f);
        if (ok) {
            for (const PrefixHash& s : p.segs)
                if (!segs_.count(s)) ok = false;
        }
        if (!ok) { fs::remove(e.path(), ec); continue; }
        StateInfo si;
        si.pos = static_cast<int>(p.h.to);
        si.path = e.path().string();
        si.bytes = static_cast<uint64_t>(e.file_size(ec));
        si.segs = p.segs;
        si.shared = p.h.from == 1;
        states_[p.h.key] = si;
        by_age.emplace_back(e.last_write_time(ec), name);
    }
    std::sort(by_age.begin(), by_age.end());
    for (const auto& a : by_age)
        for (auto& kv : states_)
            if (kv.second.path.size() >= 38 && kv.second.path.substr(kv.second.path.size() - 38) == a.second) kv.second.used = ++tick_;
    gc();   // segments no state refers to
}

uint64_t PrefixStore::disk_bytes() const { return pub_bytes_; }

uint64_t PrefixStore::stored_points() const { return pub_entries_; }

void PrefixStore::publish_locked() {
    uint64_t n = 0;
    for (const auto& kv : segs_) n += kv.second.bytes;
    for (const auto& kv : states_) n += kv.second.bytes;
    pub_bytes_ = n;
    pub_entries_ = states_.size();
}

int PrefixStore::find(const int32_t* tokens, size_t n) {
    if (static_cast<int>(n) < o_.min_tokens || n <= static_cast<size_t>(o_.boundary)) return 0;
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, n, static_cast<size_t>(o_.boundary));
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = (n - 1) / static_cast<size_t>(o_.boundary); i >= 1; --i) {
        auto it = states_.find(hs[i]);
        if (it == states_.end() || it->second.pos != static_cast<int>(i) * o_.boundary) continue;
        bool all = true;
        for (const PrefixHash& s : it->second.segs)
            if (!segs_.count(s)) { all = false; break; }
        if (!all) continue;
        it->second.used = ++tick_;
        return it->second.pos;
    }
    return 0;
}

bool PrefixStore::load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) {
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(o_.boundary));
    const PrefixHash key = hs[static_cast<size_t>(pos / o_.boundary)];
    std::string spath;
    std::vector<PrefixHash> seg_keys;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(key);
        if (it == states_.end()) { err = "the stored point is gone"; return false; }
        spath = it->second.path;
        seg_keys = it->second.segs;
    }
    auto bad = [&](const std::string& path, const char* why) {
        err = std::string(why) + ": '" + path + "'";
        std::error_code ec;
        fs::remove(path, ec);
        std::lock_guard<std::mutex> lk(mu_);
        auto s = states_.find(key);
        if (s != states_.end()) states_.erase(s);
        publish_locked();
        return false;
    };
    // the state
    {
        FILE* f = std::fopen(spath.c_str(), "rb");
        Parsed p;
        if (!f || !read_header(f, o_.tag, 2, p) || !(p.h.key == key) || p.h.to != static_cast<uint64_t>(pos) || p.segs != seg_keys) {
            if (f) std::fclose(f);
            return bad(spath, "state file does not verify");
        }
        std::vector<uint8_t> buf(static_cast<size_t>(p.h.payload_bytes));
        const bool ok = read_payload(f, p, buf.data());
        std::fclose(f);
        if (!ok) return bad(spath, "state payload does not verify");
        const uint64_t total = (p.h.vec_n[0] + p.h.vec_n[1] + p.h.vec_n[2] + p.h.vec_n[3]) * 4;
        if (total != p.h.payload_bytes) return bad(spath, "state sizes do not add up");
        std::vector<float>* vecs[4] = {&state.gdn, &state.conv, &state.idxtail, &state.ple};
        const uint8_t* q = buf.data();
        for (int i = 0; i < 4; ++i) {
            vecs[i]->resize(static_cast<size_t>(p.h.vec_n[i]));
            std::memcpy(vecs[i]->data(), q, vecs[i]->size() * 4);
            q += vecs[i]->size() * 4;
        }
    }
    // the segments, in order
    const size_t seg_tok = static_cast<size_t>(o_.segment_tokens);
    for (size_t k = 0; k < seg_keys.size(); ++k) {
        const size_t e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos)), s = k * seg_tok;
        std::string path;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = segs_.find(seg_keys[k]);
            if (it == segs_.end()) { err = "a segment of the stored point is gone"; return false; }
            path = it->second.path;
        }
        FILE* f = std::fopen(path.c_str(), "rb");
        Parsed p;
        const size_t pages = (e - s) / 64;
        if (!f || !read_header(f, o_.tag, 1, p) || !(p.h.key == seg_keys[k]) || p.h.from != s || p.h.to != e || p.h.page_bytes != o_.page_image_bytes ||
            p.h.payload_bytes != pages * o_.page_image_bytes || p.tokens.size() != e - s || !std::equal(p.tokens.begin(), p.tokens.end(), tokens + s)) {
            if (f) std::fclose(f);
            err = "segment file does not verify: '" + path + "'";
            std::error_code ec;
            fs::remove(path, ec);
            std::lock_guard<std::mutex> lk(mu_);
            segs_.erase(seg_keys[k]);
            publish_locked();
            return false;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(p.h.payload_bytes));
        const bool ok = read_payload(f, p, buf.data());
        std::fclose(f);
        if (!ok) {
            err = "segment payload does not verify: '" + path + "'";
            std::error_code ec;
            fs::remove(path, ec);
            std::lock_guard<std::mutex> lk(mu_);
            segs_.erase(seg_keys[k]);
            publish_locked();
            return false;
        }
        if (!put(static_cast<int>(s / 64), static_cast<int>(e / 64), buf.data(), err)) return false;
    }
    ++hits_;
    return true;
}

bool PrefixStore::has_point(const int32_t* tokens, int pos) const {
    if (pos <= 0 || pos % o_.boundary != 0) return false;
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(o_.boundary));
    std::lock_guard<std::mutex> lk(mu_);
    auto it = states_.find(hs[static_cast<size_t>(pos / o_.boundary)]);
    return it != states_.end() && it->second.pos == pos;
}

bool PrefixStore::reserve_copy(uint64_t bytes, std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lk(qmu_);
    auto room = [&] { return stop_ || copy_inflight_ == 0 || copy_inflight_ + bytes <= o_.max_copy_bytes; };
    const bool ok = wait.count() > 0 ? room_cv_.wait_for(lk, wait, room) : room();
    if (!ok || stop_) return false;
    copy_inflight_ += bytes;
    return true;
}

void PrefixStore::release_copy(uint64_t bytes) {
    {
        std::lock_guard<std::mutex> lk(qmu_);
        copy_inflight_ -= std::min(copy_inflight_, bytes);
    }
    room_cv_.notify_all();
}

bool PrefixStore::store_impl(const int32_t* tokens, int pos, const StateImage& state, const GetPages* get, const ViewPages* view, std::chrono::milliseconds wait) {
    if (pos < o_.min_tokens || pos <= 0 || pos % o_.boundary != 0 || root_.empty()) return false;
    const std::vector<PrefixHash> hs = prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(o_.boundary));
    const PrefixHash skey = hs[static_cast<size_t>(pos / o_.boundary)];
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(skey);
        if (it != states_.end()) { it->second.used = ++tick_, it->second.shared |= state.shared; return true; }
        if (pending_.count(skey)) return true;
    }
    std::error_code ec;
    const uint64_t state_bytes = (state.gdn.size() + state.conv.size() + state.idxtail.size() + state.ple.size()) * 4;
    const size_t seg_tok = static_cast<size_t>(o_.segment_tokens);
    const size_t n_seg = (static_cast<size_t>(pos) + seg_tok - 1) / seg_tok;
    std::vector<PrefixHash> seg_keys(n_seg);
    std::vector<size_t> missing;
    uint64_t need = state_bytes + 4096, footprint = state_bytes + 4096;
    for (size_t k = 0; k < n_seg; ++k) {
        const size_t e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos));
        seg_keys[k] = hs[e / static_cast<size_t>(o_.boundary)];
        const uint64_t b = (e - k * seg_tok) / 64 * o_.page_image_bytes;
        footprint += b;
        std::lock_guard<std::mutex> lk(mu_);
        if (!segs_.count(seg_keys[k]) && !pending_.count(seg_keys[k])) { need += b; missing.push_back(k); }
    }
    if (footprint > o_.budget_bytes) return false;          // a point larger than the whole budget would be written and removed again
    uint64_t queued = 0;
    {
        std::lock_guard<std::mutex> lk(qmu_);
        queued = pending_bytes_;
    }
    const fs::space_info sp = fs::space(root_, ec);
    if (!ec && sp.available < need + queued + o_.min_free_bytes) return false;
    // Each job is queued as soon as it is built (the writer drains the queue while the next segment is copied): a buffer that is queued stays in memory until
    // it is written, so it counts against max_copy_bytes, whether the writer copied it or another holder lent it. A point larger than that limit is paced by
    // the writer's progress.
    auto enqueue = [&](Job&& j) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_[j.key] = true;
        }
        {
            std::lock_guard<std::mutex> lk(qmu_);
            pending_bytes_ += j.queued_bytes;
            queue_.push_back(std::move(j));
        }
        qcv_.notify_one();
    };
    auto not_kept_up = [&] {
        if (wait.count() > 0) console::detail("[prefix cache] not stored: the disk writer is not keeping up\n");
    };
    for (size_t k : missing) {
        const size_t e = std::min<size_t>((k + 1) * seg_tok, static_cast<size_t>(pos)), s = k * seg_tok;
        Job j;
        j.path = seg_path(seg_keys[k]);
        j.key = seg_keys[k];
        j.from = static_cast<int>(s);
        j.to = static_cast<int>(e);
        j.tokens.assign(tokens + s, tokens + e);
        j.payload = (e - s) / 64 * o_.page_image_bytes;
        if (view) j.buf = (*view)(static_cast<int>(s / 64), static_cast<int>(e / 64));
        if (!reserve_copy(j.payload, wait)) { not_kept_up(); return false; }
        j.copy_bytes = j.payload;
        if (!j.buf) {
            if (!get) { release_copy(j.copy_bytes); return false; }
            std::shared_ptr<uint8_t[]> own(new uint8_t[static_cast<size_t>(j.payload)]);
            std::string err;
            if (!(*get)(static_cast<int>(s / 64), static_cast<int>(e / 64), own.get(), err)) {
                console::detail("[prefix cache] not stored: %s\n", console::reason(err));
                release_copy(j.copy_bytes);
                return false;   // the segments queued before stay (an orphan is removed at the next write); the state is not written
            }
            j.buf = std::move(own);
        }
        j.queued_bytes = j.payload + j.tokens.size() * 4 + 4096;
        enqueue(std::move(j));
    }
    Job sj;
    sj.is_state = true;
    sj.path = state_path(skey);
    sj.key = skey;
    sj.pos = pos;
    sj.segs = seg_keys;
    sj.queued_bytes = state_bytes + 4096 + n_seg * sizeof(PrefixHash);
    sj.older.assign(hs.begin() + 1, hs.begin() + static_cast<long>(state.older_than(pos) / o_.boundary));   // the shorter points of the same token path
    if (!reserve_copy(state_bytes, wait)) { not_kept_up(); return false; }
    sj.copy_bytes = state_bytes;
    sj.state = state;
    enqueue(std::move(sj));
    return true;
}

void PrefixStore::flush() {
    std::unique_lock<std::mutex> lk(qmu_);
    idle_cv_.wait(lk, [&] { return queue_.empty() && !busy_; });
}

bool PrefixStore::flush(std::chrono::milliseconds budget) {
    std::unique_lock<std::mutex> lk(qmu_);
    return idle_cv_.wait_for(lk, budget, [&] { return queue_.empty() && !busy_; });
}

void PrefixStore::stop_writing() {
    std::lock_guard<std::mutex> lk(qmu_);
    for (const Job& j : queue_) {
        pending_bytes_ -= std::min(pending_bytes_, j.queued_bytes);
        copy_inflight_ -= std::min(copy_inflight_, j.copy_bytes);
    }
    queue_.clear();
    room_cv_.notify_all();
}

uint64_t PrefixStore::forget() {
    stop_writing();
    flush();                                                          // the file that is being written
    std::map<PrefixHash, StateInfo> states;
    std::map<PrefixHash, SegInfo> segs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        states.swap(states_);
        segs.swap(segs_);
        pending_.clear();
        publish_locked();
    }
    // the files go without the lock: running replies ask this store, too
    uint64_t freed = 0;
    std::error_code ec;
    for (const auto& kv : states) freed += kv.second.bytes, fs::remove(kv.second.path, ec);
    for (const auto& kv : segs) freed += kv.second.bytes, fs::remove(kv.second.path, ec);
    return freed + forget_folder(o_.dir, o_.tag.hex());
}

uint64_t PrefixStore::forget_folder(const std::string& dir, const std::string& keep) {
    uint64_t freed = 0;
    std::error_code ec;
    const auto real_folder = [](const fs::path& p) { std::error_code e; return fs::symlink_status(p, e).type() == fs::file_type::directory; };   // not a link to somewhere else
    for (const auto& store : fs::directory_iterator(dir, ec)) {
        const std::string tag = store.path().filename().string();
        if (tag == keep || tag.size() != 32 || tag.find_first_not_of("0123456789abcdef") != std::string::npos || !real_folder(store.path())) continue;
        for (const auto& [part, ending] : {std::pair{"kv", ".seg"}, std::pair{"st", ".state"}}) {
            if (!real_folder(store.path() / part)) continue;
            std::error_code le;
            for (const auto& f : fs::directory_iterator(store.path() / part, le)) {
                if (f.path().extension() != ending || f.symlink_status(le).type() != fs::file_type::regular) continue;
                const uint64_t bytes = f.file_size(le);
                if (fs::remove(f.path(), le)) freed += bytes;
            }
        }
    }
    return freed;
}

void PrefixStore::writer_main() {
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(qmu_);
            qcv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            j = std::move(queue_.front());
            queue_.pop_front();
            busy_ = true;
        }
        bool skipped = false;
        const bool ok = write_job(j, skipped);
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.erase(j.key);
        }
        if (skipped) console::detail("[prefix cache] a point was not stored: a segment it needs is no longer on disk (disk budget)\n");
        else if (!ok) console::detail("[prefix cache] writing %s failed\n", j.path.c_str());
        {
            std::lock_guard<std::mutex> lk(qmu_);
            busy_ = false;
            pending_bytes_ -= std::min(pending_bytes_, j.queued_bytes);
            copy_inflight_ -= std::min(copy_inflight_, j.copy_bytes);
            if (queue_.empty()) idle_cv_.notify_all();
        }
        room_cv_.notify_all();
    }
}

bool PrefixStore::write_job(const Job& j, bool& skipped) {
    skipped = false;
    FileHeader h{};
    std::memcpy(h.magic, kMagic, 8);
    h.version = kVersion;
    h.tag = o_.tag;
    h.key = j.key;
    std::error_code ec;
    if (!j.is_state) {
        h.kind = 1;
        h.from = static_cast<uint64_t>(j.from);
        h.to = static_cast<uint64_t>(j.to);
        h.page_bytes = static_cast<uint32_t>(o_.page_image_bytes);
        h.payload_bytes = j.payload;
        if (!write_file(j.path, h, j.tokens, {}, j.buf.get())) return false;
        const uint64_t fsz = static_cast<uint64_t>(fs::file_size(j.path, ec));
        written_ += fsz;
        std::lock_guard<std::mutex> lk(mu_);
        segs_[j.key] = SegInfo{j.path, fsz};
        publish_locked();
        return true;
    }
    h.kind = 2;
    h.from = j.state.shared;
    h.to = static_cast<uint64_t>(j.pos);
    const std::vector<float>* vecs[4] = {&j.state.gdn, &j.state.conv, &j.state.idxtail, &j.state.ple};
    uint64_t total = 0;
    for (int i = 0; i < 4; ++i) {
        h.vec_n[i] = vecs[i]->size();
        total += vecs[i]->size() * 4;
    }
    h.payload_bytes = total;
    std::vector<uint8_t> buf(static_cast<size_t>(total));
    uint8_t* q = buf.data();
    for (int i = 0; i < 4; ++i) {
        std::memcpy(q, vecs[i]->data(), vecs[i]->size() * 4);
        q += vecs[i]->size() * 4;
    }
    {   // the segments it needs must be on disk (a failed segment write leaves the point unstored)
        std::lock_guard<std::mutex> lk(mu_);
        for (const PrefixHash& s : j.segs)
            if (!segs_.count(s)) { skipped = true; return false; }
    }
    if (!write_file(j.path, h, {}, j.segs, buf.data())) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        StateInfo si;
        si.pos = j.pos;
        si.path = j.path;
        si.bytes = static_cast<uint64_t>(fs::file_size(j.path, ec));
        si.segs = j.segs;
        si.shared = j.state.shared;
        si.used = ++tick_;
        written_ += si.bytes;
        states_[j.key] = si;
        // the conversation moved on: its shorter points are of no use any more (their files are removed, nothing is written for them)
        for (size_t i = 0; i < j.older.size(); ++i) {
            auto it = states_.find(j.older[i]);
            if (it != states_.end() && it->second.pos == static_cast<int>((i + 1)) * o_.boundary && it->second.pos < j.pos && !it->second.shared) {
                drop_state(it->first);
                ++superseded_;
            }
        }
        gc_locked();
    }
    return true;
}

void PrefixStore::drop_state(const PrefixHash& k) {
    auto it = states_.find(k);
    if (it == states_.end()) return;
    std::error_code ec;
    fs::remove(it->second.path, ec);
    states_.erase(it);
}

void PrefixStore::gc() {
    std::lock_guard<std::mutex> lk(mu_);
    gc_locked();
}

// Keeps the directory inside its budget: the least recently used points go first, then the segments no remaining point refers to.
void PrefixStore::gc_locked() {
    auto total = [&] {
        uint64_t n = swap_bytes_.load();   // a swapped request's image has the room first
        for (const auto& kv : segs_) n += kv.second.bytes;
        for (const auto& kv : states_) n += kv.second.bytes;
        return n;
    };
    auto drop_unreferenced = [&] {
        std::map<PrefixHash, bool> ref;
        for (const auto& kv : states_)
            for (const PrefixHash& s : kv.second.segs) ref[s] = true;
        std::error_code ec;
        for (auto it = segs_.begin(); it != segs_.end();) {
            if (!ref.count(it->first) && !pending_.count(it->first)) {
                fs::remove(it->second.path, ec);
                it = segs_.erase(it);
            } else {
                ++it;
            }
        }
    };
    drop_unreferenced();
    while (total() > o_.budget_bytes && !states_.empty()) {
        auto lru = states_.begin();
        for (auto it = states_.begin(); it != states_.end(); ++it)
            if (it->second.used < lru->second.used) lru = it;
        drop_state(lru->first);
        drop_unreferenced();
    }
    publish_locked();
}

// ---- swap images ----

std::string PrefixStore::swap_path(uint64_t id) const { return swap_home_->dir + "/" + hex16(id) + ".swap"; }

namespace {
constexpr uint32_t kSwapKind = 3;

bool seek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<long long>(off), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

// Writes header (filled in at the end), payload in pieces, then the payload's checksums; renamed into place when complete.
class SwapFileWriter final : public PrefixBacking::SwapWriter {
public:
    SwapFileWriter(std::string path, const PrefixHash& tag, uint64_t id, uint64_t bytes, uint64_t file_bytes, std::atomic<uint64_t>& counted)
        : path_(std::move(path)), tmp_(path_ + ".tmp"), bytes_(bytes), file_bytes_(file_bytes), counted_(counted) {
        std::memset(&h_, 0, sizeof(h_));
        std::memcpy(h_.magic, kMagic, 8);
        h_.version = kVersion;
        h_.kind = kSwapKind;
        h_.tag = tag;
        h_.key = PrefixHash{id, bytes};
        h_.payload_bytes = bytes;
        f_ = std::fopen(tmp_.c_str(), "wb");
        if (f_ && std::fwrite(&h_, sizeof(h_), 1, f_) != 1) close_remove();
        counted_ += file_bytes_;   // the budget counts it from now on (swap_drop takes it out again)
    }
    ~SwapFileWriter() override {
        if (!done_) {
            close_remove();
            counted_ -= std::min(counted_.load(), file_bytes_);
        }
    }
    bool ok() const { return f_ != nullptr; }
    bool write(const uint8_t* p, size_t n, std::string& err) override {
        if (!f_ || done_ || written_ + n > bytes_) { err = "swap file: write past its size or after an error"; return false; }
        for (size_t left = n; left > 0;) {   // the checksum of every MiB of the payload
            const size_t run = std::min<size_t>(left, kChunk - static_cast<size_t>(written_ % kChunk));
            crc_ = crc32c(p, run, crc_);
            written_ += run;
            p += run;
            left -= run;
            if (written_ % kChunk == 0 || written_ == bytes_) {
                crcs_.push_back(crc_);
                crc_ = 0;
            }
        }
        if (std::fwrite(p - n, 1, n, f_) != n) { err = "swap file: the drive did not take the write ('" + tmp_ + "')"; close_remove(); return false; }
        return true;
    }
    bool finish(std::string& err) override {
        if (!f_ || written_ != bytes_) { err = "swap file: incomplete image"; return false; }
        h_.n_crc = static_cast<uint32_t>(crcs_.size());
        h_.var_crc = crc32c(crcs_.data(), crcs_.size() * 4);
        h_.header_crc = header_crc_of(h_);
        bool good = crcs_.empty() || std::fwrite(crcs_.data(), 4, crcs_.size(), f_) == crcs_.size();
        good = good && std::fseek(f_, 0, SEEK_SET) == 0 && std::fwrite(&h_, sizeof(h_), 1, f_) == 1;
        good = (std::fflush(f_) == 0) && good;
        std::fclose(f_);
        f_ = nullptr;
        std::error_code ec;
        if (good) fs::rename(tmp_, path_, ec);
        if (!good || ec) {
            fs::remove(tmp_, ec);
            err = "swap file: could not be completed on the drive ('" + path_ + "')";
            return false;
        }
        done_ = true;
        return true;
    }

private:
    void close_remove() {
        if (f_) std::fclose(f_);
        f_ = nullptr;
        std::error_code ec;
        fs::remove(tmp_, ec);
    }
    std::string path_, tmp_;
    FileHeader h_{};
    FILE* f_ = nullptr;
    uint64_t bytes_ = 0, file_bytes_ = 0, written_ = 0;
    uint32_t crc_ = 0;
    std::vector<uint32_t> crcs_;
    bool done_ = false;
    std::atomic<uint64_t>& counted_;
};

class SwapFileReader final : public PrefixBacking::SwapReader {
public:
    ~SwapFileReader() override {
        if (f_) std::fclose(f_);
    }
    bool open(const std::string& path, const PrefixHash& tag, uint64_t id, std::string& err) {
        f_ = std::fopen(path.c_str(), "rb");
        if (!f_) { err = "swap file: cannot open '" + path + "'"; return false; }
        bool ok = std::fread(&h_, sizeof(h_), 1, f_) == 1 && std::memcmp(h_.magic, kMagic, 8) == 0 && h_.version == kVersion && h_.kind == kSwapKind &&
                  h_.tag == tag && h_.key.a == id && h_.header_crc == header_crc_of(h_) && h_.n_crc == (h_.payload_bytes + kChunk - 1) / kChunk;
        if (ok) {   // the checksums follow the payload
            crcs_.resize(h_.n_crc);
            ok = seek64(f_, sizeof(h_) + h_.payload_bytes) && (crcs_.empty() || std::fread(crcs_.data(), 4, crcs_.size(), f_) == crcs_.size()) &&
                 crc32c(crcs_.data(), crcs_.size() * 4) == h_.var_crc && seek64(f_, sizeof(h_));
        }
        if (!ok) { err = "swap file: '" + path + "' does not verify"; return false; }
        return true;
    }
    bool read(uint8_t* p, size_t n, std::string& err) override {
        if (!f_ || read_ + n > h_.payload_bytes) { err = "swap file: read past the image"; return false; }
        if (std::fread(p, 1, n, f_) != n) { err = "swap file: short read"; return false; }
        for (size_t left = n; left > 0;) {
            const size_t run = std::min<size_t>(left, kChunk - static_cast<size_t>(read_ % kChunk));
            crc_ = crc32c(p, run, crc_);
            read_ += run;
            p += run;
            left -= run;
            if (read_ % kChunk == 0 || read_ == h_.payload_bytes) {
                if (crc_ != crcs_[static_cast<size_t>((read_ - 1) / kChunk)]) { err = "swap file: a checksum of the image does not match"; return false; }
                crc_ = 0;
            }
        }
        return true;
    }

private:
    FILE* f_ = nullptr;
    FileHeader h_{};
    std::vector<uint32_t> crcs_;
    uint64_t read_ = 0;
    uint32_t crc_ = 0;
};
}  // namespace

std::unique_ptr<PrefixBacking::SwapWriter> PrefixStore::swap_create(uint64_t id, uint64_t bytes, std::string& err) {
    if (!swap_home_) { err = "the prompt cache's disk tier is not open"; return nullptr; }
    const uint64_t file_bytes = sizeof(FileHeader) + bytes + (bytes + kChunk - 1) / kChunk * 4;
    if (file_bytes > o_.budget_bytes) {
        char b[160];
        std::snprintf(b, sizeof(b), "the image (%.0f MiB) is larger than the disk tier's budget (%.0f MiB)", static_cast<double>(file_bytes) / 1048576.0,
                      static_cast<double>(o_.budget_bytes) / 1048576.0);
        err = b;
        return nullptr;
    }
    std::error_code ec;
    uint64_t queued = 0;
    {
        std::lock_guard<std::mutex> lk(qmu_);
        queued = pending_bytes_;
    }
    const fs::space_info sp = fs::space(root_, ec);
    if (!ec && sp.available < file_bytes + queued + o_.min_free_bytes) {
        char b[160];
        std::snprintf(b, sizeof(b), "the drive keeps %.1f GB free and has %.1f GB for a %.0f MiB image", static_cast<double>(o_.min_free_bytes) / 1e9,
                      static_cast<double>(sp.available) / 1e9, static_cast<double>(file_bytes) / 1048576.0);
        err = b;
        return nullptr;
    }
    auto w = std::make_unique<SwapFileWriter>(swap_path(id), o_.tag, id, bytes, file_bytes, swap_bytes_);
    if (!w->ok()) { err = "swap file: cannot create '" + swap_path(id) + "'"; return nullptr; }
    {   // the least recently used points give their room (the image counts against the budget while it exists)
        std::lock_guard<std::mutex> lk(mu_);
        gc_locked();
    }
    return w;
}

std::unique_ptr<PrefixBacking::SwapReader> PrefixStore::swap_open(uint64_t id, std::string& err) {
    if (!swap_home_) { err = "the prompt cache's disk tier is not open"; return nullptr; }
    auto r = std::make_unique<SwapFileReader>();
    if (!r->open(swap_path(id), o_.tag, id, err)) return nullptr;
    return r;
}

void PrefixStore::swap_drop(uint64_t id) {
    if (!swap_home_) return;
    std::error_code ec;
    const std::string p = swap_path(id);
    const uint64_t sz = static_cast<uint64_t>(fs::file_size(p, ec));
    if (ec) return;
    fs::remove(p, ec);
    if (!ec) swap_bytes_ -= std::min(swap_bytes_.load(), sz);
    std::lock_guard<std::mutex> lk(mu_);
    publish_locked();
}

}  // namespace bfuzed
