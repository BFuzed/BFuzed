#include "server/download_part.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "chat_format.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMostRecord = 64u << 20;

std::string crc_text(uint32_t crc) {
    char b[16];
    std::snprintf(b, sizeof(b), "%08x", crc);
    return b;
}
bool crc_of(std::string_view s, uint32_t& crc) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), crc, 16);
    return s.size() == 8 && r.ec == std::errc() && r.ptr == s.data() + s.size();
}
bool number_of(std::string_view s, uint64_t& n) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return !s.empty() && r.ec == std::errc() && r.ptr == s.data() + s.size();
}
std::string line(const std::string& text) { return text + " #" + crc_text(crc32c(text.data(), text.size())) + "\n"; }

std::vector<std::string_view> words(std::string_view s) {
    std::vector<std::string_view> w;
    while (!s.empty()) {
        const size_t n = std::min(s.find(' '), s.size());
        if (n) w.push_back(s.substr(0, n));
        s.remove_prefix(std::min(n + 1, s.size()));
    }
    return w;
}

// What a record tells, up to the first line that is not whole.
struct Told {
    HalfFile::Wants wants;
    uint64_t at = 0;
    std::string state, digest, address;
    uint32_t running = 0;
    std::vector<uint32_t> sums;
    bool right = false;
};

bool read_first(std::string_view text, HalfFile::Wants& w) {
    Json j;
    std::string err;
    if (!json_parse(std::string(text), j, err)) return false;
    const auto str = [&](const char* key) {
        const Json* v = j.get(key);
        return v && v->is_str() ? v->s : std::string();
    };
    const auto num = [&](const char* key) {
        const Json* v = j.get(key);
        uint64_t n = 0;
        return v && v->type == Json::Num && number_of(v->s, n) ? n : 0;
    };
    if (str("what") != "BFuzed download" || num("version") != 1) return false;
    w.id = str("id"), w.title = str("title"), w.name = str("name"), w.role = str("role"), w.sha256 = str("sha256"), w.git_id = str("git_id");
    w.from = num("from"), w.bytes = num("bytes");
    if (const Json* u = j.get("urls"))
        for (const Json& x : u->a) w.urls.push_back(x.s);
    return true;
}

bool read_record(const std::string& path, Told& t) {
    std::string text;
    disk::Error e;
    if (!disk::load(HalfFile::record_of(path), kMostRecord, text, e)) return false;
    bool first = true;
    std::vector<uint32_t> sums;
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at);
        if (end == std::string::npos) break;                  // the last line was not finished
        const std::string_view all = std::string_view(text).substr(at, end - at);
        at = end + 1;
        const size_t mark = all.rfind(" #");
        uint32_t crc = 0;
        if (mark == std::string_view::npos || !crc_of(all.substr(mark + 2), crc) || crc != crc32c(all.data(), mark)) break;
        const std::string_view s = all.substr(0, mark);
        if (first) {
            if (!read_first(s, t.wants)) return false;
            first = false;
            continue;
        }
        const std::vector<std::string_view> w = words(s);
        if (w.empty()) break;
        uint64_t n = 0;
        if (w[0] == "piece" && w.size() == 3 && number_of(w[1], n) && n <= sums.size() && crc_of(w[2], crc)) {
            sums.resize(static_cast<size_t>(n));              // a piece that came a second time takes the place of the first
            sums.push_back(crc);
        } else if (w[0] == "pieces") {
            sums.clear();
            for (size_t i = 1; i < w.size(); ++i) {
                if (!crc_of(w[i], crc)) return !first;
                sums.push_back(crc);
            }
        } else if (w[0] == "at" && w.size() == 4 && number_of(w[1], n) && n % kBlock == 0 && n <= t.wants.bytes && sums.size() >= n / kPiece && crc_of(w[3], crc)) {
            t.at = n, t.state = w[2], t.running = crc;
            t.sums.assign(sums.begin(), sums.begin() + static_cast<std::ptrdiff_t>(n / kPiece));
        } else if (w[0] == "all" && w.size() == 2 && sums.size() == (t.wants.bytes + kPiece - 1) / kPiece) {
            t.at = t.wants.bytes, t.digest = w[1], t.sums = sums;
        } else if (w[0] == "address" && w.size() == 2) {
            t.address = w[1];
        } else if (w[0] == "right" && t.at == t.wants.bytes) {
            t.right = true;
        } else {
            break;
        }
    }
    return !first;
}

bool same(const HalfFile::Wants& a, const HalfFile::Wants& b) { return a.bytes == b.bytes && a.sha256 == b.sha256 && a.git_id == b.git_id; }

}  // namespace

bool HalfFile::read_wants(const std::string& path, Wants& w, uint64_t& written) {
    Told t;
    if (!disk::there(part_of(path)) || !read_record(path, t)) return false;
    w = std::move(t.wants);
    written = t.at;
    return true;
}

uint64_t HalfFile::have(const std::string& path, const Wants& w) {
    Told t;
    uint64_t size = 0, changed = 0;
    disk::Error e;
    if (!read_record(path, t) || !same(t.wants, w)) return 0;
    if (disk::file_info(part_of(path), size, changed, e)) return size >= t.at ? t.at : 0;
    return t.right && disk::file_info(path, size, changed, e) && size == w.bytes ? size : 0;
}

std::string HalfFile::first_line() const {
    std::string s = "{\"what\":\"BFuzed download\",\"version\":1,\"id\":" + json_quote(wants_.id) + ",\"title\":" + json_quote(wants_.title) + ",\"name\":" + json_quote(wants_.name) + ",\"role\":" + json_quote(wants_.role) +
                    ",\"bytes\":" + std::to_string(wants_.bytes) + ",\"from\":" + std::to_string(wants_.from) + ",\"sha256\":" + json_quote(wants_.sha256) + ",\"git_id\":" + json_quote(wants_.git_id) + ",\"urls\":[";
    for (size_t i = 0; i < wants_.urls.size(); ++i) s += (i ? "," : "") + json_quote(wants_.urls[i]);
    return line(s + "]}");
}

bool HalfFile::rewrite_record(disk::Error& e) {
    std::string s = first_line();
    if (!address_.empty()) s += line("address " + address_);
    if (written_) {
        std::string all = "pieces";
        for (const uint32_t crc : sums_) all += " " + crc_text(crc);
        s += line(all);
        s += written_ == wants_.bytes ? line("all " + digest_) : line("at " + std::to_string(written_) + " " + sha_.state() + " " + crc_text(running_));
    }
    if (right_) s += line("right");
    if (!disk::save(record_of(path_), s, e)) return false;
    kept_ = written_;
    sums_kept_ = sums_.size();
    return true;
}

bool HalfFile::begin(disk::Error& e) {
    written_ = kept_ = 0;
    sums_.clear();
    sums_kept_ = 0;
    running_ = 0;
    sha_ = Sha256();
    git_.reset();
    if (wants_.sha256.empty()) git_.emplace(wants_.bytes);
    digest_ = wants_.bytes ? "" : git_ ? git_->hex() : sha_.hex();
    right_ = false;
    return rewrite_record(e);                                 // first the record, then the file: a half file without a record is not ours
}

bool HalfFile::begin_again(disk::Error& e) { return begin(e); }

bool HalfFile::open(const std::string& path, const Wants& w, disk::Error& e) {
    close();
    path_ = path;
    const std::string part = part_of(path);
    Told t;
    const bool known = read_record(path, t);
    bool there = disk::there(part);
    if (there && !known && !disk::there(record_of(path))) {   // it is not ours. (With a record that cannot be read it is, and begins again)
        e.trouble = disk::Trouble::Exists;
        e.detail = part;
        return false;
    }
    if (known && !same(t.wants, w) && !discard(path, e)) return false;
    if (known && !same(t.wants, w)) there = false, t = {};
    wants_ = w;
    address_ = t.address;

    uint64_t size = 0, changed = 0;
    if (!there && t.right && disk::file_info(path, size, changed, e) && size == w.bytes) {     // it has got its name already; only the record was left
        written_ = kept_ = w.bytes;
        sums_ = t.sums, digest_ = t.digest, right_ = true;
        return true;
    }
    e = {};
    const auto room = [&](uint64_t bytes) {                   // looked at before anything is fetched; it is taken with the first bytes (add)
        disk::Drive d;
        disk::Error none;
        if (!disk::drive_of(path, d, none) || d.free >= bytes) return true;
        e.trouble = disk::Trouble::Full;
        e.detail = std::to_string(bytes) + " bytes are needed, " + std::to_string(d.free) + " are free";
        return false;
    };
    sized_ = false;
    if (!there) return room(w.bytes) && begin(e) && file_.open(part, disk::File::Mode::Create, e);
    if (!file_.open(part, disk::File::Mode::Change, e) || !file_.size(size, e)) return false;
    sized_ = size == w.bytes;
    // a small file without a SHA-256 begins again: its other checksum cannot stop in between
    if (size < t.at || !t.at || (w.sha256.empty() && t.at < w.bytes)) return (size >= w.bytes || room(w.bytes - size)) && begin(e);
    if (!sized_ && !file_.set_size(w.bytes, e)) return false;                                   // the last page is written whole; a crash may have come before its end was cut off
    sized_ = true;
    written_ = t.at, sums_ = t.sums, running_ = t.running, digest_ = t.digest, right_ = t.right;
    if (written_ < w.bytes && !sha_.go_on(t.state, written_)) return begin(e);
    return rewrite_record(e);
}

bool HalfFile::add(uint8_t* block, size_t n, disk::Error& e) {
    if (!sized_ && !file_.set_size(wants_.bytes, e)) {
        disk::Error none;
        file_.set_size(0, none);                              // what was taken before there was no more goes back
        return false;
    }
    sized_ = true;
    const size_t whole = (n + disk::kPage - 1) / disk::kPage * disk::kPage;
    std::memset(block + n, 0, whole - n);
    running_ = crc32c(block, n, running_);                    // before the SHA-256: whatever changes in the memory from here on shows in one of the two
    if (git_) git_->add(block, n);
    else sha_.add(block, n);
    if (!file_.write(written_, block, whole, e)) return false;
    written_ += n;
    if (whole != n && !file_.set_size(wants_.bytes, e)) return false;
    if (written_ % kPiece == 0 || written_ == wants_.bytes) {
        sums_.push_back(running_);
        running_ = 0;
    }
    if (written_ == wants_.bytes) digest_ = git_ ? git_->hex() : sha_.hex();
    return true;
}

bool HalfFile::keep(disk::Error& e) {
    if (kept_ == written_) return true;
    if (!file_.flush(e)) return false;
    std::string s;
    for (size_t i = sums_kept_; i < sums_.size(); ++i) s += line("piece " + std::to_string(i) + " " + crc_text(sums_[i]));
    if (written_ == wants_.bytes) s += line("all " + digest_);
    else if (!git_) s += line("at " + std::to_string(written_) + " " + sha_.state() + " " + crc_text(running_));
    if (!disk::append(record_of(path_), s, e)) return false;
    kept_ = written_;
    sums_kept_ = sums_.size();
    return true;
}

bool HalfFile::set_address(const std::string& url, disk::Error& e) {
    if (url == address_) return true;
    address_ = url;
    return disk::append(record_of(path_), line("address " + url), e);
}

bool HalfFile::compare(size_t i, uint8_t* memory, bool& good, disk::Error& e) const {
    uint32_t crc = 0;
    const uint64_t begin = i * kPiece, n = piece_bytes(i);
    for (uint64_t done = 0; done < n;) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(kReadAtOnce, n - done));
        size_t got = 0;
        if (!file_.read(begin + done, memory, (want + disk::kPage - 1) / disk::kPage * disk::kPage, got, e)) return false;
        if (got < want) {
            good = false;                                     // it ends too early
            return true;
        }
        crc = crc32c(memory, want, crc);
        done += want;
    }
    good = crc == sums_[i];
    return true;
}

bool HalfFile::patch(uint64_t at, uint8_t* block, size_t n, disk::Error& e) {
    const size_t whole = (n + disk::kPage - 1) / disk::kPage * disk::kPage;
    std::memset(block + n, 0, whole - n);
    return file_.write(at, block, whole, e) && (whole == n || file_.set_size(wants_.bytes, e));
}

bool HalfFile::set_right(disk::Error& e) {
    right_ = true;
    return file_.flush(e) && rewrite_record(e);
}

bool HalfFile::name_it(bool replace, disk::Error& e) {
    close();
    if (disk::there(part_of(path_)) && !disk::rename(part_of(path_), path_, replace, e)) return false;
    disk::Error late;                                         // the file is there and right; a record that stays is cleared away the next time
    disk::remove(record_of(path_), late);
    return true;
}

void HalfFile::clear_away(const std::string& path, const Wants& w) {
    Wants mine;
    uint64_t written = 0;
    disk::Error e;
    if (!disk::there(part_of(path)) || (read_wants(path, mine, written) && same(mine, w))) discard(path, e);
}

bool HalfFile::discard(const std::string& path, disk::Error& e) { return disk::remove(part_of(path), e) && disk::remove(record_of(path), e); }

}  // namespace bfuzed
