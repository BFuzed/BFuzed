#include "server/download_carry.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <set>

#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
constexpr int kMostRounds = 2;                                // so often a damaged part comes again
using Seconds = std::chrono::duration<double>;

std::vector<uint32_t> blocks_of(uint64_t from, uint64_t to) {
    if (to <= from) return {};
    std::vector<uint32_t> b(static_cast<size_t>((to + kBlock - 1) / kBlock - from / kBlock));
    std::iota(b.begin(), b.end(), static_cast<uint32_t>(from / kBlock));
    return b;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------

DownloadReason reason_of(disk::Trouble t) {
    switch (t) {
        case disk::Trouble::None: return DownloadReason::None;
        case disk::Trouble::NotThere:
        case disk::Trouble::DriveGone: return DownloadReason::DriveGone;
        case disk::Trouble::Full: return DownloadReason::Full;
        case disk::Trouble::NoRight: return DownloadReason::NoRight;
        case disk::Trouble::InUse: return DownloadReason::InUse;
        case disk::Trouble::Exists: return DownloadReason::Exists;
        case disk::Trouble::TooLarge: return DownloadReason::TooLarge;
        case disk::Trouble::Name: return DownloadReason::Name;
        default: return DownloadReason::System;
    }
}

Carrier::Carrier(const Wanted& of, size_t file, std::string path, std::string dir, https::Session& session, Throttle& throttle, std::function<void()> changed)
    : want_(of.files[file]), wants_{of.id, of.title, want_.name, want_.role, want_.urls, want_.from, want_.bytes, want_.sha256, want_.git_id}, path_(std::move(path)), dir_(std::move(dir)),
      content_(want_.sha256.empty() ? want_.git_id : want_.sha256), repair_(of.repair), session_(session), throttle_(throttle), changed_(std::move(changed)) {}

// ---------------------------------------------------------------------------------------------------------------------
// From outside
// ---------------------------------------------------------------------------------------------------------------------

void Carrier::stop() {
    stop_ = true;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (fetch_) fetch_->stop();
    }
    news_.notify_all();
}

void Carrier::hold(bool on) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        held_ = on;
        if (fetch_) fetch_->hold(on);
    }
    news_.notify_all();
}

void Carrier::set_connections(int n) {
    const std::lock_guard<std::mutex> lock(mu_);
    connections_ = n;
    if (fetch_) fetch_->set_connections(n);
}

void Carrier::try_now() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (fetch_) fetch_->try_now();
}

Carrier::View Carrier::view() const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto now = Clock::now();
    View v;
    v.phase = phase_;
    v.kept = kept_;
    v.checked = checked_;
    if (phase_ == Phase::Checking) {
        const double took = Seconds(now - check_began_).count();
        if (took > 0.5 && checked_ > check_from_ + 0.01) v.check_left = took * (1.0 - checked_) / (checked_ - check_from_);
    }
    if (phase_ == Phase::Coming && fetch_) v.line = fetch_->state();
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Small things
// ---------------------------------------------------------------------------------------------------------------------

void Carrier::phase(Phase p) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (phase_ == p) return;
        phase_ = p;
        checked_ = check_from_ = 0.0;
        check_began_ = Clock::now();
    }
    if (changed_) changed_();
}

bool Carrier::go_on() {
    std::unique_lock<std::mutex> lock(mu_);
    news_.wait(lock, [&] { return stop_ || !held_; });
    return !stop_;
}

bool Carrier::progress(double share) {
    if (!go_on()) return false;
    const std::lock_guard<std::mutex> lock(mu_);
    checked_ = share;
    return true;
}

Carrier::Outcome Carrier::trouble(const disk::Error& e, uint64_t missing) const {
    const DownloadReason r = reason_of(e.trouble);
    const bool passes = r == DownloadReason::Full || r == DownloadReason::DriveGone || r == DownloadReason::InUse;
    Outcome o{passes ? Outcome::Waits : Outcome::Failed, r, r == DownloadReason::Exists && e.detail.find(path_) != 0 ? path_ : e.detail, 0, false};
    if (r == DownloadReason::Full) {
        disk::Drive d;
        disk::Error none;
        o.missing = disk::drive_of(path_, d, none) && missing > d.free ? missing - d.free : missing;
    }
    return o;
}

bool Carrier::digest(const disk::File& f, uint64_t bytes, std::string& sum, std::vector<uint32_t>* pieces, disk::Error& e) {
    Sha256 sha;
    std::optional<GitId> git;
    if (want_.sha256.empty()) git.emplace(bytes);
    uint32_t crc = 0;
    if (pieces) pieces->clear();
    const bool all = read_through(f, bytes, 0, [&](uint64_t at, const uint8_t* data, size_t n) {
        for (size_t k = 0; k < n; k += kBlock) {
            const size_t m = std::min<size_t>(kBlock, n - k);
            if (git) git->add(data + k, m);
            else sha.add(data + k, m);
            crc = crc32c(data + k, m, crc);
            if (pieces && ((at + k + m) % kPiece == 0 || at + k + m == bytes)) pieces->push_back(crc), crc = 0;
        }
        return progress(static_cast<double>(at + n) / static_cast<double>(bytes));
    }, e);
    if (all) sum = git ? git->hex() : sha.hex();
    return all;
}

void Carrier::remember(const std::vector<uint32_t>& pieces) {
    uint64_t bytes = 0, changed = 0;
    disk::Error e;
    if (!disk::file_info(path_, bytes, changed, e) || bytes != want_.bytes) return;
    known_.bytes = bytes;
    known_.pieces = pieces;
    known_.add(path_, changed);
    known_.save(dir_, content_);                              // when it cannot be written the file is read again the next time, no more
}

// ---------------------------------------------------------------------------------------------------------------------
// What is there already
// ---------------------------------------------------------------------------------------------------------------------

std::optional<Carrier::Outcome> Carrier::look() {
    uint64_t bytes = 0, changed = 0;
    disk::Error e;
    std::string sum;
    std::vector<uint32_t> pieces;
    if (disk::file_info(path_, bytes, changed, e)) {
        if (bytes == want_.bytes) {
            if (knows_ && want_.damaged.empty() && known_.holds(path_, changed)) return HalfFile::clear_away(path_, wants_), Outcome{};
            if (repair_ && !want_.damaged.empty()) return std::nullopt;                         // somebody has read it already
            phase(Phase::Checking);
            disk::File f;
            if (!f.open(path_, disk::File::Mode::Read, e) || !digest(f, bytes, sum, &pieces, e)) {
                if (stop_) return stopped();
                if (!repair_ && !want_.replace) return trouble(e);
            } else if (sum == content_) {
                f.close();
                remember(pieces);
                HalfFile::clear_away(path_, wants_);
                return Outcome{};
            }
        }
        if (!repair_ && !want_.replace) return Outcome{Outcome::Failed, DownloadReason::Exists, path_, 0, false};
    } else if (e.trouble == disk::Trouble::Exists || e.trouble == disk::Trouble::NoRight) {
        return trouble(e);
    }
    return std::nullopt;
}

std::optional<Carrier::Outcome> Carrier::copy(const std::string& from, HalfFile& half) {
    uint64_t bytes = 0, changed = 0;
    disk::Error e, own;
    disk::File f;
    if (!disk::file_info(from, bytes, changed, e) || !f.open(from, disk::File::Mode::Read, e)) return std::nullopt;             // then all of it comes over the line
    phase(Phase::Checking);
    const uint64_t whole = bytes >= want_.bytes ? want_.bytes : bytes / kBlock * kBlock;       // of a file that is too short, as far as it goes
    const disk::Pages block = disk::pages(kBlock);
    std::vector<uint64_t> gaps;
    auto kept = Clock::now();
    if (!block) return Outcome{Outcome::Failed, DownloadReason::System, "no memory", 0, false};
    const bool all = half.written() >= whole || read_through(f, whole, half.written(), [&](uint64_t at, const uint8_t* data, size_t n) {
        for (size_t k = 0; k < n; k += kBlock) {
            const size_t m = std::min<size_t>(kBlock, n - k);
            std::memcpy(block.get(), data + k, m);
            if (!half.add(block.get(), m, own)) return false;
        }
        if (Clock::now() - kept > std::chrono::seconds(1)) {
            if (!half.keep(own)) return false;
            kept = Clock::now();
        }
        return progress(static_cast<double>(at + n) / static_cast<double>(want_.bytes));
    }, e, &gaps);
    if (stop_) {
        half.keep(own);
        return stopped();
    }
    if (own) return trouble(own);
    if (!all && e.trouble == disk::Trouble::DriveGone) return trouble(e);
    if (!half.keep(own)) return trouble(own);
    for (const uint64_t b : gaps) gaps_.push_back(static_cast<uint32_t>(b));
    for (const auto& [at, n] : want_.damaged)
        for (const uint32_t b : blocks_of(std::min(at, want_.bytes), std::min(at + n, want_.bytes))) gaps_.push_back(b);
    return std::nullopt;
}

// ---------------------------------------------------------------------------------------------------------------------
// Over the line
// ---------------------------------------------------------------------------------------------------------------------

// `e`: what `take` has run into when it said no.
std::optional<Carrier::Outcome> Carrier::fetch(HalfFile& half, std::vector<uint32_t> blocks, const std::function<bool(uint32_t, uint8_t*, size_t)>& take, const std::function<void()>& idle, const disk::Error& e) {
    std::vector<std::string> urls;
    if (!half.address().empty()) urls.push_back(half.address());
    urls.insert(urls.end(), want_.urls.begin(), want_.urls.end());
    disk::Error none;
    Fetch::Receiver to;
    to.take = take;
    to.idle = idle;
    to.address = [&](const std::string& url) { half.set_address(url, none); };
    to.changed = changed_;
    Fetch f(session_, throttle_, {urls, want_.from, want_.bytes, want_.sha256, want_.git_id}, to);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        fetch_ = &f;
        f.set_connections(connections_);
        f.hold(held_);
        if (stop_) f.stop();
    }
    phase(Phase::Coming);
    const Fetch::End end = f.run(std::move(blocks));
    {
        const std::lock_guard<std::mutex> lock(mu_);
        fetch_ = nullptr;
    }
    other_etag_ = other_etag_ || f.other_etag();
    switch (end) {
        case Fetch::End::Complete: return std::nullopt;
        case Fetch::End::Stopped: return stopped();
        case Fetch::End::NotTaken: return trouble(e, want_.bytes - half.written());
        default: return Outcome{Outcome::Failed, f.failure(), f.detail(), 0, false};
    }
}

std::optional<Carrier::Outcome> Carrier::come(HalfFile& half) {
    disk::Error e;
    const disk::Pages memory = disk::pages(HalfFile::kReadAtOnce);
    auto kept = Clock::now();
    Clock::duration took{};                                   // the last time: a drive with a disk that turns is not asked for it more than once a second
    const auto keep = [&](bool now) {
        const auto began = Clock::now();
        const bool much = half.written() - half.kept() >= 2 * kPiece && took < std::chrono::milliseconds(10);
        if (!now && !much && began - kept < std::chrono::seconds(1)) return true;
        if (!half.keep(e)) return false;
        kept = Clock::now();
        took = kept - began;
        const std::lock_guard<std::mutex> lock(mu_);
        kept_ = half.kept();
        return true;
    };
    bool sound = true;
    auto end = fetch(half, blocks_of(half.written(), want_.bytes), [&](uint32_t, uint8_t* data, size_t n) { return half.add(data, n, e) && keep(false); },
                     [&] {
                         bool held = false;
                         {
                             const std::lock_guard<std::mutex> lock(mu_);
                             held = held_;
                         }
                         if (!sound || !(sound = keep(held)) || held) return;                   // whoever has the right of way finds the drive at rest
                         // While nothing is to be written, what was written is read back: so the end of the file need not wait for it
                         if (!memory || (compared_ + 1) * kPiece > half.kept() || compared_ >= half.pieces()) return;
                         bool good = false;
                         disk::Error cannot;
                         if (!half.compare(compared_, memory.get(), good, cannot) || !good) bad_.push_back(static_cast<uint32_t>(compared_));
                         ++compared_;
                     }, e);
    disk::Error late;
    const bool kept_all = half.keep(late);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        kept_ = half.kept();
    }
    if (end) return end;
    if (!kept_all) return trouble(late, want_.bytes - half.kept());
    return std::nullopt;
}

std::optional<Carrier::Outcome> Carrier::compare(HalfFile& half) {
    phase(Phase::Checking);
    const disk::Pages memory = disk::pages(HalfFile::kReadAtOnce);
    if (!memory) return Outcome{Outcome::Failed, DownloadReason::System, "no memory", 0, false};
    for (const size_t from = compared_; compared_ < half.pieces(); ++compared_) {
        if (!progress(static_cast<double>(compared_ - from) / static_cast<double>(half.pieces() - from))) return stopped();
        bool good = false;
        disk::Error e;
        if (!half.compare(compared_, memory.get(), good, e)) {
            if (e.trouble == disk::Trouble::DriveGone) return trouble(e);
            good = false;
        }
        if (!good) bad_.push_back(static_cast<uint32_t>(compared_));
    }
    return std::nullopt;
}

// Blocks come a second time, are read back, and their pieces get new checksums.
std::optional<Carrier::Outcome> Carrier::patch(HalfFile& half, const std::vector<uint32_t>& blocks) {
    disk::Error e;
    std::map<uint32_t, uint32_t> fresh;
    if (auto end = fetch(half, blocks, [&](uint32_t block, uint8_t* data, size_t n) {
            fresh[block] = crc32c(data, n);
            return half.patch(block * kBlock, data, n, e);
        }, [] {}, e)) return end;
    if (!half.flush(e)) return trouble(e);
    phase(Phase::Checking);
    const disk::Pages memory = disk::pages(kBlock);
    if (!memory) return Outcome{Outcome::Failed, DownloadReason::System, "no memory", 0, false};
    constexpr uint32_t each = static_cast<uint32_t>(kPiece / kBlock);
    std::set<uint32_t> pieces;
    for (const uint32_t b : blocks) pieces.insert(b / each);
    size_t done = 0;
    for (const uint32_t p : pieces) {
        if (!progress(static_cast<double>(done++) / static_cast<double>(pieces.size()))) return stopped();
        uint32_t crc = 0;
        bool good = true;
        for (uint32_t b = p * each; b < (p + 1) * each && b * kBlock < want_.bytes; ++b) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kBlock, want_.bytes - b * kBlock));
            size_t got = 0;
            if (!half.read(b * kBlock, memory.get(), (n + disk::kPage - 1) / disk::kPage * disk::kPage, got, e) || got < n) {
                if (e.trouble == disk::Trouble::DriveGone) return trouble(e);
                good = false;
                break;
            }
            crc = crc32c(memory.get(), n, crc);
            const auto it = fresh.find(b);
            good = good && (it == fresh.end() || it->second == crc32c(memory.get(), n));
        }
        if (good) half.set_sum(p, crc);
        else bad_.push_back(p);
    }
    return std::nullopt;
}

std::vector<uint32_t> Carrier::where(HalfFile& half) {
    std::set<uint32_t> blocks(gaps_.begin(), gaps_.end());
    gaps_.clear();
    if (knows_)
        for (size_t i = 0; i < half.pieces(); ++i)
            if (half.sum(i) != known_.pieces[i])
                for (const uint32_t b : blocks_of(i * kPiece, i * kPiece + half.piece_bytes(i))) blocks.insert(b);
    if (blocks.empty() && !want_.sha256.empty()) {
        if (const auto inside = damaged_blocks(half.file(), want_.bytes, [&](double share) { return progress(share); })) blocks.insert(inside->begin(), inside->end());
    }
    return {blocks.begin(), blocks.end()};
}

// ---------------------------------------------------------------------------------------------------------------------

Carrier::Outcome Carrier::run() {
    knows_ = known_.load(dir_, content_) && known_.bytes == want_.bytes;
    if (auto end = look()) return *end;
    if (stop_) return stopped();
    disk::Error e;
    if (!disk::make_folder(disk::parent(path_), e)) return trouble(e);
    HalfFile half;
    if (!half.open(path_, wants_, e)) return trouble(e, want_.bytes);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        kept_ = half.kept();
    }
    if (!half.right()) {
        if (repair_)
            if (auto end = copy(path_, half)) return *end;
        std::string wrong;
        bool patched = false;
        for (int round = 0;; ++round) {
            if (half.written() < want_.bytes)
                if (auto end = come(half)) {
                    if (!half.written() && end->end != Outcome::Stopped) half.close(), HalfFile::discard(path_, e);                                  // not a byte has come: nothing of it stays
                    return *end;
                }
            if (auto end = compare(half)) return *end;
            if (!bad_.empty()) {                              // the drive does not give back what was written
                if (round >= kMostRounds) return {Outcome::Failed, DownloadReason::Damaged, std::to_string(bad_.size()) + " parts of the file did not read back from the drive as they were written", 0, false};
                std::vector<uint32_t> blocks;
                for (const uint32_t p : bad_)
                    for (const uint32_t b : blocks_of(p * kPiece, p * kPiece + half.piece_bytes(p))) blocks.push_back(b);
                bad_.clear();
                if (auto end = patch(half, blocks)) return *end;
                patched = true;
                continue;
            }
            std::string sum = half.digest();
            if (patched && !digest(half.file(), want_.bytes, sum, nullptr, e)) return stop_ ? stopped() : trouble(e);
            if (sum == content_) {
                half.set_digest(sum);
                break;
            }
            if (other_etag_) return {Outcome::Failed, DownloadReason::Changed, "the file on the server changed while it was being fetched", 0, false};
            if (sum == wrong) return {Outcome::Failed, DownloadReason::DamagedThere, "the same wrong checksum twice: " + sum, 0, false};
            if (round >= kMostRounds) return {Outcome::Failed, DownloadReason::Damaged, "checksum " + sum + " instead of " + content_, 0, false};
            wrong = sum;
            const std::vector<uint32_t> blocks = where(half);
            if (stop_) return stopped();
            if (blocks.empty() || blocks.size() * kBlock > want_.bytes / 2) {
                if (!half.begin_again(e)) return trouble(e);  // nobody knows where, or it is most of it
                compared_ = 0;
                patched = false;
                const std::lock_guard<std::mutex> lock(mu_);
                kept_ = 0;
            } else {
                if (auto end = patch(half, blocks)) return *end;
                patched = true;
            }
        }
        if (!half.set_right(e)) return trouble(e);
    }
    std::vector<uint32_t> pieces;
    for (size_t i = 0; i < half.pieces(); ++i) pieces.push_back(half.sum(i));
    if (!half.name_it(want_.replace || repair_, e)) return trouble(e);
    remember(pieces);
    Outcome done;
    done.fetched = true;
    return done;
}

}  // namespace bfuzed
