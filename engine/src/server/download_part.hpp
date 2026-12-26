#pragma once
// The half file of a download: `<name>.part`, at its full size as soon as its first bytes are there and written from its first byte to its last, and `<name>.part.record`, which tells how far it has come.
//
// The record is a text. Each line ends with a checksum of its own, so a line that a power cut has cut off is seen and left out. The first one says what is wanted, as JSON; then, as things happen:
//   piece 17 1c2d3e4f              the checksum (CRC32C) of the 18th piece of 16 MB
//   at 301989888 <64> 1c2d3e4f     so much is on the drive: with the state of the SHA-256, and the checksum of the piece under way
//   all <64 or 40>                 all of it is on the drive: the checksum of what came in
//   address <url>                  where this very version is
//   right                          all of it was read back and compared: only the name is missing
// A line about data is written when that data is on the drive.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "platform/disk.hpp"
#include "server/download_sum.hpp"

namespace bfuzed {
inline constexpr uint64_t kBlock = 256ull << 10;              // what is written at once, and the least that a connection asks for
inline constexpr uint64_t kPiece = 64 * kBlock;               // 16 MB: what has a checksum in the record, and comes again when it is damaged

class HalfFile {
public:
    struct Wants {                                            // what the first line of the record says
        std::string id, title;                                // of the download
        std::string name, role;
        std::vector<std::string> urls;
        uint64_t from = 0, bytes = 0;
        std::string sha256, git_id;
    };

    static std::string part_of(const std::string& path) { return path + ".part"; }
    static std::string record_of(const std::string& path) { return path + ".part.record"; }
    static bool read_wants(const std::string& path, Wants& w, uint64_t& written);              // of a half file that is there
    // How much of `w` is there already, as a half file or complete behind it (`right`: it is complete, its name was missing). Nothing is opened for writing.
    static uint64_t have(const std::string& path, const Wants& w);

    // Goes on with the half file of `path`, or begins it (disk::Trouble::Full when there is no room for it; it is taken with the first bytes, so whoever gets none holds nothing). One of another content gives way.
    bool open(const std::string& path, const Wants& w, disk::Error& e);
    void close() { file_.close(); }
    bool begin_again(disk::Error& e);                         // from the first byte

    uint64_t bytes() const { return wants_.bytes; }
    uint64_t written() const { return written_; }
    uint64_t kept() const { return kept_; }                   // of it the record knows, so it is still there after a power cut
    // The next bytes: a whole block, or the last one. `block` has room up to the next full page: what is behind the end is filled with zeros.
    bool add(uint8_t* block, size_t n, disk::Error& e);
    bool keep(disk::Error& e);                                // puts all of it on the drive and into the record
    const std::string& address() const { return address_; }
    bool set_address(const std::string& url, disk::Error& e);

    // ---- when all of it is written ----
    size_t pieces() const { return static_cast<size_t>((wants_.bytes + kPiece - 1) / kPiece); }
    uint64_t piece_bytes(size_t i) const { return i + 1 < pieces() ? kPiece : wants_.bytes - i * kPiece; }
    uint32_t sum(size_t i) const { return sums_[i]; }
    // Reads a piece from the drive, `memory` holds kReadAtOnce. False: it cannot be read; else `good` says whether it is what came in.
    static constexpr size_t kReadAtOnce = 16 * kBlock;
    bool compare(size_t i, uint8_t* memory, bool& good, disk::Error& e) const;
    bool read(uint64_t at, uint8_t* memory, size_t n, size_t& got, disk::Error& e) const { return file_.read(at, memory, n, got, e); }
    // Writes a block a second time. Its piece gets a new checksum with sum_again() when all its blocks are there.
    bool patch(uint64_t at, uint8_t* block, size_t n, disk::Error& e);
    void set_sum(size_t i, uint32_t crc) { sums_[i] = crc; }
    bool flush(disk::Error& e) { return file_.flush(e); }

    const disk::File& file() const { return file_; }
    const std::string& digest() const { return digest_; }     // SHA-256 (or Git's number) of what came in
    void set_digest(std::string d) { digest_ = std::move(d); }
    bool right() const { return right_; }
    bool set_right(disk::Error& e);
    // Closes it and gives it its name. The record goes. disk::Trouble::Exists: there is a file of that name; InUse: it is to be replaced, and a program holds it.
    bool name_it(bool replace, disk::Error& e);
    static bool discard(const std::string& path, disk::Error& e);
    static void clear_away(const std::string& path, const Wants& w);                           // the file is there and right: what is left of its download goes

private:
    bool begin(disk::Error& e);
    bool rewrite_record(disk::Error& e);                      // short, without what no longer matters
    std::string first_line() const;

    std::string path_;
    Wants wants_;
    disk::File file_;
    uint64_t written_ = 0, kept_ = 0;
    std::vector<uint32_t> sums_;                              // of the pieces that are complete
    size_t sums_kept_ = 0;
    uint32_t running_ = 0;                                    // of the piece under way
    Sha256 sha_;
    std::optional<GitId> git_;
    std::string digest_, address_;
    bool right_ = false;
    bool sized_ = false;                                      // the file has its full size, and with it its room on the drive
};

}  // namespace bfuzed
