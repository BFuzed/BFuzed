#include "util/zip_reader.hpp"

#include <cstring>

#include "util/checksums.hpp"

namespace bz::zip {
namespace {
// ---------------------------------------------------------------------------------------------------------------------
// Little-endian field access (every multi-byte field of a zip archive is little-endian)
// ---------------------------------------------------------------------------------------------------------------------
uint16_t le16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
           static_cast<uint32_t>(p[3]) << 24;
}
uint64_t le64(const uint8_t* p) { return static_cast<uint64_t>(le32(p)) | static_cast<uint64_t>(le32(p + 4)) << 32; }

constexpr uint32_t kSigLocal = 0x04034b50;
constexpr uint32_t kSigCentral = 0x02014b50;
constexpr uint32_t kSigEnd = 0x06054b50;
constexpr uint32_t kSigEnd64 = 0x06064b50;
constexpr uint32_t kSigLocator64 = 0x07064b50;

constexpr size_t kLocalFixed = 30;
constexpr size_t kCentralFixed = 46;
constexpr size_t kEndFixed = 22;

// ---------------------------------------------------------------------------------------------------------------------
// DEFLATE (RFC 1951)
// ---------------------------------------------------------------------------------------------------------------------

// Bits are taken from the least significant end of a 64-bit window that is refilled a byte at a time.
class BitSource {
public:
    BitSource(const uint8_t* p, size_t n) : p_(p), n_(n) {}

    void refill() {
        while (count_ <= 56 && pos_ < n_) {
            window_ |= static_cast<uint64_t>(p_[pos_++]) << count_;
            count_ += 8;
        }
    }
    unsigned count() const { return count_; }
    uint64_t peek() const { return window_; }
    void drop(unsigned k) {
        window_ >>= k;
        count_ -= k;
    }
    // Takes k <= 32 bits; false when the input does not hold them.
    bool take(unsigned k, uint32_t& v) {
        if (count_ < k) {
            refill();
            if (count_ < k) return false;
        }
        v = static_cast<uint32_t>(window_ & ((1ull << k) - 1));
        drop(k);
        return true;
    }
    void alignToByte() { drop(count_ & 7u); }
    // Bytes of the input not yet consumed, counting those already moved into the window.
    size_t consumedBytes() const { return pos_ - count_ / 8; }
    // Raw access for stored blocks, valid when the window is empty.
    const uint8_t* rawPtr() const { return p_ + pos_; }
    size_t rawLeft() const { return n_ - pos_; }
    void rawAdvance(size_t k) { pos_ += k; }

private:
    const uint8_t* p_;
    size_t n_;
    size_t pos_ = 0;
    uint64_t window_ = 0;
    unsigned count_ = 0;
};

// Canonical Huffman code: codes of one length are consecutive, shorter codes numerically first (RFC 1951 section 3.2.2).
// Codes up to kFastBits long are decoded by one table lookup on the next bits; longer ones by walking the lengths.
class Huffman {
public:
    static constexpr unsigned kFastBits = 10;
    static constexpr int kMaxSymbols = 288;

    // `lengths[i]` is the code length of symbol i (0 = unused). False when the lengths describe more codes than exist.
    bool build(const uint8_t* lengths, int n) {
        std::memset(count_, 0, sizeof count_);
        for (int i = 0; i < n; ++i) ++count_[lengths[i]];
        count_[0] = 0;
        int left = 1;
        for (int len = 1; len <= 15; ++len) {
            left = (left << 1) - count_[len];
            if (left < 0) return false;
        }
        uint16_t offset[17];
        offset[1] = 0;
        for (int len = 1; len < 16; ++len) offset[len + 1] = static_cast<uint16_t>(offset[len] + count_[len]);
        uint16_t next[16];
        std::memcpy(next, offset, sizeof next);
        for (int i = 0; i < n; ++i) {
            if (lengths[i] != 0) sorted_[next[lengths[i]]++] = static_cast<uint16_t>(i);
        }
        std::memset(fast_, 0, sizeof fast_);
        uint32_t code = 0;
        for (unsigned len = 1; len <= kFastBits; ++len) {
            for (int k = 0; k < count_[len]; ++k, ++code) {
                const uint16_t sym = sorted_[offset[len] + k];
                uint32_t rev = 0;
                for (unsigned b = 0; b < len; ++b) rev |= ((code >> b) & 1u) << (len - 1 - b);
                const uint16_t entry = static_cast<uint16_t>((len << 9) | sym);
                for (uint32_t idx = rev; idx < (1u << kFastBits); idx += (1u << len)) fast_[idx] = entry;
            }
            code <<= 1;
        }
        return true;
    }

    // Returns the symbol, -1 for a bit pattern that is no code, -2 when the input ends inside a code.
    int decode(BitSource& bits) const {
        if (bits.count() < 15) bits.refill();
        const uint64_t w = bits.peek();
        const uint16_t entry = fast_[w & ((1u << kFastBits) - 1)];
        if (entry != 0) {
            const unsigned len = entry >> 9;
            if (len > bits.count()) return -2;
            bits.drop(len);
            return entry & 511;
        }
        int code = 0, first = 0, index = 0;
        const unsigned avail = bits.count();
        for (unsigned len = 1; len <= 15; ++len) {
            if (len > avail) return -2;
            code |= static_cast<int>((w >> (len - 1)) & 1u);
            const int c = count_[len];
            if (code - first < c) {
                bits.drop(len);
                return sorted_[index + (code - first)];
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        return -1;
    }

private:
    uint16_t count_[16];
    uint16_t sorted_[kMaxSymbols];
    uint16_t fast_[1u << kFastBits];
};

const uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                               31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
const uint8_t kCodeLengthOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

struct FixedTables {
    Huffman lit, dist;
    FixedTables() {
        uint8_t l[288];
        for (int i = 0; i < 144; ++i) l[i] = 8;
        for (int i = 144; i < 256; ++i) l[i] = 9;
        for (int i = 256; i < 280; ++i) l[i] = 7;
        for (int i = 280; i < 288; ++i) l[i] = 8;
        lit.build(l, 288);
        uint8_t d[30];
        for (int i = 0; i < 30; ++i) d[i] = 5;
        dist.build(d, 30);
    }
};

const FixedTables& fixedTables() {
    static const FixedTables tables;
    return tables;
}

// The output window: `out` of exactly `size` bytes, filled from the front.
struct Sink {
    uint8_t* data;
    size_t size;
    size_t pos = 0;
};

// Reads the code length tables of a dynamic block (RFC 1951 section 3.2.7) and builds both codes.
bool readDynamicTables(BitSource& bits, Huffman& lit, Huffman& dist, std::string& err) {
    uint32_t hlit = 0, hdist = 0, hclen = 0;
    if (!bits.take(5, hlit) || !bits.take(5, hdist) || !bits.take(4, hclen)) {
        err = "deflate: input ends inside a block header";
        return false;
    }
    hlit += 257;
    hdist += 1;
    hclen += 4;
    if (hlit > 286 || hdist > 30) {
        err = "deflate: too many length or distance codes in a block header";
        return false;
    }
    uint8_t clens[19] = {};
    for (uint32_t i = 0; i < hclen; ++i) {
        uint32_t v = 0;
        if (!bits.take(3, v)) {
            err = "deflate: input ends inside a block header";
            return false;
        }
        clens[kCodeLengthOrder[i]] = static_cast<uint8_t>(v);
    }
    Huffman clCode;
    if (!clCode.build(clens, 19)) {
        err = "deflate: invalid code length code";
        return false;
    }
    uint8_t lens[286 + 30] = {};
    const uint32_t total = hlit + hdist;
    uint32_t i = 0;
    while (i < total) {
        const int sym = clCode.decode(bits);
        if (sym == -2) {
            err = "deflate: input ends inside a block header";
            return false;
        }
        if (sym < 0) {
            err = "deflate: invalid code length code";
            return false;
        }
        if (sym < 16) {
            lens[i++] = static_cast<uint8_t>(sym);
            continue;
        }
        uint32_t rep = 0, extra = 0;
        uint8_t value = 0;
        if (sym == 16) {
            if (i == 0) {
                err = "deflate: a length repeat with nothing to repeat";
                return false;
            }
            value = lens[i - 1];
            if (!bits.take(2, extra)) {
                err = "deflate: input ends inside a block header";
                return false;
            }
            rep = 3 + extra;
        } else if (sym == 17) {
            if (!bits.take(3, extra)) {
                err = "deflate: input ends inside a block header";
                return false;
            }
            rep = 3 + extra;
        } else {
            if (!bits.take(7, extra)) {
                err = "deflate: input ends inside a block header";
                return false;
            }
            rep = 11 + extra;
        }
        if (i + rep > total) {
            err = "deflate: code length repeat runs past the table";
            return false;
        }
        while (rep-- > 0) lens[i++] = value;
    }
    if (lens[256] == 0) {
        err = "deflate: block without an end-of-block code";
        return false;
    }
    if (!lit.build(lens, static_cast<int>(hlit)) || !dist.build(lens + hlit, static_cast<int>(hdist))) {
        err = "deflate: over-subscribed Huffman code";
        return false;
    }
    return true;
}

// Decodes the symbols of one Huffman-coded block up to its end-of-block code.
bool inflateBlock(BitSource& bits, const Huffman& lit, const Huffman& dist, Sink& out, std::string& err) {
    for (;;) {
        const int sym = lit.decode(bits);
        if (sym == -2) {
            err = "deflate: input ends before the end of the stream";
            return false;
        }
        if (sym < 0) {
            err = "deflate: invalid Huffman code";
            return false;
        }
        if (sym < 256) {
            if (out.pos >= out.size) {
                err = "deflate: the data is longer than the declared size";
                return false;
            }
            out.data[out.pos++] = static_cast<uint8_t>(sym);
            continue;
        }
        if (sym == 256) return true;
        const int li = sym - 257;
        if (li >= 29) {
            err = "deflate: invalid length code";
            return false;
        }
        uint32_t extra = 0;
        if (!bits.take(kLenExtra[li], extra)) {
            err = "deflate: input ends before the end of the stream";
            return false;
        }
        const size_t length = kLenBase[li] + extra;
        const int ds = dist.decode(bits);
        if (ds == -2) {
            err = "deflate: input ends before the end of the stream";
            return false;
        }
        if (ds < 0 || ds >= 30) {
            err = "deflate: invalid distance code";
            return false;
        }
        if (!bits.take(kDistExtra[ds], extra)) {
            err = "deflate: input ends before the end of the stream";
            return false;
        }
        const size_t distance = kDistBase[ds] + extra;
        if (distance > out.pos) {
            err = "deflate: a distance reaches before the start of the data";
            return false;
        }
        if (length > out.size - out.pos) {
            err = "deflate: the data is longer than the declared size";
            return false;
        }
        uint8_t* dst = out.data + out.pos;
        const uint8_t* src = dst - distance;
        if (distance >= length) {
            std::memcpy(dst, src, length);
        } else {
            for (size_t k = 0; k < length; ++k) dst[k] = src[k];  // the copy overlaps itself: repeat the last `distance` bytes
        }
        out.pos += length;
    }
}

bool inflateStoredBlock(BitSource& bits, Sink& out, std::string& err) {
    bits.alignToByte();
    uint32_t len = 0, nlen = 0;
    if (!bits.take(16, len) || !bits.take(16, nlen)) {
        err = "deflate: input ends inside a stored block header";
        return false;
    }
    if ((len ^ 0xFFFFu) != nlen) {
        err = "deflate: stored block length check failed";
        return false;
    }
    if (len > out.size - out.pos) {
        err = "deflate: the data is longer than the declared size";
        return false;
    }
    size_t left = len;
    while (left > 0 && bits.count() >= 8) {  // bytes already moved into the bit window come first
        uint32_t b = 0;
        bits.take(8, b);
        out.data[out.pos++] = static_cast<uint8_t>(b);
        --left;
    }
    if (left > 0) {
        if (bits.rawLeft() < left) {
            err = "deflate: input ends inside a stored block";
            return false;
        }
        std::memcpy(out.data + out.pos, bits.rawPtr(), left);
        out.pos += left;
        bits.rawAdvance(left);
    }
    return true;
}

}  // namespace

bool inflate(const uint8_t* src, size_t n, size_t outSize, std::vector<uint8_t>& out, std::string& err, size_t* used) {
    out.assign(outSize, 0);
    BitSource bits(src, n);
    Sink sink{out.data(), outSize};
    uint32_t last = 0;
    do {
        uint32_t type = 0;
        if (!bits.take(1, last) || !bits.take(2, type)) {
            err = "deflate: input ends before the final block";
            out.clear();
            return false;
        }
        bool ok = false;
        if (type == 0) {
            ok = inflateStoredBlock(bits, sink, err);
        } else if (type == 1) {
            ok = inflateBlock(bits, fixedTables().lit, fixedTables().dist, sink, err);
        } else if (type == 2) {
            Huffman lit, dist;
            ok = readDynamicTables(bits, lit, dist, err) && inflateBlock(bits, lit, dist, sink, err);
        } else {
            err = "deflate: invalid block type";
        }
        if (!ok) {
            out.clear();
            return false;
        }
    } while (last == 0);
    if (sink.pos != outSize) {
        err = "deflate: the data is shorter than the declared size";
        out.clear();
        return false;
    }
    if (used != nullptr) *used = bits.consumedBytes();
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Archive structure
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct EndInfo {
    uint64_t entries = 0;
    uint64_t cdSize = 0;
    uint64_t cdOffset = 0;
    uint64_t cdEnd = 0;  // where the central directory has to end if nothing else sits between it and the end record
};

// Locates the end of central directory record (the last 22 bytes unless a comment follows) and, for zip64, its zip64 twin.
bool findEnd(const uint8_t* data, size_t n, EndInfo& info, std::string& err) {
    if (n < kEndFixed) {
        err = "not a zip archive: the file is too small";
        return false;
    }
    const size_t lowest = n - kEndFixed > 65535 ? n - kEndFixed - 65535 : 0;
    size_t pos = n - kEndFixed + 1;
    bool found = false;
    while (pos > lowest) {
        --pos;
        if (le32(data + pos) == kSigEnd && pos + kEndFixed + le16(data + pos + 20) <= n) {
            found = true;
            break;
        }
    }
    if (!found) {
        err = "not a zip archive: no end of central directory record";
        return false;
    }
    const uint8_t* e = data + pos;
    const uint16_t disk = le16(e + 4), cdDisk = le16(e + 6);
    uint64_t entries = le16(e + 10), cdSize = le32(e + 12), cdOffset = le32(e + 16);
    info.cdEnd = pos;
    const bool needs64 = le16(e + 10) == 0xFFFF || le32(e + 12) == 0xFFFFFFFFu || le32(e + 16) == 0xFFFFFFFFu;
    if (needs64 && pos >= 20 && le32(data + pos - 20) == kSigLocator64) {
        uint64_t recPos = le64(data + pos - 12);
        if (recPos > n || n - recPos < 56 || le32(data + recPos) != kSigEnd64) {
            recPos = pos >= 20 + 56 ? pos - 20 - 56 : n;  // the record sits directly before its locator when nothing is between
        }
        if (recPos > n || n - recPos < 56 || le32(data + recPos) != kSigEnd64) {
            err = "zip64 end of central directory record is damaged";
            return false;
        }
        const uint8_t* r = data + recPos;
        if (le32(r + 16) != 0 || le32(r + 20) != 0) {
            err = "multi-disk zip archives are not supported";
            return false;
        }
        entries = le64(r + 32);
        cdSize = le64(r + 40);
        cdOffset = le64(r + 48);
        info.cdEnd = recPos;
    } else if (disk != 0 || cdDisk != 0) {
        err = "multi-disk zip archives are not supported";
        return false;
    }
    info.entries = entries;
    info.cdSize = cdSize;
    info.cdOffset = cdOffset;
    return true;
}

}  // namespace

bool open(Archive& archive, const uint8_t* data, size_t n, std::string& err) {
    archive = Archive{};
    EndInfo end;
    if (data == nullptr || !findEnd(data, n, end, err)) {
        if (data == nullptr) err = "not a zip archive: no data";
        return false;
    }
    if (end.entries > kMaxEntries) {
        err = "zip archive has too many entries (" + std::to_string(end.entries) + ")";
        return false;
    }
    if (end.cdSize > n || end.cdEnd < end.cdSize) {
        err = "zip central directory is out of range";
        return false;
    }
    // Normally the directory starts where the end record says. When the archive has bytes in front of it (a self-extracting
    // stub, a signed wrapper) every stored offset is relative to the start of the zip data, which is `shift` bytes in.
    uint64_t shift = 0;
    const auto signatureAt = [&](uint64_t off) { return off <= n && n - off >= 4 && le32(data + off) == kSigCentral; };
    if (end.entries > 0 && !(end.cdOffset <= n && signatureAt(end.cdOffset))) {
        const uint64_t start = end.cdEnd - end.cdSize;
        if (end.cdOffset <= start && signatureAt(start)) {
            shift = start - end.cdOffset;
        } else {
            err = "zip central directory is damaged";
            return false;
        }
    }
    const uint64_t cdStart = end.cdOffset + shift;
    if (cdStart > n || end.cdSize > n - cdStart) {
        err = "zip central directory is out of range";
        return false;
    }
    archive.data = data;
    archive.size = n;
    archive.entries.reserve(static_cast<size_t>(end.entries));
    const uint8_t* p = data + cdStart;
    size_t left = static_cast<size_t>(end.cdSize);
    for (uint64_t i = 0; i < end.entries; ++i) {
        if (left < kCentralFixed || le32(p) != kSigCentral) {
            err = "zip central directory entry " + std::to_string(i) + " is damaged";
            archive = Archive{};
            return false;
        }
        const size_t nameLen = le16(p + 28), extraLen = le16(p + 30), commentLen = le16(p + 32);
        const size_t total = kCentralFixed + nameLen + extraLen + commentLen;
        if (total > left) {
            err = "zip central directory entry " + std::to_string(i) + " runs past the directory";
            archive = Archive{};
            return false;
        }
        Entry e;
        e.flags = le16(p + 8);
        e.method = le16(p + 10);
        e.crc = le32(p + 16);
        e.packedSize = le32(p + 20);
        e.size = le32(p + 24);
        e.localOffset = le32(p + 42);
        e.name.assign(reinterpret_cast<const char*>(p + kCentralFixed), nameLen);
        e.directory = !e.name.empty() && e.name.back() == '/';
        // zip64: a field stored as all ones lives in the extra field with id 1, in the order size, packed size, offset.
        const bool bigSize = e.size == 0xFFFFFFFFu, bigPacked = e.packedSize == 0xFFFFFFFFu, bigOffset = e.localOffset == 0xFFFFFFFFu;
        if (bigSize || bigPacked || bigOffset) {
            const uint8_t* x = p + kCentralFixed + nameLen;
            size_t xl = extraLen;
            bool got = false;
            while (xl >= 4) {
                const uint16_t id = le16(x);
                const size_t sz = le16(x + 2);
                if (sz + 4 > xl) break;
                if (id == 1) {
                    const uint8_t* f = x + 4;
                    size_t fl = sz;
                    got = true;
                    const auto next = [&](uint64_t& dst) {
                        if (fl < 8) return false;
                        dst = le64(f);
                        f += 8;
                        fl -= 8;
                        return true;
                    };
                    if ((bigSize && !next(e.size)) || (bigPacked && !next(e.packedSize)) || (bigOffset && !next(e.localOffset))) got = false;
                    break;
                }
                x += 4 + sz;
                xl -= 4 + sz;
            }
            if (!got) {
                err = "zip64 extra field of entry " + std::to_string(i) + " is missing or damaged";
                archive = Archive{};
                return false;
            }
        }
        if (!e.directory && (e.localOffset > n || shift > n - e.localOffset || n - (e.localOffset + shift) < kLocalFixed)) {
            err = "zip entry '" + e.name + "' starts outside the archive";
            archive = Archive{};
            return false;
        }
        e.localOffset += shift;
        archive.index[e.name] = archive.entries.size();  // a repeated name: the last entry wins
        archive.entries.push_back(std::move(e));
        p += total;
        left -= total;
    }
    return true;
}

bool read(const Archive& archive, std::string_view name, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    const auto it = archive.index.find(std::string(name));
    if (it == archive.index.end()) {
        err = "zip entry '" + std::string(name) + "' not found";
        return false;
    }
    const Entry& e = archive.entries[it->second];
    const std::string who = "zip entry '" + e.name + "': ";
    if (e.directory) return true;
    if ((e.flags & 0x0041u) != 0) {
        err = who + "encrypted entries are not supported";
        return false;
    }
    if (e.method != 0 && e.method != 8) {
        err = who + "unsupported compression method " + std::to_string(e.method);
        return false;
    }
    if (e.size > archive.maxEntryBytes) {
        err = who + "unpacked size " + std::to_string(e.size) + " exceeds the limit of " + std::to_string(archive.maxEntryBytes) + " bytes";
        return false;
    }
    if (e.method == 8 && e.size > 1100 && e.packedSize < (e.size - 1100) / 1100) {
        err = who + "declared size " + std::to_string(e.size) + " is impossible for " + std::to_string(e.packedSize) + " packed bytes";
        return false;
    }
    const uint8_t* lh = archive.data + e.localOffset;
    if (archive.size - e.localOffset < kLocalFixed || le32(lh) != kSigLocal) {
        err = who + "local header is damaged";
        return false;
    }
    const uint64_t dataStart = e.localOffset + kLocalFixed + le16(lh + 26) + le16(lh + 28);
    if (dataStart > archive.size || e.packedSize > archive.size - dataStart) {
        err = who + "data runs past the end of the archive";
        return false;
    }
    const uint8_t* src = archive.data + dataStart;
    if (e.method == 0) {
        if (e.packedSize != e.size) {
            err = who + "stored entry with different packed and unpacked sizes";
            return false;
        }
        out.assign(src, src + e.size);
    } else {
        std::string inner;
        if (!inflate(src, static_cast<size_t>(e.packedSize), static_cast<size_t>(e.size), out, inner, nullptr)) {
            err = who + inner;
            out.clear();
            return false;
        }
    }
    if (checksum::crc32(out.data(), out.size()) != e.crc) {
        err = who + "CRC-32 mismatch";
        out.clear();
        return false;
    }
    return true;
}

std::vector<std::string> names(const Archive& archive) {
    std::vector<std::string> r;
    r.reserve(archive.entries.size());
    for (const Entry& e : archive.entries) r.push_back(e.name);
    return r;
}

bool size(const Archive& archive, std::string_view name, uint64_t& uncompressedSize, std::string& err) {
    const auto it = archive.index.find(std::string(name));
    if (it == archive.index.end()) {
        err = "zip entry '" + std::string(name) + "' not found";
        return false;
    }
    uncompressedSize = archive.entries[it->second].size;
    return true;
}

}  // namespace bz::zip
