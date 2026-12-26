#pragma once
// The checksums of a download (server/downloads.hpp) as its bytes pass by.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace bfuzed {
// SHA-256 that can stop at any multiple of 64 bytes and go on in another run of the program: its state goes into the record of the half file.
class Sha256 {
public:
    Sha256();
    void add(const void* data, size_t n);
    std::string hex() const;                                  // of everything so far; more may follow
    uint64_t bytes() const { return bytes_; }

    std::string state() const;                                // 64 digits; only when bytes() is a multiple of 64
    bool go_on(std::string_view state, uint64_t bytes);       // false: this is no state

private:
    uint32_t h_[8];
    uint64_t bytes_ = 0;
    uint8_t rest_[64] = {};                                   // bytes_ % 64 of them
};

// The two ways to take whole blocks of 64 bytes into the eight values of a SHA-256: with the instructions that most processors have for it, and without them (a fifth of the speed). Sha256 chooses.
namespace sha256_blocks {
bool has_instructions();
void fast(uint32_t h[8], const uint8_t* p, size_t n);         // only with them
void plain(uint32_t h[8], const uint8_t* p, size_t n);
}  // namespace sha256_blocks

// The number that Git gives a file, which the hub tells for small texts instead of a SHA-256: SHA-1 over "blob <bytes>\0" and the file.
class GitId {
public:
    explicit GitId(uint64_t bytes);
    void add(const void* data, size_t n);
    std::string hex() const;

private:
    void block(const uint8_t* p);
    uint32_t h_[5];
    uint64_t bytes_ = 0;
    uint8_t rest_[64] = {};
};

std::string to_hex(const uint8_t* p, size_t n);
bool from_hex(std::string_view hex, uint8_t* p, size_t n);    // exactly 2 n digits

}  // namespace bfuzed
