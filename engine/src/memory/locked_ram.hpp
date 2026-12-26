#pragma once
// RAM that the card reads, for what a start fills itself.
//
// cudaHostAlloc() fills what it gives with zeros, on one thread: 70 ms for each GB, in which nothing else happens. Memory that is filled first, by the threads that read the file, and locked then costs a tenth
// of that. So: take(), fill, lock(); before lock() no card may use it. And nobody writes there while memory is being locked: Windows reads the first byte of every page then and writes it back, and what another
// thread has put there in between is lost.
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace bfuzed {
// The system gives out every page of it now, to several threads at once. For memory that has to be locked before it is filled: while the driver makes the system give it out itself, page by page, nobody else gets a
// word to the card. The bytes stay as they are.
void touch_pages(void* at, size_t bytes);

class LockedRam {
public:
    LockedRam() = default;
    LockedRam(LockedRam&& o) noexcept : at_(std::exchange(o.at_, nullptr)), card_(std::exchange(o.card_, nullptr)), bytes_(std::exchange(o.bytes_, 0)) {}
    LockedRam& operator=(LockedRam&& o) noexcept {
        std::swap(at_, o.at_), std::swap(card_, o.card_), std::swap(bytes_, o.bytes_);
        return *this;
    }
    ~LockedRam() { give_back(); }

    bool take(size_t bytes);                                  // on a page; its bytes are undefined
    bool lock(std::string& err);
    void give_back();                                         // nothing uses it any more

    uint8_t* at() const { return at_; }                       // for the processor, and for copies in either direction
    uint8_t* on_card() const { return card_; }                // for kernels: they see locked memory at an address of its own; null before lock()
    size_t bytes() const { return bytes_; }

private:
    uint8_t *at_ = nullptr, *card_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace bfuzed
