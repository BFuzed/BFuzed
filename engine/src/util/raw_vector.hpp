#pragma once
// A vector whose new elements are not set to zero: for memory that somebody fills at once, above all several threads that read a file. A gigabyte of zeros takes a tenth of a second and is written over.
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace bfuzed {
template <class T>
struct NoZeros : std::allocator<T> {
    template <class U>
    struct rebind { using other = NoZeros<U>; };
    NoZeros() = default;
    template <class U>
    NoZeros(const NoZeros<U>&) noexcept {}
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};

template <class T>
using RawVector = std::vector<T, NoZeros<T>>;

}  // namespace bfuzed
