#pragma once
// Makes a card the current one for a scope. Costs nothing when it already is.
#include <cuda_runtime.h>

namespace bfuzed::dense {
class OnCard {
public:
    explicit OnCard(int card) {
        cudaGetDevice(&before_);
        if (card != before_) cudaSetDevice(card), moved_ = true;
    }
    ~OnCard() { if (moved_) cudaSetDevice(before_); }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    int before_ = 0;
    bool moved_ = false;
};

}  // namespace bfuzed::dense
