#include "memory/after_rest.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <utility>

namespace bfuzed {
AfterRest::AfterRest(const std::vector<int>& devices, std::function<void()> wake) : watch_(std::move(wake)) {
    int current = 0;
    cudaGetDevice(&current);
    for (const int d : devices) {
        Card c{d, nullptr};
        if (cudaSetDevice(d) == cudaSuccess && cudaMalloc(&c.word, sizeof *c.word) == cudaSuccess) card_.push_back(c);
        else cudaGetLastError();
    }
    cudaSetDevice(current);
}

AfterRest::~AfterRest() {
    for (const Card& c : card_) cudaFree(c.word);
    cudaGetLastError();
}

bool AfterRest::cards_answer(std::string& why) {
    int current = 0;
    cudaError_t e = cudaGetDevice(&current);
    for (const Card& c : card_) {
        int back = ++n_;
        if (e == cudaSuccess) e = cudaSetDevice(c.device);
        if (e == cudaSuccess) e = cudaMemcpy(c.word, &n_, sizeof n_, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) back = 0, e = cudaMemcpy(&back, c.word, sizeof back, cudaMemcpyDeviceToHost);
        if (e == cudaSuccess && back == n_) continue;
        why = e != cudaSuccess ? cudaGetErrorString(e) : "it gives back other bytes than it got";
        return false;
    }
    if (e == cudaSuccess) e = cudaSetDevice(current);
    if (e != cudaSuccess) why = cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace bfuzed
