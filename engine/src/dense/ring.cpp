#include "dense/ring.hpp"

namespace bfuzed::dense {
Ring::~Ring() {
    if (copy_) cudaStreamSynchronize(copy_);
    for (int i = 0; i < kSlots; ++i) {
        if (free_[i]) cudaEventDestroy(free_[i]);
        if (ready_[i]) cudaEventDestroy(ready_[i]);
    }
    if (copy_) cudaStreamDestroy(copy_);
}

bool Ring::init(const Placement& p, const std::vector<Part>& parts, const std::vector<const uint8_t*>& ram, int steps, uint8_t* slots, std::string& err) {
    unit_.assign(p.unit.size(), {});
    begins_.assign(static_cast<size_t>(steps), -1);
    ends_.assign(static_cast<size_t>(steps), -1);
    slots_ = slots;
    slot_bytes_ = p.slot_bytes;
    if (unit_.empty()) return true;
    for (size_t k = 0; k < p.unit.size(); ++k) {
        begins_[static_cast<size_t>(p.unit[k].first)] = static_cast<int>(k);
        ends_[static_cast<size_t>(p.unit[k].last)] = static_cast<int>(k);
    }
    for (size_t i = 0; i < parts.size(); ++i) {               // parts that lie side by side in RAM, too, are one copy
        if (p.part[i].unit < 0) continue;
        std::vector<Copy>& u = unit_[static_cast<size_t>(p.part[i].unit)];
        if (u.empty() || u.back().from + u.back().bytes != ram[i] || u.back().at + u.back().bytes != p.part[i].at) u.push_back({ram[i], p.part[i].at, 0});
        u.back().bytes += part_span(parts[i].bytes);
    }
    cudaError_t e = copy_ ? cudaSuccess : cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking);
    for (int i = 0; i < kSlots && e == cudaSuccess && !ready_[i]; ++i) {
        e = cudaEventCreateWithFlags(&free_[i], cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming);
    }
    if (e != cudaSuccess) err = std::string("the streaming slots: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

void Ring::load(size_t k, cudaStream_t s) {
    const int slot = static_cast<int>(k % kSlots);
    cudaEventRecord(free_[slot], s);
    cudaStreamWaitEvent(copy_, free_[slot], 0);
    for (const Copy& c : unit_[k]) cudaMemcpyAsync(slots_ + static_cast<uint64_t>(slot) * slot_bytes_ + c.at, c.from, c.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(ready_[slot], copy_);
}

void Ring::prime(cudaStream_t s) {
    for (size_t k = 0; k < static_cast<size_t>(kSlots) && k < unit_.size(); ++k) load(k, s);
}

void Ring::acquire(int step, cudaStream_t s) const {
    if (unit_.empty() || begins_[static_cast<size_t>(step)] < 0) return;
    cudaStreamWaitEvent(s, ready_[begins_[static_cast<size_t>(step)] % kSlots], 0);
}

void Ring::release(int step, cudaStream_t s) {
    if (unit_.empty() || ends_[static_cast<size_t>(step)] < 0) return;
    const size_t next = static_cast<size_t>(ends_[static_cast<size_t>(step)]) + kSlots;
    if (next < unit_.size()) load(next, s);
}

}  // namespace bfuzed::dense
