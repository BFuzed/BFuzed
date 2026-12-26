// The way of a file's pieces to the card (cache/card_lanes.hpp).
#include "cache/card_lanes.hpp"

namespace bfuzed {
namespace {
constexpr size_t kRoom = (kWalkRoom + WalkFile::kPage - 1) / WalkFile::kPage * WalkFile::kPage;

bool ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
}  // namespace

CardLanes::~CardLanes() {
    for (Lane& l : lane_) {
        if (l.stream) cudaStreamSynchronize(l.stream), cudaStreamDestroy(l.stream);
        for (cudaEvent_t e : l.used) if (e) cudaEventDestroy(e);
    }
    if (block_) cudaFreeHost(block_);
}

int CardLanes::open(int threads, std::string& err) {
    cudaGetDevice(&device_);
    cudaError_t e;
    while ((e = cudaHostAlloc(&block_, static_cast<size_t>(threads) * kTurns * kRoom + WalkFile::kPage, cudaHostAllocDefault)) != cudaSuccess && threads > 1) threads /= 2;
    if (!ok(e, "the read buffers", err)) { block_ = nullptr; return 0; }
    lane_.resize(static_cast<size_t>(threads));
    base_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(block_) + WalkFile::kPage - 1) / WalkFile::kPage * WalkFile::kPage);
    for (Lane& l : lane_) {
        if (!ok(cudaStreamCreateWithFlags(&l.stream, cudaStreamNonBlocking), "a stream", err)) return 0;
        for (cudaEvent_t& u : l.used) if (!ok(cudaEventCreateWithFlags(&u, cudaEventDisableTiming | cudaEventBlockingSync), "an event", err)) return 0;
    }
    return threads;
}

uint8_t* CardLanes::room(int thread, std::string& err) {
    Lane& l = lane_[static_cast<size_t>(thread)];
    if (!l.begun) {
        if (!ok(cudaSetDevice(device_), "the card", err)) return nullptr;
        l.begun = true;
    } else {
        if (!go(l, err) || !ok(cudaEventRecord(l.used[l.turn], l.stream), "a copy to the card", err)) return nullptr;
        cudaStreamQuery(l.stream);                            // Windows: hands the queued copies to the card now
        l.turn = (l.turn + 1) % kTurns;
        if (!ok(cudaEventSynchronize(l.used[l.turn]), "a copy to the card", err)) return nullptr;
    }
    return base_ + (static_cast<size_t>(thread) * kTurns + static_cast<size_t>(l.turn)) * kRoom;
}

void CardLanes::send(int thread, void* card, const void* from, size_t bytes) {
    Lane& l = lane_[static_cast<size_t>(thread)];
    if (!l.to.empty() && static_cast<uint8_t*>(l.to.back()) + l.bytes.back() == card && static_cast<const uint8_t*>(l.from.back()) + l.bytes.back() == from) {
        l.bytes.back() += bytes;                              // goes on where the last one ends
        return;
    }
    l.to.push_back(card);
    l.from.push_back(from);
    l.bytes.push_back(bytes);
}

bool CardLanes::go(Lane& l, std::string& err) {
    cudaError_t e = cudaSuccess;
    for (size_t i = 0; i < l.to.size() && e == cudaSuccess; ++i) e = cudaMemcpyAsync(l.to[i], l.from[i], l.bytes[i], cudaMemcpyHostToDevice, l.stream);
    l.to.clear(), l.from.clear(), l.bytes.clear();
    return ok(e, "a copy to the card", err);
}

bool CardLanes::finish(std::string& err) {
    for (Lane& l : lane_)
        if (!go(l, err)) return false;
    for (Lane& l : lane_)
        if (!ok(cudaStreamSynchronize(l.stream), "a copy to the card", err)) return false;
    return true;
}

}  // namespace bfuzed
