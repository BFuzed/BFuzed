#include "dense/link.hpp"

#include "dense/on_card.hpp"

#include <cstring>

namespace bfuzed::dense {
namespace {
constexpr int kThreads = 256, kWords = Link::kBeside / 4;
struct alignas(64) Head { uint32_t number; int32_t pos; uint32_t beside[kWords]; };   // of a row in a place: written last, its number says that the row is there
struct alignas(64) Taken { uint32_t number; };
}  // namespace

struct Link::View {
    uint32_t* failed;                                         // host
    Head* head;                                               // host [depth][rows]
    Taken* taken;                                             // host [rows]: the rows the receiver has read
    float4* data;                                             // host [depth][rows][width / 4]
    uint32_t* count;                                          // this end's card [rows]
    int rows, quads;                                          // of a call at most; width / 4
    uint32_t depth;
};

namespace {
__device__ __forceinline__ uint64_t now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// until the number at p has reached n
__device__ void wait_for(const uint32_t* p, uint32_t n, uint32_t* failed) {
    uint64_t start = 0;
    for (uint32_t pass = 1; static_cast<int32_t>(*reinterpret_cast<const volatile uint32_t*>(p) - n) < 0; ++pass) {
        __nanosleep(64);
        if (pass & 63u) continue;
        const uint64_t t = now_ns();
        if (!start) start = t;
        else if (t - start > Link::kPatience) {
            *reinterpret_cast<volatile uint32_t*>(failed) = 1u;
            return;
        }
    }
}

__global__ void __launch_bounds__(kThreads) send_kernel(const Link::View k, const float* x, int64_t stride, const int32_t* pos, const uint32_t* beside) {
    const int r = blockIdx.x;
    const uint32_t n = k.count[r], place = n % k.depth;
    if (threadIdx.x == 0 && n >= k.depth) wait_for(&k.taken[r].number, n - k.depth + 1u, k.failed);
    __syncthreads();
    volatile Head* const h = k.head + place * k.rows + r;
    const float4* const from = reinterpret_cast<const float4*>(x + r * stride);
    float4* const to = k.data + (static_cast<size_t>(place) * k.rows + r) * k.quads;
    for (int i = threadIdx.x; i < k.quads; i += kThreads) to[i] = from[i];
    if (beside && threadIdx.x < kWords) h->beside[threadIdx.x] = beside[r * kWords + threadIdx.x];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x) return;
    h->pos = pos ? pos[r] : 0;
    __threadfence_system();
    h->number = n + 1u;
    k.count[r] = n + 1u;
}

__global__ void __launch_bounds__(kThreads) receive_kernel(const Link::View k, float* x, int64_t stride, int32_t* pos, uint32_t* beside) {
    const int r = blockIdx.x;
    const uint32_t n = k.count[r], place = n % k.depth;
    const volatile Head* const h = k.head + place * k.rows + r;
    if (threadIdx.x == 0) {
        wait_for(const_cast<const uint32_t*>(&h->number), n + 1u, k.failed);
        __threadfence_system();
        if (pos) pos[r] = h->pos;
    }
    __syncthreads();
    const float4* const from = k.data + (static_cast<size_t>(place) * k.rows + r) * k.quads;
    float4* const to = reinterpret_cast<float4*>(x + r * stride);
    for (int i = threadIdx.x; i < k.quads; i += kThreads) to[i] = __ldcv(from + i);                                  // past the caches: the place has held other rows
    if (beside && threadIdx.x < kWords) beside[r * kWords + threadIdx.x] = h->beside[threadIdx.x];
    __syncthreads();
    if (threadIdx.x) return;
    k.count[r] = n + 1u;
    __threadfence_system();
    reinterpret_cast<volatile Taken*>(k.taken + r)->number = n + 1u;
}

Link::View view_of(void* host, uint32_t* count, int rows, int width, int depth) {
    uint8_t* p = static_cast<uint8_t*>(host);
    Link::View v;
    v.failed = reinterpret_cast<uint32_t*>(p);
    v.head = reinterpret_cast<Head*>(p += 64);
    v.taken = reinterpret_cast<Taken*>(p += sizeof(Head) * depth * rows);
    v.data = reinterpret_cast<float4*>(p += sizeof(Taken) * rows);
    v.count = count;
    v.rows = rows;
    v.quads = width / 4;
    v.depth = static_cast<uint32_t>(depth);
    return v;
}

}  // namespace

std::unique_ptr<Link> Link::make(int from, int to, int rows, int width, int depth, std::string& err) {
    std::unique_ptr<Link> p(new Link);
    if (rows < 1 || depth < 1 || width < 0 || width % 4) { err = "a link for rows of " + std::to_string(width) + " values"; return nullptr; }
    const size_t bytes = 64 + (sizeof(Head) * depth + sizeof(Taken) + sizeof(float) * depth * width) * static_cast<size_t>(rows);
    p->card_[0] = from, p->card_[1] = to;
    p->rows_ = rows, p->width_ = width, p->depth_ = depth;
    if (cudaHostAlloc(&p->host_, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        p->host_ = nullptr;
        err = "no pinned RAM for the rows between the cards";
        return nullptr;
    }
    std::memset(p->host_, 0, bytes);
    for (int end = 0; end < 2; ++end) {
        const OnCard on(p->card_[end]);
        cudaFuncAttributes a;                                 // loads both kernels now: one that is loaded while the other one waits would wait for it
        const bool ok = cudaHostGetDevicePointer(&p->seen_[end], p->host_, 0) == cudaSuccess && cudaMalloc(&p->count_[end], sizeof(uint32_t) * rows) == cudaSuccess &&
                        cudaMemset(p->count_[end], 0, sizeof(uint32_t) * rows) == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess && cudaFuncGetAttributes(&a, send_kernel) == cudaSuccess &&
                        cudaFuncGetAttributes(&a, receive_kernel) == cudaSuccess;
        if (!ok) {
            err = "the link between card " + std::to_string(from) + " and card " + std::to_string(to) + ": " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
    }
    return p;
}

Link::~Link() {
    for (int end = 0; end < 2; ++end)
        if (count_[end]) {
            const OnCard on(card_[end]);
            cudaFree(count_[end]);
        }
    if (host_) cudaFreeHost(host_);
}

void Link::send(const float* x, int64_t stride, const int32_t* pos, int rows, cudaStream_t s, const void* beside) const {
    send_kernel<<<rows, kThreads, 0, s>>>(view_of(seen_[0], count_[0], rows_, width_, depth_), x, stride, pos, static_cast<const uint32_t*>(beside));
}
void Link::receive(float* x, int64_t stride, int32_t* pos, int rows, cudaStream_t s, void* beside) const {
    receive_kernel<<<rows, kThreads, 0, s>>>(view_of(seen_[1], count_[1], rows_, width_, depth_), x, stride, pos, static_cast<uint32_t*>(beside));
}
bool Link::ok() const { return *static_cast<const volatile uint32_t*>(host_) == 0u; }

}  // namespace bfuzed::dense
