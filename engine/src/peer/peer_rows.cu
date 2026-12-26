#include "peer/peer_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "peer/peer_ring.hpp"

namespace bfuzed::peer {
namespace {
__global__ void peer_rows_filter_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ mask, int32_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t e = ids[i];
    out[i] = (e >= 0 && e < 256 && mask[e]) ? e : -1;
}

constexpr size_t kExpertGuBf16 = 1024ull * 2048ull;
constexpr size_t kExpertDnBf16 = 2048ull * 512ull;

template <class T>
bool dalloc(T*& p, size_t n, size_t& total, std::string& err, const char* what) {
    if (cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
        err = std::string("peer rows: no room for ") + what + " (" + std::to_string(n * sizeof(T) >> 20) + " MiB) on the second card";
        return false;
    }
    total += n * sizeof(T);
    return true;
}

template <class T>
bool halloc(T*& p, size_t n, size_t& total, std::string& err, const char* what) {
    if (cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
        err = std::string("peer rows: no pinned host memory for ") + what + " (" + std::to_string(n * sizeof(T) >> 20) + " MiB)";
        return false;
    }
    total += n * sizeof(T);
    return true;
}

// GB/s of 256 MiB copies in one direction on `stream` (pinned block `host`, device block `dev`).
double measure_gbps(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    cudaMemcpyAsync(dst, src, bytes, kind, stream);   // warm
    cudaStreamSynchronize(stream);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) cudaMemcpyAsync(dst, src, bytes, kind, stream);
    cudaStreamSynchronize(stream);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 3.0 * static_cast<double>(bytes) / s / 1e9;
}

}  // namespace

void launch_peer_rows_filter(const int32_t* ids, const uint8_t* mask, int32_t* out, int n, cudaStream_t stream) {
    if (n > 0) peer_rows_filter_kernel<<<(n + 255) / 256, 256, 0, stream>>>(ids, mask, out, n);
}

size_t PeerRows::device_bytes_for(int chunk) {
    const size_t c = static_cast<size_t>(chunk);
    size_t b = static_cast<size_t>(kRowsDecodeRing) * kRowsMaxGroup * (kExpertGuBf16 + kExpertDnBf16) * 2;   // decode ring
    b += c * 2048 * 2;                                  // mixed
    b += c * 8 * (4 + 4 + 4 + 4 + 4 + 4);               // top, top_f, top_w, row_tok, row_w, slot_of
    b += c * 512 * 2;                                   // mid
    b += static_cast<size_t>(kRowsRing) * c * 2048 * 4; // parts
    return b + (1u << 20);
}

bool PeerRows::open(int peer_dev, int main_dev, int chunk_tokens, size_t blob_stride_bytes, std::string& err) {
    close();
    blob_stride = blob_stride_bytes;
    device = peer_dev;
    main_device = main_dev;
    chunk = chunk_tokens;
    const size_t c = static_cast<size_t>(chunk);
    bool ok = true;
    {   // ---- main card side
        OnDevice on(main_dev);
        ok = ok && cudaStreamCreateWithFlags(&m_tx, cudaStreamNonBlocking) == cudaSuccess && cudaStreamCreateWithFlags(&m_rx, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&m_ev_sent, cudaEventDisableTiming) == cudaSuccess && cudaEventCreateWithFlags(&m_ev_rows, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; i < kRowsRing; ++i) ok = ok && cudaEventCreateWithFlags(&m_ev_rx[i], cudaEventDisableTiming) == cudaSuccess;
        ok = ok && halloc(h_mixed, c * 2048, host_bytes, err, "the mixed rows") && halloc(h_top, c * 8, host_bytes, err, "the routing ids");
        for (int i = 0; i < 2 && ok; ++i) ok = halloc(h_mask[i], 256, host_bytes, err, "the mask");
        for (int i = 0; i < kRowsRing && ok; ++i) ok = halloc(h_rows[i], c * 2048, host_bytes, err, "the return rows");
        for (int i = 0; i < kBlobSlots && ok; ++i) ok = halloc(h_blob[i], static_cast<size_t>(kRowsMaxGroup) * blob_stride, host_bytes, err, "the staged blobs") &&
                                                         cudaEventCreateWithFlags(&m_ev_hfree[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok && err.empty()) err = "peer rows: main card stream / event creation failed";
    }
    if (ok) {   // ---- peer card side
        OnDevice on(peer_dev);
        auto mk = [&](cudaStream_t& s) { return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess; };
        auto me = [&](cudaEvent_t& e) { return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        ok = mk(s_in) && mk(s_c) && mk(s_dec) && mk(s_out) && mk(s_blob) && me(ev_in) && me(ev_c_last);
        for (int i = 0; i < kBlobSlots; ++i) ok = ok && me(ev_hfull[i]);
        for (int i = 0; i < kRowsDecodeRing; ++i) ok = ok && me(ev_dec[i]) && me(ev_done[i]);
        for (int i = 0; i < kRowsRing; ++i) ok = ok && me(ev_pass[i]) && me(ev_tx[i]);
        if (!ok) err = "peer rows: second card stream / event creation failed";
        ok = ok && dalloc(d_mixed, c * 2048, device_bytes, err, "the mixed rows") && dalloc(d_top, c * 8, device_bytes, err, "the routing ids") &&
             dalloc(d_top_f, c * 8, device_bytes, err, "the filtered ids") && dalloc(d_top_w, c * 8, device_bytes, err, "the weights") &&
             dalloc(d_mask, 256, device_bytes, err, "the mask") && dalloc(d_cnt, 256, device_bytes, err, "the counts") &&
             dalloc(d_off, 257, device_bytes, err, "the offsets") && dalloc(d_row_tok, c * 8, device_bytes, err, "the row list") &&
             dalloc(d_row_w, c * 8, device_bytes, err, "the row weights") && dalloc(d_slot_of, c * 8, device_bytes, err, "the slot list") &&
             dalloc(d_mid, c * 512, device_bytes, err, "the activation scratch");
        for (int i = 0; i < kRowsDecodeRing && ok; ++i)
            ok = dalloc(d_gu[i], static_cast<size_t>(kRowsMaxGroup) * kExpertGuBf16, device_bytes, err, "the decode ring") &&
                 dalloc(d_dn[i], static_cast<size_t>(kRowsMaxGroup) * kExpertDnBf16, device_bytes, err, "the decode ring");
        for (int i = 0; i < kRowsRing && ok; ++i) ok = dalloc(d_parts[i], c * 2048, device_bytes, err, "the output rows");
        if (ok) {
            cudaMemset(d_top_w, 0, c * 8 * 4);
            cudaMemset(d_mask, 0, 256);
        }
    }
    if (!ok) {
        close();
        return false;
    }
    // ---- link rates (pinned memory, 128 MiB blocks): the dynamic rows / staging decision uses them
    {
        const size_t bytes = std::min<size_t>(128u << 20, c * 2048 * 4);
        {
            OnDevice on(main_dev);
            void* d = nullptr;
            if (cudaMalloc(&d, bytes) == cudaSuccess) {
                main_h2d_gbps = measure_gbps(d, h_rows[0], bytes, cudaMemcpyHostToDevice, m_rx);
                main_d2h_gbps = measure_gbps(h_rows[0], d, bytes, cudaMemcpyDeviceToHost, m_tx);
                cudaFree(d);
            } else cudaGetLastError();
        }
        {
            OnDevice on(peer_dev);
            peer_h2d_gbps = measure_gbps(d_parts[0], h_rows[0], bytes, cudaMemcpyHostToDevice, s_in);
            peer_d2h_gbps = measure_gbps(h_rows[0], d_parts[0], bytes, cudaMemcpyDeviceToHost, s_out);
        }
    }
    ready = true;
    return true;
}

void PeerRows::close() {
    ready = false;
    if (device >= 0) {
        OnDevice on(device);
        for (cudaStream_t* s : {&s_in, &s_c, &s_dec, &s_out, &s_blob}) if (*s) { cudaStreamSynchronize(*s); cudaStreamDestroy(*s); *s = nullptr; }
        for (cudaEvent_t* e : {&ev_in, &ev_c_last}) if (*e) { cudaEventDestroy(*e); *e = nullptr; }
        for (int i = 0; i < kRowsDecodeRing; ++i) {
            if (ev_dec[i]) { cudaEventDestroy(ev_dec[i]); ev_dec[i] = nullptr; }
            if (ev_done[i]) { cudaEventDestroy(ev_done[i]); ev_done[i] = nullptr; }
            if (d_gu[i]) { cudaFree(d_gu[i]); d_gu[i] = nullptr; }
            if (d_dn[i]) { cudaFree(d_dn[i]); d_dn[i] = nullptr; }
        }
        for (int i = 0; i < kBlobSlots; ++i) if (ev_hfull[i]) { cudaEventDestroy(ev_hfull[i]); ev_hfull[i] = nullptr; }
        for (int i = 0; i < kRowsRing; ++i) {
            if (ev_pass[i]) { cudaEventDestroy(ev_pass[i]); ev_pass[i] = nullptr; }
            if (ev_tx[i]) { cudaEventDestroy(ev_tx[i]); ev_tx[i] = nullptr; }
            if (d_parts[i]) { cudaFree(d_parts[i]); d_parts[i] = nullptr; }
        }
        void** dp[] = {reinterpret_cast<void**>(&d_mixed), reinterpret_cast<void**>(&d_top),  reinterpret_cast<void**>(&d_top_f),
                       reinterpret_cast<void**>(&d_top_w), reinterpret_cast<void**>(&d_mask), reinterpret_cast<void**>(&d_cnt),
                       reinterpret_cast<void**>(&d_off),   reinterpret_cast<void**>(&d_row_tok), reinterpret_cast<void**>(&d_row_w),
                       reinterpret_cast<void**>(&d_slot_of), reinterpret_cast<void**>(&d_mid)};
        for (void** p : dp) if (*p) { cudaFree(*p); *p = nullptr; }
    }
    {
        OnDevice on(main_device);
        for (cudaStream_t* s : {&m_tx, &m_rx}) if (*s) { cudaStreamSynchronize(*s); cudaStreamDestroy(*s); *s = nullptr; }
        for (cudaEvent_t* e : {&m_ev_sent, &m_ev_rows}) if (*e) { cudaEventDestroy(*e); *e = nullptr; }
        for (int i = 0; i < kRowsRing; ++i) {
            if (m_ev_rx[i]) { cudaEventDestroy(m_ev_rx[i]); m_ev_rx[i] = nullptr; }
            if (h_rows[i]) { cudaFreeHost(h_rows[i]); h_rows[i] = nullptr; }
        }
        for (int i = 0; i < kBlobSlots; ++i) {
            if (m_ev_hfree[i]) { cudaEventDestroy(m_ev_hfree[i]); m_ev_hfree[i] = nullptr; }
            if (h_blob[i]) { cudaFreeHost(h_blob[i]); h_blob[i] = nullptr; }
        }
        if (h_mixed) { cudaFreeHost(h_mixed); h_mixed = nullptr; }
        if (h_top) { cudaFreeHost(h_top); h_top = nullptr; }
        for (int i = 0; i < 2; ++i) if (h_mask[i]) { cudaFreeHost(h_mask[i]); h_mask[i] = nullptr; }
    }
    device_bytes = host_bytes = 0;
    group_seq = pass_seq = 0;
    device = -1;
}

}  // namespace bfuzed::peer
