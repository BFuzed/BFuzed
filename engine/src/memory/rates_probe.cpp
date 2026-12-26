#include "memory/rates_probe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>
#include <thread>

#include "cache/direct_file.hpp"
#include "cache/record_reader.hpp"

namespace bfuzed {
namespace {
constexpr int kQd1Reads = 16;
constexpr int kQd8Reads = 32;
constexpr int kQd8Depth = 8;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void probe_card(MachineRates& r) {
    int dev = 0, clk_khz = 0, bus_bits = 0, sms = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && clk_khz > 0 && bus_bits > 0) {
        r.card_gbps = static_cast<double>(bus_bits) / 8.0 * static_cast<double>(clk_khz) * 2.0 / 1e6;
        r.card_sms = sms;
    }
    cudaGetLastError();
}

// Pinned host <-> card over one 64 MiB pair of buffers (pinning more costs start time): the best copy of a short window each way. Other traffic
// on the host's memory slows the copies down: a process that ended just before frees tens of GB that Windows zeroes for a few seconds. So when the host -> card rate is far under what the card's link carries (`expected_h2d`,
// from its generation and width; 0 = unknown), the copies are timed again after a pause, until the rate reaches that share of the link, stops
// rising for kLinkFlatMax rounds in a row (that is then the link) or kLinkRetries rounds are done. The best of all rounds counts.
constexpr int kLinkRetries = 6;
constexpr int kLinkFlatMax = 3;
constexpr int kLinkPauseMs = 400;
constexpr double kLinkWindowMs = 30.0;
constexpr double kLinkBusyShare = 0.8;
void probe_link(MachineRates& r, double expected_h2d, int& retries) {
    constexpr size_t kBytes = 64ull << 20;
    retries = 0;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) == cudaSuccess && cudaMalloc(&d, kBytes) == cudaSuccess) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        auto timed = [&](void* dst, const void* src, cudaMemcpyKind k) {
            cudaEventRecord(e0);
            cudaMemcpyAsync(dst, src, kBytes, k);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms > 0.0f ? static_cast<double>(kBytes) / 1e6 / static_cast<double>(ms) : 0.0;
        };
        auto best_over = [&](void* dst, const void* src, cudaMemcpyKind k) {
            double best = 0.0;
            timed(dst, src, k);   // warm-up
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 256; ++i) {
                best = std::max(best, timed(dst, src, k));
                if (i >= 2 && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= kLinkWindowMs) break;
            }
            return best;
        };
        r.h2d_gbps = best_over(d, h, cudaMemcpyHostToDevice);
        r.d2h_gbps = best_over(h, d, cudaMemcpyDeviceToHost);
        int flat = 0;
        while (expected_h2d > 0.0 && r.h2d_gbps < kLinkBusyShare * expected_h2d && retries < kLinkRetries && flat < kLinkFlatMax) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kLinkPauseMs));
            const double hh = best_over(d, h, cudaMemcpyHostToDevice);
            const double dd = best_over(h, d, cudaMemcpyDeviceToHost);
            ++retries;
            flat = hh > 1.03 * r.h2d_gbps ? 0 : flat + 1;
            r.h2d_gbps = std::max(r.h2d_gbps, hh);
            r.d2h_gbps = std::max(r.d2h_gbps, dd);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
}

// Reads for at most kProbeFileBudgetMs: depth 1 gets the first half (at least kProbeMinReads records), depth 8 what is left (at least one group;
// a group of kProbeMinReads once the budget is spent).
void probe_file(const std::string& path, const std::vector<FileRecord>& recs, MachineRates& r, RatesProbeTimes& t) {
    if (recs.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int n1 = std::min<int>(kQd1Reads, static_cast<int>(recs.size()));
    const int n8 = std::min<int>(kQd8Reads, static_cast<int>(recs.size()) - n1);
    uint32_t max_span = 0;
    for (const FileRecord& f : recs) max_span = std::max(max_span, RecordReader::span(f.offset, f.bytes));
    std::vector<uint8_t*> buf;
    for (int i = 0; i < kQd8Depth; ++i) {
        uint8_t* p = static_cast<uint8_t*>(DirectFile::alloc_aligned(max_span));
        if (!p) break;
        buf.push_back(p);
    }
    std::string err;
    double bytes_sum = 0.0;
    int bytes_n = 0;
    if (static_cast<int>(buf.size()) == kQd8Depth) {
        // depth 1: one record per call, each timed
        RecordReader q1({path}, 1, false);
        std::vector<double> ms;
        for (int i = 0; i < n1; ++i) {
            if (static_cast<int>(ms.size()) >= kProbeMinReads && ms_since(t0) >= 0.5 * kProbeFileBudgetMs) break;
            RecordReader::Job j{0, recs[static_cast<size_t>(i)].offset, recs[static_cast<size_t>(i)].bytes, buf[0]};
            const double s0 = now_us();
            if (!q1.read(&j, 1, nullptr, err)) break;
            ms.push_back((now_us() - s0) / 1000.0);
            bytes_sum += recs[static_cast<size_t>(i)].bytes;
            ++bytes_n;
            if (i == 0) r.file_direct = q1.unbuffered(0);
        }
        t.qd1_reads = static_cast<int>(ms.size());
        if (!ms.empty()) {
            std::sort(ms.begin(), ms.end());
            r.file_qd1_ms = ms[ms.size() / 2];
        }
        // depth 8: groups of eight records at once, as a layer posts its reads; the rate over all groups
        if (r.file_qd1_ms > 0.0 && n8 >= kProbeMinReads) {
            RecordReader q8({path}, kQd8Depth, false);
            double us = 0.0, bytes = 0.0;
            bool ok = true;
            for (int g = 0; ok && g < n8;) {
                const bool over = ms_since(t0) >= kProbeFileBudgetMs;
                if (over && t.qd8_reads >= kProbeMinReads) break;
                const int k_n = std::min(over ? kProbeMinReads : kQd8Depth, n8 - g);
                if (k_n < kProbeMinReads && t.qd8_reads >= kProbeMinReads) break;
                RecordReader::Job jobs[kQd8Depth];
                double gb = 0.0;
                for (int k = 0; k < k_n; ++k) {
                    const FileRecord& f = recs[static_cast<size_t>(n1 + g + k)];
                    jobs[k] = RecordReader::Job{0, f.offset, f.bytes, buf[static_cast<size_t>(k)]};
                    gb += f.bytes;
                }
                const double s0 = now_us();
                ok = q8.read(jobs, static_cast<size_t>(k_n), nullptr, err);
                if (ok) {
                    us += now_us() - s0;
                    bytes += gb;
                    bytes_sum += gb;
                    bytes_n += k_n;
                    t.qd8_reads += k_n;
                }
                g += k_n;
            }
            if (us > 0.0) r.file_qd8_gbps = bytes / us / 1e3;
        }
    }
    for (uint8_t* p : buf) DirectFile::free_aligned(p);
    if (!r.file_measured()) {   // a partial measurement is not used: both prices or the fallbacks
        r.file_qd1_ms = 0.0;
        r.file_qd8_gbps = 0.0;
    }
    if (bytes_n > 0) r.file_record_bytes = bytes_sum / bytes_n;
    t.file_ms = ms_since(t0);
}

}  // namespace

std::vector<FileRecord> pick_probe_records(const std::vector<FileRecord>& all, int count) {
    std::vector<FileRecord> out;
    const int n = static_cast<int>(all.size());
    if (n <= 0 || count <= 0) return out;
    count = std::min(count, n);
    std::set<int> used;
    for (int i = 0; i < count; ++i) {
        // even steps over the table (layer-major) visit every part of the file; the offset inside the step varies the expert, so its size class
        int g = static_cast<int>((static_cast<long long>(i) * n / count + (static_cast<long long>(i) * 97) % 256) % n);
        while (used.count(g)) g = (g + 1) % n;
        used.insert(g);
        if (all[static_cast<size_t>(g)].bytes > 0) out.push_back(all[static_cast<size_t>(g)]);
    }
    return out;
}

MachineRates probe_machine_rates(const std::string& model_path, const std::vector<FileRecord>& records, RatesProbeTimes* times, double expected_h2d) {
    MachineRates r;
    RatesProbeTimes t;
    probe_card(r);
    const auto t0 = std::chrono::steady_clock::now();
    probe_link(r, expected_h2d, t.link_retries);
    t.link_ms = ms_since(t0);
    probe_file(model_path, records, r, t);
    if (times) *times = t;
    return r;
}

void probe_file_rates(const std::string& model_path, const std::vector<FileRecord>& records, MachineRates& r, RatesProbeTimes* times) {
    RatesProbeTimes t;
    probe_file(model_path, records, r, t);
    if (times) {
        times->file_ms = t.file_ms;
        times->qd1_reads = t.qd1_reads;
        times->qd8_reads = t.qd8_reads;
    }
}

std::string describe_rates(const MachineRates& r, double probe_ms, const RatesProbeTimes& t) {
    char card[64] = "card not measured";
    if (r.card_gbps > 0.0) std::snprintf(card, sizeof card, "card %.0f GB/s %d SMs", r.card_gbps, r.card_sms);
    char h2d[24] = "not measured", d2h[24] = "not measured";
    if (r.h2d_gbps > 0.0) std::snprintf(h2d, sizeof h2d, "%.1f GB/s", r.h2d_gbps);
    if (r.d2h_gbps > 0.0) std::snprintf(d2h, sizeof d2h, "%.1f GB/s", r.d2h_gbps);
    char file[128] = "file not measured (the fallback prices are used)";
    if (t.file_not_needed) std::snprintf(file, sizeof file, "file read through the OS file cache (every expert is on the card)");
    if (r.file_measured())
        std::snprintf(file, sizeof file, "file %.2f ms QD1, %.1f GB/s QD8 (%s, %.1f MiB records)", r.file_qd1_ms, r.file_qd8_gbps,
                      r.file_direct ? "direct" : "through the OS file cache", r.file_record_bytes / 1048576.0);
    char buf[420];
    std::snprintf(buf, sizeof buf, "[rates] %s | H2D %s | D2H %s | %s; measured in %.0f ms (link %.0f, file %.0f: %d + %d reads)", card, h2d, d2h, file,
                  probe_ms, t.link_ms, t.file_ms, t.qd1_reads, t.qd8_reads);
    std::string line = buf;
    if (t.link_retries > 0) line += "; the link was busy at first: timed again " + std::to_string(t.link_retries) + (t.link_retries == 1 ? " time" : " times");
    return line;
}

}  // namespace bfuzed
