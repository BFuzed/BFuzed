#pragma once
// The rates of this machine, measured once at start-up: the inputs of the step-cost model (memory/step_cost.hpp) and of the
// planner's miss prices. Every automatic choice that depends on the hardware reads them from here instead of assuming one machine.
// 0 means "not measured"; the fallbacks below are used then (conservative: a miss is never priced as free).

namespace bfuzed {
struct MachineRates {
    double card_gbps = 0.0;       // memory bandwidth of the main card (device attributes)
    int card_sms = 0;             // streaming multiprocessors of the main card
    double h2d_gbps = 0.0;        // pinned host -> card copy rate
    double d2h_gbps = 0.0;        // card -> pinned host copy rate (write-backs of evicted experts)
    double file_qd1_ms = 0.0;     // one read of an expert record of the loaded model file at depth 1 (median), in the SSD tier's read mode
    double file_qd8_gbps = 0.0;   // the same records read at depth 8
    double file_record_bytes = 0.0;   // the mean record size the file rates were measured with
    bool file_direct = true;      // the SSD tier reads around the OS file cache

    bool file_measured() const { return file_qd1_ms > 0.0 && file_qd8_gbps > 0.0; }
};

// When a rate could not be measured: a PCIe 4 x16 link and a fast NVMe drive.
inline constexpr double kFallbackH2dGbps = 24.0;
inline constexpr double kFallbackD2hGbps = 20.0;
inline constexpr double kFallbackFileQd1Ms = 1.0;
inline constexpr double kFallbackFileQd8Gbps = 4.0;

}  // namespace bfuzed
