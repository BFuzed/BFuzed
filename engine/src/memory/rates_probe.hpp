#pragma once
// Measures the rates of this machine at start-up (memory/machine_rates.hpp): the main card's memory bandwidth and SMs, the pinned host <-> card copy
// rates and the read rates of the loaded model file in the SSD tier's read mode. Runs before the plan decisions (a fraction of a second).
#include <cstdint>
#include <string>
#include <vector>

#include "memory/machine_rates.hpp"

namespace bfuzed {
struct FileRecord {
    uint64_t offset = 0;
    uint32_t bytes = 0;
};

// What the probe cost, per phase (the start line prints it).
struct RatesProbeTimes {
    double link_ms = 0.0;   // pinned buffers and the copies both ways
    double file_ms = 0.0;   // the model-file reads
    int qd1_reads = 0;      // records read one at a time
    int qd8_reads = 0;      // records read eight at a time
    int link_retries = 0;   // rounds of copies timed again because the link looked busy (other traffic on the host's memory)
    bool file_not_needed = false;   // every expert stays on the card: the model file is read through the OS file cache and its read rates are not needed
};

// The file part reads for at most this long (a slow or contended drive never delays the start by more), and at least kProbeMinReads records per
// depth once it started; what was measured by then is used.
inline constexpr double kProbeFileBudgetMs = 150.0;
inline constexpr int kProbeMinReads = 4;

// The card (current device), the host link both ways and, when `records` is not empty, the file: up to 16 reads one at a time (the median) and up
// to 32 more in groups of 8 at once (the rate), read around the OS file cache, never the same record twice, within kProbeFileBudgetMs. Fields that
// cannot be measured stay 0.
// `expected_h2d`: the host -> card payload rate of the main card's link (0 = unknown): a first measurement far under it is taken again (rates_probe.cpp).
MachineRates probe_machine_rates(const std::string& model_path, const std::vector<FileRecord>& records, RatesProbeTimes* times = nullptr,
                                 double expected_h2d = 0.0);

// The model file's part of probe_machine_rates alone, into `r` (`times` gets the file phase): a start measures it once it knows the plan reads the file
// around the OS cache (cache/direct_file.hpp, set_cached_reads).
void probe_file_rates(const std::string& model_path, const std::vector<FileRecord>& records, MachineRates& r, RatesProbeTimes* times);

// The records the probe reads: spread over the layers and the size classes of the expert table (offset, bytes of every expert of the file).
std::vector<FileRecord> pick_probe_records(const std::vector<FileRecord>& all, int count);

// The start line: "[rates] card 1792 GB/s 170 SMs | H2D 56.7 GB/s | D2H 52.1 GB/s | file 0.62 ms QD1, 6.3 GB/s QD8 (direct, 2.3 MiB records);
// measured in 140 ms (link 30, file 95: 16 + 32 reads)".
std::string describe_rates(const MachineRates& r, double probe_ms, const RatesProbeTimes& t);

}  // namespace bfuzed
