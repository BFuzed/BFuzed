#pragma once
// Brings one file to its place, from the first look at what is there to its name (server/downloads.hpp).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "server/download_check.hpp"
#include "server/download_fetch.hpp"
#include "server/download_part.hpp"
#include "server/downloads.hpp"

namespace bfuzed {
class Carrier {
public:
    struct Outcome {
        enum End { Done, Stopped, Waits, Failed } end = Done;
        DownloadReason reason = DownloadReason::None;
        std::string detail;
        uint64_t missing = 0;                                 // Full: bytes
        bool fetched = false;                                 // Done: it was not there before
    };
    enum class Phase { Looking, Coming, Checking };
    struct View {
        Phase phase = Phase::Looking;
        uint64_t kept = 0;                                    // safe on the drive
        double checked = 0.0;                                 // Checking: 0 to 1
        std::optional<double> check_left;                     // seconds
        Fetch::State line;                                    // Coming: how fast, and what it waits for
    };

    // `changed`: the phase or what it waits for is another one; on any thread.
    Carrier(const Wanted& of, size_t file, std::string path, std::string dir, https::Session& session, Throttle& throttle, std::function<void()> changed);
    Outcome run();

    // From any thread:
    void stop();
    void hold(bool on);
    void set_connections(int n);
    void try_now();
    View view() const;

private:
    using Clock = std::chrono::steady_clock;
    void phase(Phase p);
    bool go_on();                                             // waits while it is held; false: it is to stop
    bool progress(double share);                              // of the check; false: it is to stop
    Outcome trouble(const disk::Error& e, uint64_t missing = 0) const;
    Outcome stopped() const { return {Outcome::Stopped, DownloadReason::None, {}, 0, false}; }
    // Reads a file and tells its checksum, and those of its pieces.
    bool digest(const disk::File& f, uint64_t bytes, std::string& sum, std::vector<uint32_t>* pieces, disk::Error& e);
    void remember(const std::vector<uint32_t>& pieces);       // the file at its place is right

    std::optional<Outcome> look();                            // at a file that is there
    std::optional<Outcome> copy(const std::string& from, HalfFile& half);                    // what can be read of it
    std::optional<Outcome> fetch(HalfFile& half, std::vector<uint32_t> blocks, const std::function<bool(uint32_t, uint8_t*, size_t)>& take, const std::function<void()>& idle, const disk::Error& e);
    std::optional<Outcome> come(HalfFile& half);              // what is missing, in order
    std::optional<Outcome> compare(HalfFile& half);           // what lies on the drive with what came in
    std::optional<Outcome> patch(HalfFile& half, const std::vector<uint32_t>& blocks);
    std::vector<uint32_t> where(HalfFile& half);              // the content is not what it should be: in which blocks. Empty: nobody knows

    const WantedFile want_;
    const HalfFile::Wants wants_;
    const std::string path_, dir_, content_;                  // content_: the checksum it must have
    const bool repair_;
    https::Session& session_;
    Throttle& throttle_;
    const std::function<void()> changed_;

    KnownSums known_;
    bool knows_ = false;
    size_t compared_ = 0;                                     // pieces that were read back
    std::vector<uint32_t> bad_;                               // of them, not as they came in
    std::vector<uint32_t> gaps_;                              // blocks that are known to be wrong: they could not be read, or somebody has found them
    bool other_etag_ = false;

    std::atomic<bool> stop_{false};
    mutable std::mutex mu_;                                   // everything below
    std::condition_variable news_;
    bool held_ = false;
    int connections_ = 8;
    Fetch* fetch_ = nullptr;
    Phase phase_ = Phase::Looking;
    uint64_t kept_ = 0;
    double checked_ = 0.0;
    Clock::time_point check_began_{};
    double check_from_ = 0.0;
};

DownloadReason reason_of(disk::Trouble t);

}  // namespace bfuzed
