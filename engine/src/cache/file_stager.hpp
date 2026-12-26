#pragma once
// Host reads of expert records into bounce slots, posted ahead of their use: the prefill posts the file-only experts of a layer together,
// the reader keeps up to its depth of them in flight, and each record is taken, in the order it was posted, as soon as its own bytes have
// landed (the reader publishes every read that lands). A record that was not posted is read when it is asked for. Whatever way a record
// came, a take hands out exactly the record's bytes in the file.
//
// A slot taken goes back with release(); it is used again once `reusable(slot)` says the caller's use of it is over (the copy out of it
// has run). A posted record that a take passes over, or that clear() drops, gives its slot back once its read has landed.
//
// One thread drives a stager (every member is for that thread).
#include "cache/file_reader.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace bfuzed {
struct StageRecord {
    int key = -1;          // the record's name (the expert's gid): what a take asks for
    uint64_t offset = 0;   // of its first byte in the file
    uint32_t bytes = 0;    // its length; file_read_span(offset, bytes) must fit in a slot
};

struct FileStagerStats {
    uint64_t posted = 0;         // records posted ahead
    uint64_t taken_posted = 0;   // takes served by a posted read
    uint64_t taken_direct = 0;   // takes of a record that was not posted (read when asked for)
    uint64_t dropped = 0;        // posted records that were never taken
    double wait_us = 0;          // time takes waited for bytes
};

class FileStager {
public:
    FileStager() = default;
    ~FileStager() { close(); }
    FileStager(const FileStager&) = delete;
    FileStager& operator=(const FileStager&) = delete;

    // `slots`: page-aligned buffers of `slot_bytes` each, owned by the caller and alive until close(); `depth`: reads in flight; `cached`:
    // through the OS file cache (see ModelFileReader). `reusable(slot)`: the caller's use of a released slot is over.
    bool open(const std::string& path, int depth, bool cached, std::vector<uint8_t*> slots, size_t slot_bytes, std::function<bool(int)> reusable,
              std::string& err);
    void close();   // drains the reads in flight: afterwards nothing lands in a slot
    bool is_open() const { return reader_.is_open(); }

    // Reads of these records, in the order they will be taken. They start as slots allow.
    void post(const StageRecord* recs, int n);
    // The bytes of `rec` (its first byte; the slot is `slot`), or nullptr with `err` when its read failed or nothing completed for
    // `timeout_s`. Posted records before it that were not taken are dropped. Waits for this record's read only.
    const uint8_t* take(const StageRecord& rec, int& slot, std::string& err, double timeout_s = 30.0);
    // The caller has queued its last use of the slot of a take.
    void release(int slot);
    // Drops every posted record that was not taken (a chunk of the prompt is done).
    void clear();

    int n_slots() const { return static_cast<int>(slots_.size()); }
    FileStagerStats stats() const { return st_; }
    const ModelFileReader& reader() const { return reader_; }

private:
    enum class Use : uint8_t { Free, Reading, Taken, Released, Dropped };
    struct Started {
        StageRecord rec;
        int slot = -1;
        uint64_t seq = 0;   // the read's place in the reader's submission order: it has landed once completed() > seq
    };
    static bool same(const StageRecord& a, const StageRecord& b) { return a.key == b.key && a.offset == b.offset && a.bytes == b.bytes; }
    void refresh();                                    // released slots whose use is over, dropped slots whose read landed: free again
    void start_into(int slot, const StageRecord& r);   // the read of `r` into `slot` (the next sequence number)
    void pump();                                       // starts posted reads into free slots
    void drop_started(size_t i);                       // started_[i] will not be taken
    bool wait_landed(uint64_t seq, double t_begin, double timeout_s, std::string& err);

    ModelFileReader reader_;
    std::vector<uint8_t*> slots_;
    size_t slot_bytes_ = 0;
    std::function<bool(int)> reusable_;
    std::vector<Use> use_;
    std::vector<uint64_t> slot_seq_;   // the last read into each slot
    std::deque<int> free_, released_;  // released_: in the order of release (the copies out of them finish in about that order)
    std::vector<int> dropped_;         // slots whose record was dropped while its read may still be in flight
    std::deque<StageRecord> pending_;  // posted, not started (no free slot yet)
    std::deque<Started> started_;      // posted and started, not taken, in posting order
    uint64_t next_seq_ = 0;
    FileStagerStats st_;
};

}  // namespace bfuzed
