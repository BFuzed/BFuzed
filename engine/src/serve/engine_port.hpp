#pragma once
// The engine as the server sees it: jobs go in, committed tokens come out through a sink. All calls are made on the engine thread.
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <chrono>
#include <cstring>
#include <memory>

#include "embed_pooling.hpp"
#include "prefill/media_prompt.hpp"
#include "runtime/logprobs.hpp"
#include "sampler.hpp"

namespace bfuzed {
class TokenGuard;   // serve/token_guard.hpp

inline constexpr int kMaxTopLogprobs = 20;

// Log probability data of one emitted token under the model's raw distribution (before temperature, penalties and masks).
struct LogprobRow {
    float logprob = 0.0f;
    int n_top = 0;
    int32_t top_id[kMaxTopLogprobs] = {};
    float top_logprob[kMaxTopLogprobs] = {};
};

// A log-probability record of the engine (runtime/logprobs.hpp: the pick's log probability, the row's log-sum-exp, then (id bits, log probability)
// pairs of the likeliest tokens) as a LogprobRow with `top` candidates.
inline void logprob_row_from_record(const float* rec, int top, LogprobRow& out) {
    out.logprob = rec[0];
    out.n_top = 0;
    for (int k = 0; k < top && k < kMaxTopLogprobs; ++k) {
        int32_t id;
        std::memcpy(&id, &rec[2 + 2 * k], sizeof(id));
        if (id < 0) break;
        out.top_id[out.n_top] = id;
        out.top_logprob[out.n_top] = rec[3 + 2 * k];
        ++out.n_top;
    }
}

struct TokenSink {
    virtual ~TokenSink() = default;
    // `n` committed tokens of one request, in order; lp is null or has n rows. Return false to end the request (a stop string was hit, the
    // client is gone).
    virtual bool on_tokens(const int32_t* tok, int n, const LogprobRow* lp) = 0;
};

struct GenJob {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    std::shared_ptr<MediaPrompt> media;      // the pictures of the prompt (null: text only); resolved on the engine thread
    SamplingParams sampling;
    int max_new = 0;
    const int32_t* stop_ids = nullptr;       // device stop tokens (end of turn)
    int n_stop = 0;
    TokenGuard* guard = nullptr;             // null: unconstrained
    int logprob_top = -1;                    // -1 off, 0..kMaxTopLogprobs
    TokenSink* sink = nullptr;
    const std::atomic<bool>* cancel = nullptr;
};

// Why a request waits in the queue although the engine is running (the first resource its admission found missing).
enum class AdmitBlock : int {
    None = 0,
    Slots = 1,   // every sequence slot is busy (or a request that needs an idle engine waits for it)
    Vram = 2,    // the pool slots (indexer, Hot-KV, state) of the request do not fit next to what the running requests are promised
    Ram = 3      // its cold KV does not fit in the pinned RAM the plan reserves for it
};
inline const char* admit_block_name(AdmitBlock b) {
    switch (b) {
        case AdmitBlock::Slots: return "slots";
        case AdmitBlock::Vram: return "vram";
        case AdmitBlock::Ram: return "ram";
        default: return "";
    }
}

struct JobEnd {
    uint64_t id = 0;
    bool hit_stop = false;                   // ended by a stop token
    bool cancelled = false;
    bool failed = false;
    bool retry = false;                      // not failed and not finished: the request could not get its memory and nothing of it was sent; it goes back to the queue
    std::string err;
    bool again = false;                      // failed, and only because this engine ends: another one can do it from the start (what has written a token already cannot)
    int prompt_tokens = 0;
    int cached_tokens = 0;                   // prompt tokens served from the prefix cache
    int completion_tokens = 0;
    uint64_t drafted = 0, kept = 0;          // tokens that drafts (of a draft model, or copied) had put into its windows, and those of them that the reply took; 0: none, or the engine does not count them
};

// One request slot: what it is doing now.
struct SlotRow {
    int id = 0;
    bool busy = false;
    uint64_t job = 0;                        // the request's job id (0: none)
    int prompt_tokens = 0;
    int known_tokens = 0;                    // of the prompt: found in the slot or in the prompt cache, not read again
    int read_tokens = -1;                    // of the prompt so far, the known ones included; -1: the engine does not say
    int generated_tokens = 0;
};

// Where the engine's memory lies, in bytes.
struct MemoryRow {
    struct Card {
        std::string bus;                     // its PCI address, as the driver writes it
        uint64_t weights = 0;
        uint64_t conversations = 0;          // those that run or keep their slot
        uint64_t process = 0;                // all that this process holds there, as the system counts it; 0: it does not say
    };
    std::vector<Card> cards;                 // the main one first
    uint64_t weights_ram = 0, conversations_ram = 0;
    uint64_t weights_file = 0;               // read from the model file when they are needed
};
// The check of the weights in memory.
struct HealthRow {
    bool on = false;
    double last_pass = -1.0;                 // seconds since a pass over all weights ended; < 0: none has yet
    uint64_t passes = 0, repaired = 0, damaged = 0;                                      // damaged: they could not be repaired
};

// When the number of passes last changed.
class PassClock {
public:
    double since(uint64_t passes) {          // seconds; < 0: none has ended yet
        const auto now = std::chrono::steady_clock::now();
        if (passes != seen_) seen_ = passes, at_ = now;
        return seen_ ? std::chrono::duration<double>(now - at_).count() : -1.0;
    }

private:
    uint64_t seen_ = 0;
    std::chrono::steady_clock::time_point at_;
};

struct PortInfo {
    int slots = 1;
    int active = 0;
    std::vector<SlotRow> slot_rows;          // one row per slot, in slot order
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    uint64_t prefix_hits_memory = 0;
    uint64_t prefix_hits_disk = 0;
    bool prefix_ram_on = false, prefix_disk_on = false;   // which tiers of the prefix cache exist
    uint64_t prefix_ram_hits = 0, prefix_ram_bytes = 0, prefix_ram_entries = 0, prefix_ram_budget = 0;   // the RAM tier: restores, bytes held, resumable points, byte budget
    uint64_t prefix_disk_bytes = 0, prefix_disk_entries = 0, prefix_disk_budget = 0;   // the disk tier: bytes held, resumable points, byte budget
    uint64_t prefix_disk_written_bytes = 0;   // every byte written to the disk tier's files since the server started
    uint64_t prefix_captured = 0, prefix_demoted = 0, prefix_superseded = 0, prefix_flushed = 0, prefix_dropped = 0;   // points: captured, RAM -> disk, replaced by a longer one, RAM -> disk at shutdown, lost
    uint64_t grammar_refusals = 0;
    double grammar_mask_seconds = 0.0;
    // admission: the pool slots and the cold-KV RAM the requests that run are promised, against what is free
    int kv_pool_free_slots = 0;              // pool slots that can still be granted
    int kv_pool_promised_slots = 0;          // slots the running requests will still take (their whole request is reserved at admission)
    int kv_pool_reclaimable_slots = 0;       // slots of parked conversations (given back when a request needs them)
    uint64_t cold_kv_budget_bytes = 0;       // pinned RAM the plan reserves for cold KV (0: none or unbounded)
    uint64_t cold_kv_yield_bytes = 0;        // RAM the engine gives back from its optional copies for cold KV, on top of that reserve
    uint64_t cold_kv_promised_bytes = 0;     // cold KV the running requests are promised
};

class EnginePort {
public:
    virtual ~EnginePort() = default;
    virtual int slots() const = 0;
    virtual bool can_admit(const GenJob& job) const = 0;
    // Like can_admit, and says which resource is missing when the answer is no.
    virtual AdmitBlock admit_check(const GenJob& job) const { return can_admit(job) ? AdmitBlock::None : AdmitBlock::Slots; }
    // After admit() returned false: the job was not started because the memory it needs is held by other running requests, and it may be offered
    // again once one of them has finished, or (nothing runs) because the machine cannot give it now: it is offered again when admit_check stops
    // saying Ram (nothing of it is left behind either way). False: it failed for good.
    virtual bool admit_retryable() const { return false; }
    // Takes a job (the prefill may run here). False with `err`: the job is not running and nothing of it is left behind.
    virtual bool admit(GenJob job, std::string& err) = 0;
    // One scheduling round. Appends finished jobs. Returns false when nothing is active.
    virtual bool step(std::vector<JobEnd>& finished) = 0;
    virtual void cancel(uint64_t id) = 0;
    virtual PortInfo info() const = 0;
    // For whoever looks after the server; asked at most once a second, between two steps. Engine thread only.
    virtual MemoryRow memory() const { return {}; }
    virtual HealthRow health() const { return {}; }
    // Conversations that only wait for their next message give their slot back (to the prompt cache, where there is one). Engine thread only.
    virtual void let_go() {}
    // The engine loop gives the port a function that publishes the port's state (the status and the metrics read it): a step that runs for a long time
    // (a solo generation, a long prefill) calls it now and then, so the numbers are not those of the last step. Engine thread only.
    virtual void set_progress(std::function<void()> publish) { (void)publish; }
    // A question that says yes from the moment the server stops: a step that would run for a long time (a solo generation) pauses then, as it does for another request. The engine loop cancels
    // what still runs and steps until nothing is active. Engine thread only; empty again when the loop has ended.
    virtual void set_stop(std::function<bool()> asked) { (void)asked; }
    // The pooled, L2-normalised embedding of one token sequence (prefill only). Called only while no request is running: it uses the engine's own sequence.
    virtual bool embed(const std::vector<int32_t>& tokens, EmbedPooling pooling, std::vector<float>& out, std::string& err) {
        (void)tokens; (void)pooling; (void)out;
        err = "this engine cannot compute embeddings";
        return false;
    }
    // The same for several texts, each vector handed to `take` in the order of `texts` as soon as it is there: an engine that can reads several texts at a time. `go_on` is asked before a text, and now and then while a
    // long one is read, with how many tokens behind the last vector have been read: it says no when nobody wants the rest any more, and then this returns true. False with `err`: the text that comes next could not be read.
    virtual bool embed_all(const std::vector<std::vector<int32_t>>& texts, EmbedPooling pooling, const std::function<void(std::vector<float>&&)>& take, const std::function<bool(int read)>& go_on, std::string& err) {
        for (const std::vector<int32_t>& text : texts) {
            std::vector<float> v;
            if (!go_on(0)) return true;
            if (!embed(text, pooling, v, err)) return false;
            take(std::move(v));
        }
        return true;
    }
    // Called by the engine loop when nothing runs and nothing is queued that could run, once behind the last request and once behind every wake-up: what the engine does at a quiescent point (a pending memory resize, a
    // damaged weight), and then it rests. In how many seconds it wants to be asked again although nothing has happened; < 0: not before something does.
    virtual double idle() { return -1; }
    // The engine cannot go on, only be started again: its card does not answer any more, or has lost its memory while the computer slept. A finished sentence; empty: all is well. The loop looks behind admit(), step()
    // and idle().
    virtual const std::string& lost() const { static const std::string none; return none; }
    // The loop hands over what wakes it, for the engine's threads that leave work for idle(): from any thread, as often as they like. Empty again when the loop has ended.
    virtual void set_wake(std::function<void()> wake) { (void)wake; }
};

}  // namespace bfuzed
