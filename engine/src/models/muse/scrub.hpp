#pragma once
// Finds weights that have changed in memory while the engine runs, and puts them right from the file: what memory/integrity_scrub.hpp does for the model with experts, for a dense one. RAM without ECC
// flips a bit now and then, and a lossless model keeps ten gigabytes there for days. The kernel, the arithmetic of checksums, the options and the words of the log are that one's.
//
//   * One thread reads all tensors of the model and of the drafter (checked.hpp), over and over: on every card in short, wide slices on a stream of its own, in RAM by itself. A tensor whose bytes do not have
//     its sum is read once more.
//   * Then it comes from the file, with its checksum, and where memory has other bytes it gets the file's while windows go on: a kernel that reads there sees the old bytes or the new ones, and the new ones are
//     right. One line of the log says what it was.
//   * Every window reads all weights, so replies since a tensor was last found right may have suffered. While requests run a pass over a card takes a minute, and so does one over RAM. Behind the last request the
//     pass is finished, quickly, and nothing is read any more until the next one (ScrubPass).
//   * Low planes change places while the engine runs (Model::give_back). Every slice asks for the address anew and nothing moves under it, so a stretch that moves between two slices is read on in its new
//     place, damage and all.
#include "memory/after_rest.hpp"
#include "memory/integrity_scrub.hpp"
#include "models/muse/checked.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/model.hpp"
#include "serve/engine_port.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bfuzed::muse {
// What wakes the engine's thread, for the check's thread: the server gives it and takes it away while both run.
class Waker {
public:
    void set(std::function<void()> f) { const std::lock_guard<std::mutex> lock(m_); f_ = std::move(f); }
    void operator()() { const std::lock_guard<std::mutex> lock(m_); if (f_) f_(); }

private:
    std::mutex m_;
    std::function<void()> f_;
};

class WeightScrub;

// Before an engine goes on that has rested (memory/after_rest.hpp).
class BehindRest {
public:
    void begin(const std::vector<dense::Stage>& cards, std::function<void()> wake);
    bool go_on(WeightScrub* scrub);                           // no request runs. False: lost()
    const std::string& lost() const { return lost_; }         // a finished sentence, or empty

private:
    std::unique_ptr<AfterRest> rest_;
    std::string lost_;
};

class WeightScrub {
public:
    // The check of this model, on all its cards, and of the drafter beside it (or null), under way: the thread begins two seconds later, behind the kernels of a first request. Null when it is off, when
    // there are no checksums, or when it cannot be (said on stderr: the engine runs without).
    static std::unique_ptr<WeightScrub> begin(std::shared_ptr<const Model> m, std::shared_ptr<const DrafterWeights> d, const ScrubOptions& o);
    static std::unique_ptr<WeightScrub> make(std::shared_ptr<const Model> m, std::shared_ptr<const DrafterWeights> d, const ScrubOptions& o, std::string& err);         // without the thread
    ~WeightScrub();                                           // ends the thread; its summary goes to the log
    WeightScrub(const WeightScrub&) = delete;
    WeightScrub& operator=(const WeightScrub&) = delete;

    void start();
    // Everything once, as fast as it goes, while no request runs: the computer has slept, say. False: something on a card was not what it had to be, so nothing there can be trusted, conversations neither.
    bool verify();
    ScrubStats stats() const;                                 // ram_*, dense_* (the cards), mismatches, transient, events, repairs, unrepaired
    std::string summary() const;

private:
    struct Tensor {
        const Checked* what = nullptr;
        const Model* model = nullptr;                         // that has its parts; null: none of them moves
        size_t card = 0;
        uint64_t bytes = 0;
        std::vector<uint32_t> reg;                            // [stretch]: as read last
        std::vector<char> read;                               // [stretch]
        double clean = 0;                                     // when it was last found right
        bool given_up = false;                                // it cannot be put right: said once
    };
    struct Item { size_t tensor, stretch; };
    struct Cursor {
        size_t item = 0;
        uint64_t off = 0;                                     // in the stretch, up to where `reg` has it
        uint32_t reg = 0;
        uint64_t read = 0, all = 0;                           // bytes in this pass, in a whole one
        double due = 0;                                       // seconds: the next slice
        ScrubPass pass;
    };
    struct Card {
        int device = 0;
        cudaStream_t s = nullptr;
        cudaEvent_t done = nullptr;
        GpuCrcResult *out = nullptr, *host = nullptr;         // on the card, pinned
        Cursor at;
    };
    struct Damage;
    static constexpr int kRam = -1;                           // in the place of a card

    WeightScrub() = default;
    bool add(const std::vector<Checked>& list, const Model* m, int device, std::string& err);
    void run();
    uint64_t step(Cursor& k, int place);                      // the next slice of what lies there, one pass at a time; its bytes, 0: there is nothing
    void next(Cursor& k, int place);
    bool lies(const Item& i, int place) const;
    std::unique_lock<std::mutex> still(const Tensor& t) const { return t.model ? t.model->still() : std::unique_lock<std::mutex>(); }
    static Spot spot(const Tensor& t, const Stretch& s) { return s.part < 0 ? Spot{const_cast<uint8_t*>(s.at), s.ram} : t.model->where(s.part); }
    bool wait(Card& c);
    bool read(const Tensor& t, const Spot& p, uint64_t off, uint64_t n, uint32_t& reg);                                 // the register of a slice. The caller keeps the spot still
    bool read(Tensor& t);                                     // all of it, at once
    uint32_t sum(const Tensor& t) const;                      // of what was read
    bool right(const Tensor& t) const { return sum(t) == t.what->sum; }
    void look(Tensor& t);                                     // all its stretches have been read: are they right? If not, they will be
    bool mend(Tensor& t, const uint8_t* good, Damage& d);     // the file's bytes where memory has others
    void say(const std::string& line) const;

    ScrubOptions o_;
    std::shared_ptr<const Model> model_;
    std::shared_ptr<const DrafterWeights> drafter_;
    std::vector<Tensor> tensor_;
    std::vector<Item> item_;                                  // all stretches that lie somewhere
    std::vector<Card> card_;
    Cursor ram_;
    std::string broken_;                                      // a call that a card has refused: the check ends

    mutable std::mutex counting_;
    ScrubStats stats_;
    std::thread thread_;
    std::atomic<bool> stop_{false}, ended_{false};
    std::atomic<uint64_t> asked_{0}, answered_{0};            // verify()
    std::atomic<uint64_t> on_card_{0};                        // tensors that were damaged there
    Activity always_;                                         // of a caller that says nothing about it: requests run
    Activity* work_ = &always_;
};

// Both ports say the same about their model and its check (port.cpp).
MemoryRow memory_of(const Model& model);
HealthRow health_of(const WeightScrub& scrub, PassClock& clock);

}  // namespace bfuzed::muse
