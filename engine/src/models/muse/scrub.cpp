#include "models/muse/scrub.hpp"

#include "cache/range_reader.hpp"
#include "dense/on_card.hpp"
#include "weights/f16sum.hpp"
#include "platform/os.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <utility>

namespace bfuzed::muse {
namespace {
double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr double kPass = 60;                                  // seconds of a pass over a card while requests run: no more slices a second than that takes,
constexpr int kUsual = 250;                                   // unless somebody asks for more than so many
constexpr double kLeast = 0.125;                              // of a slice's time that a small tensor takes
constexpr uint64_t kRamSlice = 1u << 20;
constexpr uint64_t kLine = 64;                                // bytes that are written over together

// A sleep of a few milliseconds that does not last a tick of the system's clock, 15.6.
class Nap {
public:
#ifdef _WIN32
    Nap() : timer_(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)) {}
    ~Nap() { if (timer_) CloseHandle(timer_); }
    void operator()(double s) {
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(s * 1e7);       // units of 100 ns, from now
        if (timer_ && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_, INFINITE);
        else std::this_thread::sleep_for(std::chrono::duration<double>(s));
    }

private:
    HANDLE timer_;
#else
    void operator()(double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }
#endif
};

float of_bf16(uint16_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

}  // namespace

// ---- what the bytes have to be

uint32_t register_of(const void* bytes, size_t n) { return ~crc32c(bytes, n) ^ crcmath::shift(0xFFFFFFFFu, n); }

Checked as_stored(const std::string& file, const BFuzedDenseEntry& e, uint32_t sum) {
    Checked c;
    c.name = e.name;
    c.sum = sum;
    c.make = [file, at = e.file_offset, n = e.byte_len, sum](uint8_t* to, std::string& err) {
        RangeReader f;
        if (!f.open(file, err) || !f.read(at, to, n, err)) return false;
        if (crc32c(to, n) == sum) return true;
        err = "the file's copy does not have its checksum either";
        return false;
    };
    return c;
}

Checked as_floats(const Checked& stored, size_t n, float plus, const float* values, const float* card) {
    Checked c;
    c.name = stored.name;
    c.sum = crc32c(values, n * sizeof(float));
    c.stretch.push_back({n * sizeof(float), -1, reinterpret_cast<const uint8_t*>(card)});
    c.make = [stored = stored.make, n, plus](uint8_t* to, std::string& err) {
        std::vector<uint16_t> v(n);
        if (!stored(reinterpret_cast<uint8_t*>(v.data()), err)) return false;
        for (size_t i = 0; i < n; ++i) {
            const float x = of_bf16(v[i]) + plus;
            std::memcpy(to + i * sizeof x, &x, sizeof x);
        }
        return true;
    };
    return c;
}

Checked as_rope(int64_t positions, const float* values, const float* card) {
    Checked c;
    c.name = "rotary tables";
    c.sum = crc32c(values, rope_bytes(positions));
    c.stretch.push_back({rope_bytes(positions), -1, reinterpret_cast<const uint8_t*>(card)});
    c.make = [positions](uint8_t* to, std::string&) {
        std::vector<float> v(rope_bytes(positions) / sizeof(float));
        rope_tables(positions, v.data(), v.data() + 256 * kHeadDim);
        std::memcpy(to, v.data(), v.size() * sizeof(float));
        return true;
    };
    return c;
}

// ---- the check

struct WeightScrub::Damage {
    uint64_t bytes = 0, bits = 0, lines = 0;
    int64_t first = -1;                                       // in the tensor
    bool on_card = false, in_ram = false;
    std::string list;                                         // of the first ones: the byte, the bits that differ
};

std::unique_ptr<WeightScrub> WeightScrub::begin(std::shared_ptr<const Model> m, std::shared_ptr<const DrafterWeights> d, const ScrubOptions& o) {
    if (!o.enabled) return nullptr;
    std::string err;
    std::unique_ptr<WeightScrub> p = make(std::move(m), std::move(d), o, err);
    if (p) p->start();
    else if (!err.empty()) console::warn("The weights in memory are not checked: %s\n", console::reason(err));
    return p;
}

std::unique_ptr<WeightScrub> WeightScrub::make(std::shared_ptr<const Model> m, std::shared_ptr<const DrafterWeights> d, const ScrubOptions& o, std::string& err) {
    std::unique_ptr<WeightScrub> p(new WeightScrub);
    p->o_ = o;
    if (o.activity) p->work_ = o.activity;
    p->model_ = std::move(m);
    p->drafter_ = std::move(d);
    for (const Model* x = p->model_.get(); x; x = x->next().get())
        if (!p->add(x->checked(), x, x->device(), err)) return nullptr;
    if (p->drafter_ && !p->add(checked_of(*p->drafter_), nullptr, p->model_->device(), err)) return nullptr;
    return p->tensor_.empty() ? nullptr : std::move(p);
}

bool WeightScrub::add(const std::vector<Checked>& list, const Model* m, int device, std::string& err) {
    if (list.empty()) return true;
    size_t card = 0;
    while (card < card_.size() && card_[card].device != device) ++card;
    if (card == card_.size()) {
        const dense::OnCard on(device);
        Card& c = card_.emplace_back();
        c.device = device;
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (!gpu_crc_init(err)) return false;
        cudaStreamSynchronize(nullptr);                       // its tables: no other stream waits for the default one
        if (cudaStreamCreateWithPriority(&c.s, cudaStreamNonBlocking, least) != cudaSuccess || cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess ||
            cudaMalloc(&c.out, sizeof *c.out) != cudaSuccess || cudaHostAlloc(&c.host, sizeof *c.host, cudaHostAllocDefault) != cudaSuccess) {
            err = "no stream or no memory on card " + std::to_string(device);
            return false;
        }
    }
    for (const Checked& w : list) {
        Tensor t;
        t.what = &w;
        t.model = m;
        t.card = card;
        t.clean = seconds();
        for (size_t i = 0; i < w.stretch.size(); ++i) {
            const Stretch& s = w.stretch[i];
            const bool nowhere = s.part < 0 && !s.at;
            t.bytes += s.bytes;
            t.reg.push_back(s.reg);
            t.read.push_back(nowhere);
            if (!nowhere && s.bytes) item_.push_back({tensor_.size(), i});
        }
        tensor_.push_back(std::move(t));
    }
    return true;
}

WeightScrub::~WeightScrub() {
    stop_ = true;
    work_->wake();
    if (thread_.joinable()) {
        thread_.join();
        if (stats_.dense_bytes + stats_.ram_bytes) say(summary());
    }
    for (Card& c : card_) {
        const dense::OnCard on(c.device);
        if (c.s) cudaStreamSynchronize(c.s), cudaStreamDestroy(c.s);
        if (c.done) cudaEventDestroy(c.done);
        if (c.out) cudaFree(c.out);
        if (c.host) cudaFreeHost(c.host);
    }
}

void WeightScrub::start() {
    if (thread_.joinable()) return;
    thread_ = std::thread([this] {
        try {
            run();
        } catch (const std::exception& e) {                   // no memory for a repair, say: the check ends, not the engine
            broken_ = e.what();
        }
        if (!broken_.empty()) say("scrub: the check has ended: " + broken_);
        ended_ = true;
        work_->wake();
    });
}

bool WeightScrub::verify() {
    if (!thread_.joinable() || ended_) return true;
    const uint64_t before = on_card_, ask = ++asked_;
    work_->wake();
    work_->wait([&] { return answered_ >= ask || ended_; });
    return on_card_ == before && broken_.empty();
}

void BehindRest::begin(const std::vector<dense::Stage>& cards, std::function<void()> wake) {
    std::vector<int> devices;
    for (const dense::Stage& s : cards) devices.push_back(s.device);
    rest_ = std::make_unique<AfterRest>(devices, std::move(wake));
}

bool BehindRest::go_on(WeightScrub* scrub) {
    std::string why;
    if (!lost_.empty() || !rest_) return lost_.empty();
    if (!rest_->cards_answer(why)) lost_ = card_gone(why);
    else if (rest_->slept() && scrub) {
        const double t0 = seconds();
        if (scrub->verify()) console::detail("  the computer has slept: all weights in memory are as they were (compared in %.1f s)\n", seconds() - t0);
        else lost_ = card_emptied("a part of the model is not what it was");
    }
    return lost_.empty();
}

void WeightScrub::run() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;                                                          // the engine captures graphs meanwhile
    cudaThreadExchangeStreamCaptureMode(&mode);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    Nap nap;
    work_->wait([this] { return stop_.load(); }, kScrubBehind);                                                         // behind the kernels of a first request
    for (const Item& i : item_) (lies(i, kRam) ? ram_ : card_[tensor_[i.tensor].card].at).all += tensor_[i.tensor].what->stretch[i.stretch].bytes;
    const double slice = 1.0 / o_.gpu_slices_per_s;
    while (!stop_ && broken_.empty()) {
        if (const uint64_t ask = asked_; ask != answered_) {
            const uint64_t before = on_card_;
            for (Tensor& t : tensor_) {
                if (stop_ || !read(t) || on_card_ != before) break;                                                     // one is enough: then the card has lost its memory
                look(t);
            }
            for (Card& c : card_) c.at = Cursor{0, 0, 0, 0, c.at.all, 0, c.at.pass};
            ram_ = Cursor{0, 0, 0, 0, ram_.all, 0, ram_.pass};
            answered_ = ask;
            work_->wake();
            continue;
        }
        const bool working = work_->working();
        const uint64_t begun = work_->begun();
        double due = seconds() + 0.05;
        bool rests = true;
        const auto turn = [&](Cursor& k, int place) {
            const double now = seconds();
            if (!k.pass.due(*work_, k.read, now)) return;
            if (!working) k.due = std::min(k.due, now);
            if (now >= k.due) {
                const double n = static_cast<double>(step(k, place)), all = std::max(n, static_cast<double>(k.all));
                if (n == 0 && !working) { k.pass.work = begun; return; }                                                // nothing lies there
                double pace = o_.ram_pass_seconds * n / all;
                if (place != kRam) pace = std::max(n / o_.dense_slice_bytes, kLeast) * (o_.gpu_slices_per_s <= kUsual ? std::max(slice, kPass * o_.dense_slice_bytes / all) : slice);
                if (!working) pace = place == kRam ? pace / kScrubRestSpeed : 0;                                        // nobody waits for a card: one slice behind the other, the sooner it can rest
                k.due = n > 0 ? std::max(k.due, now - kScrubLate) + pace : now + 1;
            }
            rests = false;
            due = std::min(due, k.due);
        };
        for (size_t c = 0; c < card_.size(); ++c) turn(card_[c].at, static_cast<int>(c));
        turn(ram_, kRam);
        if (rests && broken_.empty()) {
            for (Card& c : card_) c.at.pass.work = begun;
            ram_.pass.work = begun;
            if (o_.wake) o_.wake();
            work_->wait([&] { return stop_ || work_->begun() != begun || asked_ != answered_; });
            work_->wait([&] { return stop_ || !work_->working(); }, kScrubBehind);                                      // the first request behind a rest has the engine for itself for a moment
        } else if (const double left = due - seconds(); left > 0) {
            nap(left);
        }
    }
}

bool WeightScrub::lies(const Item& i, int place) const {
    const Tensor& t = tensor_[i.tensor];
    const auto lock = still(t);
    const bool ram = spot(t, t.what->stretch[i.stretch]).ram;
    return place == kRam ? ram : !ram && t.card == static_cast<size_t>(place);
}

void WeightScrub::next(Cursor& k, int place) {
    k.off = 0, k.reg = 0;
    if (++k.item < item_.size()) return;
    k.item = 0;
    if (!k.read) return;
    k.all = k.read;
    const std::lock_guard<std::mutex> lock(counting_);
    ++(place == kRam ? stats_.ram_passes : stats_.dense_passes);
    (place == kRam ? stats_.ram_pass_s : stats_.dense_pass_s) = seconds() - k.pass.since;
    k.read = 0;
}

uint64_t WeightScrub::step(Cursor& k, int place) {
    for (size_t looked = 0; !k.off && !lies(item_[k.item], place); next(k, place))
        if (++looked > item_.size()) return 0;
    const Item i = item_[k.item];
    Tensor& t = tensor_[i.tensor];
    const Stretch& s = t.what->stretch[i.stretch];
    const uint64_t n = std::min<uint64_t>(place == kRam ? kRamSlice : o_.dense_slice_bytes, s.bytes - k.off);
    if (!k.read) k.pass.begin(*work_, seconds());
    uint32_t reg = 0;
    {
        const auto lock = still(t);
        if (!read(t, spot(t, s), k.off, n, reg)) return 0;
    }
    k.reg ^= crcmath::shift(reg, s.bytes - k.off - n);
    k.off += n;
    k.read += n;
    {
        const std::lock_guard<std::mutex> lock(counting_);
        (place == kRam ? stats_.ram_bytes : stats_.dense_bytes) += n;
    }
    if (k.off < s.bytes) return n;
    t.reg[i.stretch] = k.reg;
    t.read[i.stretch] = 1;
    do next(k, place); while (k.read && !lies(item_[k.item], place));                                                   // a pass ends with its last slice
    if (std::all_of(t.read.begin(), t.read.end(), [](char r) { return r != 0; })) look(t);
    return n;
}

bool WeightScrub::wait(Card& c) {
    cudaError_t e = cudaEventRecord(c.done, c.s);
    if (e == cudaSuccess) e = cudaEventSynchronize(c.done);
    if (e != cudaSuccess) broken_ = std::string("card ") + std::to_string(c.device) + ": " + cudaGetErrorString(e);
    return e == cudaSuccess;
}

bool WeightScrub::read(const Tensor& t, const Spot& p, uint64_t off, uint64_t n, uint32_t& reg) {
    if (p.ram) { reg = register_of(p.at + off, n); return true; }
    Card& c = card_[t.card];
    const dense::OnCard on(c.device);
    gpu_crc_range(p.at + off, n, o_.gpu_blocks, c.out, c.s);
    cudaMemcpyAsync(c.host, c.out, sizeof *c.out, cudaMemcpyDeviceToHost, c.s);
    if (!wait(c)) return false;
    reg = c.host->reg;
    return true;
}

bool WeightScrub::read(Tensor& t) {
    for (size_t i = 0; i < t.reg.size(); ++i) {
        const Stretch& s = t.what->stretch[i];
        if (s.part < 0 && !s.at) continue;
        uint32_t all = 0, reg = 0;
        for (uint64_t off = 0, n = 0; off < s.bytes; off += n) {
            n = std::min<uint64_t>(o_.dense_slice_bytes, s.bytes - off);
            const auto lock = still(t);
            if (!read(t, spot(t, s), off, n, reg)) return false;
            all ^= crcmath::shift(reg, s.bytes - off - n);
        }
        t.reg[i] = all;
        t.read[i] = 1;
    }
    return true;
}

uint32_t WeightScrub::sum(const Tensor& t) const {
    uint32_t all = 0;
    uint64_t behind = t.bytes;
    for (size_t i = 0; i < t.reg.size(); ++i) behind -= t.what->stretch[i].bytes, all ^= crcmath::shift(t.reg[i], behind);
    return ~crcmath::reg_from_raw0(all, t.bytes);
}

void WeightScrub::look(Tensor& t) {
    const uint32_t first = sum(t);
    if (first == t.what->sum) { t.clean = seconds(); return; }
    if (t.given_up) return;
    const std::vector<uint32_t> before = t.reg;
    if (!read(t)) return;
    const bool healed = right(t);
    Damage d;
    std::string why;
    if (healed) {
        for (size_t i = 0; i < before.size(); ++i) {
            const auto lock = still(t);
            if (before[i] != t.reg[i]) (spot(t, t.what->stretch[i]).ram ? d.in_ram : d.on_card) = true;
        }
    } else {
        const std::unique_ptr<uint8_t[]> good(new (std::nothrow) uint8_t[t.bytes]);
        if (!good) why = "there is no RAM for the file's copy";
        else if (t.what->make(good.get(), why)) {
            if (!mend(t, good.get(), d) || !read(t)) why = broken_;
            else if (!right(t)) why = "it still fails its CRC";
            t.given_up = !why.empty();
        } else {
            t.given_up = true;
        }
    }
    if (!healed && (d.on_card || !d.in_ram)) ++on_card_;
    uint64_t id = 0;
    {
        const std::lock_guard<std::mutex> lock(counting_);
        id = ++stats_.events;
        if (healed) ++stats_.transient, ++stats_.events_transient;
        else ++stats_.mismatches, ++(why.empty() ? stats_.repairs : stats_.unrepaired);
    }
    char line[700];
    const std::string card = "VRAM card " + std::to_string(card_[t.card].device);
    std::string s = "scrub EVENT #" + std::to_string(id) + " tier=" + (d.on_card && d.in_ram ? card + " and RAM" : d.on_card ? card : d.in_ram ? "RAM" : "unknown") + " dense tensor '" + t.what->name + "'";
    if (d.bytes) {
        std::snprintf(line, sizeof line, " first_byte=%lld bytes=%llu bits=%llu lines64=%llu diffs=[%s]", static_cast<long long>(d.first), static_cast<unsigned long long>(d.bytes), static_cast<unsigned long long>(d.bits),
                      static_cast<unsigned long long>(d.lines), d.list.c_str());
        s += line;
    } else {
        s += " diff=n/a";
    }
    std::snprintf(line, sizeof line, healed ? " persistent=no (the first read gave CRC %08x, the re-read %08x as expected)" : " persistent=yes (CRC %08x instead of %08x, also at the full re-read)", first, t.what->sum);
    s += line;
    const char* const used = !t.model ? "yes (by the drafter alone: no reply depends on it" : t.what->stretch[0].ram ? "perhaps (a window reads the rows of its tokens" : "yes (every window reads it";
    std::snprintf(line, sizeof line, " used_since_clean=%s; it was right %.0f s ago)", used, seconds() - t.clean);
    s += line;
    s += healed ? " repair=none needed (the copy is right again; it is NOT known why it differed at the first read)" : why.empty() ? " repair=done (the file's bytes written in place, CRC verified)" : " repair=NO (" + why + ")";
    say(s);
    if (!o_.on_event && !healed) {
        if (why.empty()) console::warn("A damaged weight in memory was repaired from the model file; if it repeats, test the RAM\n");
        else console::problem("A damaged weight in memory could not be repaired (%s): load the model again; if it repeats, test the RAM\n", console::reason(why));
    }
    if (healed || why.empty()) t.clean = seconds();
    if (o_.wake) o_.wake();
}

bool WeightScrub::mend(Tensor& t, const uint8_t* good, Damage& d) {
    Card& c = card_[t.card];
    const dense::OnCard on(c.device);
    std::vector<uint8_t> copy;                                // of a slice of the card
    uint64_t from = 0;
    for (const Stretch& s : t.what->stretch) {
        const uint64_t begins = std::exchange(from, from + s.bytes);
        if (s.part < 0 && !s.at) continue;
        for (uint64_t off = 0, n = 0; off < s.bytes; off += n) {
            n = std::min<uint64_t>(o_.dense_slice_bytes, s.bytes - off);
            const uint8_t* const want = good + begins + off;
            const auto lock = still(t);
            const Spot p = spot(t, s);
            uint32_t reg = 0;
            if (!read(t, p, off, n, reg)) return false;
            if (reg == register_of(want, n)) continue;
            const uint8_t* has = p.at + off;
            if (!p.ram) {
                copy.resize(n);
                cudaMemcpyAsync(copy.data(), has, n, cudaMemcpyDeviceToHost, c.s);
                if (!wait(c)) return false;
                has = copy.data();
            }
            for (uint64_t at = 0; at < n; at += kLine) {
                const uint64_t m = std::min(kLine, n - at);
                if (!std::memcmp(has + at, want + at, m)) continue;
                for (uint64_t i = at; i < at + m; ++i) {
                    const uint8_t x = has[i] ^ want[i];
                    if (!x) continue;
                    if (d.first < 0) d.first = static_cast<int64_t>(begins + off + i);
                    if (d.bytes++ < 8) {
                        char one[40];
                        std::snprintf(one, sizeof one, "%s%llu:%02x", d.list.empty() ? "" : " ", static_cast<unsigned long long>(begins + off + i), x);
                        d.list += one;
                    } else if (d.bytes == 9) {
                        d.list += " ...";
                    }
                    d.bits += static_cast<uint64_t>(std::popcount(x));
                }
                ++d.lines;
                (p.ram ? d.in_ram : d.on_card) = true;
                if (p.ram) std::memcpy(p.at + off + at, want + at, m);
                else cudaMemcpyAsync(p.at + off + at, want + at, m, cudaMemcpyHostToDevice, c.s);
            }
            if (!p.ram && !wait(c)) return false;
        }
    }
    return true;
}

void WeightScrub::say(const std::string& line) const {
    if (o_.on_event) o_.on_event(line);
    else console::detail("%s\n", console::ours(line));
}

ScrubStats WeightScrub::stats() const {
    const std::lock_guard<std::mutex> lock(counting_);
    return stats_;
}

std::string WeightScrub::summary() const {
    const ScrubStats s = stats();
    char line[400];
    std::snprintf(line, sizeof line, "scrub: passes %llu/%llu, events %llu, repaired %llu, unrepaired %llu | RAM %.1f GB, dense weights in VRAM %.1f GB; the last pass %.0f s and %.0f s; transient %llu%s",
                  static_cast<unsigned long long>(s.ram_passes), static_cast<unsigned long long>(s.dense_passes), static_cast<unsigned long long>(s.events), static_cast<unsigned long long>(s.repairs),
                  static_cast<unsigned long long>(s.unrepaired), static_cast<double>(s.ram_bytes) / 1e9, static_cast<double>(s.dense_bytes) / 1e9, s.ram_pass_s, s.dense_pass_s, static_cast<unsigned long long>(s.transient),
                  s.events ? "  *** MEMORY CORRUPTION WAS DETECTED ***" : "");
    return line;
}

}  // namespace bfuzed::muse
