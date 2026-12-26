#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "platform/os.hpp"

#include "expert_cache.hpp"
#include "memory/card_free.hpp"
#include "memory/vmm.hpp"
#include "config/engine_config.hpp"
#include "cache/pool_state.hpp"
#include "cache/load_progress.hpp"
#include "cache/ram_retire.hpp"
#include "cache/record_reader.hpp"
#include "cache/tensor_walk.hpp"
#include "memory/locked_ram.hpp"
#include "per_device.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <limits>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#include <intrin.h>
#else
#include <immintrin.h>
#endif
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------
// Expert routing profile
// ---------------------------------------------------------------------------------------------------------------------
namespace {
// A short sleep that does not depend on the global timer resolution: on Windows a plain 1 ms sleep can take a whole timer tick
// (15.6 ms), which is a stall for whoever waits on the thread that sleeps. A per-thread high-resolution waitable timer instead.
void precise_sleep_ms(double ms) {
#ifdef _WIN32
    static thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    LARGE_INTEGER due;
    due.QuadPart = -static_cast<LONGLONG>(ms * 10000.0);   // 100 ns units, relative
    if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) { WaitForSingleObject(timer, INFINITE); return; }
#endif
    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long long>(ms * 1000.0)));
}

std::string g_profile_path;      // "" = default location, "none" = disabled
struct RoutingProfile {
    int nl = 0;
    std::vector<uint32_t> cnt;   // [nl][256]
    std::string path;
};

bool read_profile(const std::string& path, RoutingProfile& pr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    uint32_t hdr[3];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "F16PROF1", 8) == 0 && std::fread(hdr, 4, 3, f) == 3 &&
              hdr[1] == static_cast<uint32_t>(kNumExperts) && hdr[0] >= 1 && hdr[0] <= 64;
    if (ok) {
        pr.nl = static_cast<int>(hdr[0]);
        pr.cnt.resize(static_cast<size_t>(pr.nl) * kNumExperts);
        ok = std::fread(pr.cnt.data(), 4, pr.cnt.size(), f) == pr.cnt.size();
    }
    std::fclose(f);
    pr.path = path;
    return ok;
}

bool locate_profile(RoutingProfile& pr) {
    if (g_profile_path == "none") return false;
    if (!g_profile_path.empty()) {
        if (read_profile(g_profile_path, pr)) return true;
        console::detail("  [profile] cannot read expert profile '%s' (using the uniform placement)\n", g_profile_path.c_str());
        return false;
    }
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    std::string d(exe);
    size_t sl = d.find_last_of("\\/");
    d = (sl == std::string::npos) ? std::string(".") : d.substr(0, sl);
    // next to the executable (a package: <dir>\data), then in its parent directory (the source tree: engine\..\data); the current directory is the last resort
#ifdef _WIN32
    return read_profile(d + "\\data\\profiles\\qwen4_35b.prof", pr) || read_profile(d + "\\..\\data\\profiles\\qwen4_35b.prof", pr) ||
           read_profile("data\\profiles\\qwen4_35b.prof", pr);
#else
    return read_profile(d + "/data/profiles/qwen4_35b.prof", pr) || read_profile(d + "/../data/profiles/qwen4_35b.prof", pr) ||
           read_profile("data/profiles/qwen4_35b.prof", pr);
#endif
}

}  // namespace

bool ExpertCache::reassign_ram_slot(int ri, int gid_old, int gid_new) {
    if (!dev_active_ || ri < 0 || ri >= static_cast<int>(ram_dev_.size())) return false;
    if (!ram_slot_holds(ri, gid_new)) return false;   // the RAM slot is of a smaller size class than the expert that would take it
    const int32_t none = -1, to = ri;
    const uint8_t* null_loc = nullptr;
    const uint8_t* new_loc = ram_dev_[static_cast<size_t>(ri)];
    const bool ok = cudaMemcpy(dview_.ramix + gid_old, &none, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(dview_.ramix + gid_new, &to, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(const_cast<const uint8_t**>(dview_.loc) + gid_old, &null_loc, sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(const_cast<const uint8_t**>(dview_.loc) + gid_new, &new_loc, sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(dview_.holder + ri, &gid_new, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaStreamSynchronize(nullptr) == cudaSuccess;   // no window waits for the default stream
    if (ok && peer_owned_.size() > static_cast<size_t>(std::max(gid_old, gid_new))) {
        peer_owned_[static_cast<size_t>(gid_old)] = 1;   // the expert that leaves the RAM pool goes to the second card
        peer_owned_[static_cast<size_t>(gid_new)] = 0;
    }
    return ok;
}

bool ExpertCache::snapshot_tiers(TierSnapshot& o) const {
    if (!dev_active_) return false;
    const size_t n = static_cast<size_t>(kPoolGids);
    o.e2s.resize(n); o.ramix.resize(n); o.last.resize(n); o.fast.resize(n); o.slow.resize(n);
    const bool ok = cudaMemcpy(o.e2s.data(), dview_.e2s, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(o.ramix.data(), dview_.ramix, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(o.last.data(), dview_.last, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(o.fast.data(), dview_.fast, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(o.slow.data(), dview_.slow, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(&o.window, dview_.window, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    o.ifh = dview_.f_ifh;
    o.ish = dview_.f_ish;
    return ok;
}

const uint8_t* ExpertCache::ram_blob(int gid) const {
    if (gid < 0 || gid >= static_cast<int>(ramix_.size()) || ramix_[static_cast<size_t>(gid)] < 0) return nullptr;
    return ram_host_[static_cast<size_t>(ramix_[static_cast<size_t>(gid)])];
}

double expert_file_routing_share_pct(int n_file_experts, int n_layers) {
    RoutingProfile pr;
    if (n_layers <= 0 || !locate_profile(pr)) return -1.0;
    if (n_file_experts <= 0) return 0.0;
    std::vector<float> p;   // P(a token routes to the expert) * top-k, the layers the profile covers
    const int pl = std::min(pr.nl, n_layers);
    p.reserve(static_cast<size_t>(pl) * kNumExperts);
    for (int L = 0; L < pl; ++L) {
        double tot = 0;
        for (int e = 0; e < kNumExperts; ++e) tot += pr.cnt[static_cast<size_t>(L) * kNumExperts + e];
        for (int e = 0; e < kNumExperts; ++e) p.push_back(static_cast<float>(tot > 0 ? pr.cnt[static_cast<size_t>(L) * kNumExperts + e] / tot * kTopK : 0.0));
    }
    const size_t n = std::min(static_cast<size_t>(n_file_experts), p.size());
    std::partial_sort(p.begin(), p.begin() + static_cast<long>(n), p.end());   // the coldest first
    double mass = 0.0;
    for (size_t i = 0; i < n; ++i) mass += p[i];
    return 100.0 * mass / (static_cast<double>(n_layers) * kTopK);
}

ExpertCache::~ExpertCache() { release(); }

void ExpertCache::release() {
    read_stop_ = true;
    settle();
    file_close();
    file_armed_ = false;
    drop_staged();
    free_device();
    if (segmented_) {
        if (scratch_own_) { cudaFree(scratch_own_); scratch_own_ = nullptr; }
        pool_arena_.close();
        vram_pool_ = nullptr;
        segmented_ = false;
    } else if (vram_pool_) {
        cudaFree(vram_pool_);
        vram_pool_ = nullptr;
    }
    lent_slots_ = 0;
    for (void* c : ram_chunks_) {
        if (cudaHostUnregister(c) != cudaSuccess) cudaGetLastError();                 // it was not locked yet
        VirtualFree(c, 0, MEM_RELEASE);
    }
    ram_chunks_.clear();
    chunk_lo_.clear();
    rings_.clear();
    file_keep_c_.clear();
    file_floor_c_.clear();
    trim_reset();
    ram_host_.clear();
    ram_dev_.clear();
    spare_q_.clear();
    holder_.clear();
    home_.clear();
    qpos_.clear();
    host_evictions_ = host_evictions_written_ = 0;
    ramix_.clear();
    loc_host_.clear();
    fast_.clear();
    slow_.clear();
    last_.clear();
    slot_epoch_.clear();
    expert_to_slot_.clear();
    slot_to_expert_.clear();
    num_slots_ = 0;
    num_active_ = 0;
    ws_borrowed_ = false;
    used_slots_ = 0;
    window_ = 0;
    classes_ = SizeClasses{};
    geom_ = SlotClassGeom{};
    ramgeom_ = SlotClassGeom{};
    pre_floor_.clear();
    pool_bytes_ = 0;
    expert_region_bytes_ = 0;
    mapped_bytes_ = 0;
    kv_reserved_pages_ = 0;
    all_lm_resident_.store(false, std::memory_order_relaxed);
    spare_cap_c_.clear();
    expert_cls_.clear();
    admit_q_.clear();
    admit_used_.clear();
}

// The slots of every class for a budget of `target_bytes` (the victim scratch ring included). One class: the plain equal-slot pool, as it
// always was. Several classes (largest-first: class 0 = largest .. K-1 = smallest): when the budget covers every loaded expert, every class
// gets all of its experts and any remaining budget stays as byte surplus at the end of the pool (absorbed first by KV / borrow / loan with
// zero evictions). Otherwise, every class gets the same residency fraction f of its experts subject to the prefix floors (slots of classes
// 0..c >= max_L experts(L, class <= c) for every c).
bool ExpertCache::plan_class_slots(uint64_t target_bytes, std::vector<int>& n, uint64_t& pool_bytes_out, std::string& err) const {
    const int K = classes_.count();
    const uint64_t top = classes_.bytes[0];   // largest class stride = KV page unit
    const int slot_cap = n_layers_ * kNumExperts;
    n.assign(static_cast<size_t>(K), 0);
    pool_bytes_out = 0;
    if (K == 1) {
        int slots = static_cast<int>(target_bytes / top);
        slots = std::clamp(slots, kTopK * 2, slot_cap);
        if (slots < kScratchEntries + kTopK * 2) { err = "ExpertCache: too little VRAM for the victim scratch ring"; return false; }
        n[0] = slots - kScratchEntries;
        pool_bytes_out = static_cast<uint64_t>(n[0]) * top;
        return true;
    }
    const uint64_t scratch = static_cast<uint64_t>(kScratchEntries) * top;
    if (target_bytes <= scratch) { err = "ExpertCache: too little VRAM for the victim scratch ring"; return false; }
    const uint64_t avail_pages = (target_bytes - scratch) / top;
    const uint64_t avail = avail_pages * top;
    std::vector<int> cnt(static_cast<size_t>(K), 0);
    for (int g = 0; g < slot_cap; ++g) ++cnt[expert_cls_[static_cast<size_t>(g)]];
    uint64_t all_bytes = 0;
    for (int c = 0; c < K; ++c) all_bytes += static_cast<uint64_t>(cnt[static_cast<size_t>(c)]) * classes_.bytes[static_cast<size_t>(c)];
    // Cheapest slot assignment meeting every prefix floor sum_{j<=c} n[j] >= pre_floor_[c].
    uint64_t min_floor_bytes = 0;
    for (int c = 0; c < K; ++c) {
        const int need = pre_floor_[static_cast<size_t>(c)] - (c > 0 ? pre_floor_[static_cast<size_t>(c - 1)] : 0);
        if (need > 0) min_floor_bytes += static_cast<uint64_t>(need) * classes_.bytes[static_cast<size_t>(c)];
    }
    if (avail < min_floor_bytes) {
        err = "ExpertCache: too little VRAM for the size-class per-layer floors";
        return false;
    }
    if (avail >= all_bytes) {
        for (int c = 0; c < K; ++c) n[static_cast<size_t>(c)] = cnt[static_cast<size_t>(c)];
        pool_bytes_out = avail;
        return true;
    }
    const double f = std::clamp(static_cast<double>(avail) / static_cast<double>(all_bytes), 0.0, 1.0);
    int pre = 0;
    for (int c = 0; c < K; ++c) {
        int want = std::min(cnt[static_cast<size_t>(c)], static_cast<int>(std::floor(f * static_cast<double>(cnt[static_cast<size_t>(c)]))));
        if (pre + want < pre_floor_[static_cast<size_t>(c)]) want = std::min(cnt[static_cast<size_t>(c)], pre_floor_[static_cast<size_t>(c)] - pre);
        n[static_cast<size_t>(c)] = want;
        pre += want;
    }
    uint64_t used = 0;
    for (int c = 0; c < K; ++c) used += static_cast<uint64_t>(n[static_cast<size_t>(c)]) * classes_.bytes[static_cast<size_t>(c)];
    // If raising prefix floors overshot `avail`, trim from the smallest classes upward without violating any prefix floor.
    while (used > avail) {
        bool trimmed = false;
        for (int c = K - 1; c >= 0 && used > avail; --c) {
            if (n[static_cast<size_t>(c)] <= 0) continue;
            bool ok = true;
            int s = 0;
            for (int k = 0; k < K; ++k) {
                s += n[static_cast<size_t>(k)] - (k == c ? 1 : 0);
                if (k >= c && s < pre_floor_[static_cast<size_t>(k)]) { ok = false; break; }
            }
            if (ok) {
                --n[static_cast<size_t>(c)];
                used -= classes_.bytes[static_cast<size_t>(c)];
                trimmed = true;
            }
        }
        if (!trimmed) break;
    }
    // Use any remaining bytes (< a few slots) by filling the class furthest below its proportional target f * cnt[c].
    while (used < avail) {
        const uint64_t rem = avail - used;
        int best_c = -1;
        double best_def = -1.0;
        for (int c = 0; c < K; ++c) {
            if (n[static_cast<size_t>(c)] >= cnt[static_cast<size_t>(c)] || classes_.bytes[static_cast<size_t>(c)] > rem) continue;
            const double def = f * static_cast<double>(cnt[static_cast<size_t>(c)]) - static_cast<double>(n[static_cast<size_t>(c)]);
            if (best_c < 0 || def > best_def) { best_c = c; best_def = def; }
        }
        if (best_c < 0) break;
        ++n[static_cast<size_t>(best_c)];
        used += classes_.bytes[static_cast<size_t>(best_c)];
    }
    pool_bytes_out = avail;
    return true;
}

uint64_t ExpertCache::prefix_end_bytes(int count) const {
    if (count <= 0) return 0;
    if (count >= num_slots_) return expert_region_bytes_;
    const int c = class_of_index(geom_, count);
    return geom_.base[c] + static_cast<uint64_t>(count - geom_.first[c]) * geom_.stride[c];
}

int ExpertCache::lendable_slots(int min_experts) const {
    const int floor_exp = std::max(min_experts, min_class_floor());
    if (num_active_.load() <= floor_exp || slot_stride_ == 0) return 0;
    const uint64_t end_b = active_bytes();
    const uint64_t fl_b = prefix_end_bytes(floor_exp);
    return end_b > fl_b ? static_cast<int>((end_b - fl_b) / slot_stride_) : 0;
}

void ExpertCache::set_mapped_bytes(uint64_t bytes) {
    LayoutWrite lw(*this);
    mapped_bytes_ = std::min(bytes, pool_bytes_);
    const int m_slots = slots_in_prefix(static_cast<uint64_t>(mapped_pages()) * slot_stride_);
    lent_slots_ = std::max(0, num_slots_ - m_slots);
}

void ExpertCache::set_active_slots(int na, int kv_pages) {
    LayoutWrite lw(*this);
    na = std::clamp(na, 0, num_slots_);
    if (na < num_active_.load()) all_lm_resident_.store(false, std::memory_order_relaxed);
    num_active_.store(na);
    dview_.num_active = na;
    kv_reserved_pages_ = std::max(0, kv_pages);
    if (used_slots_ > na) used_slots_ = na;
}

int ExpertCache::max_kv_pages_for(int mapped_pg, int min_experts, int ram_margin) const {
    if (mapped_pg <= 0 || slot_stride_ == 0) return 0;
    if (geom_.n <= 1) return std::max(0, std::min(mapped_pg - min_experts, spare_cap_ - ram_margin));
    const int K = geom_.n;
    const int floor_exp = std::max(min_experts, min_class_floor());
    int s_cap[kMaxSlotClasses] = {};
    int run = 0;
    for (int k = 0; k < K; ++k) {
        run += k < static_cast<int>(spare_cap_c_.size()) ? spare_cap_c_[static_cast<size_t>(k)] : 0;
        s_cap[k] = run;
    }
    auto ok = [&](int pages) -> bool {
        const uint64_t ab = static_cast<uint64_t>(mapped_pg - pages) * slot_stride_;
        const int na = slots_in_prefix(ab);
        if (na < floor_exp) return false;
        int d_pre = 0;
        for (int c = 0; c < K; ++c) {
            const int lo = std::max(na, geom_.first[c]);
            const int hi = std::min(num_slots_, geom_.first[c + 1]);
            if (hi > lo) d_pre += hi - lo;
            if (s_cap[c] < d_pre) return false;
        }
        return s_cap[K - 1] >= d_pre + ram_margin;
    };
    if (!ok(0)) return 0;
    int lo = 0, hi = mapped_pg;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (ok(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

bool ExpertCache::can_evict_slots_dev(int new_na, int old_na, int ram_margin) {
    if (new_na >= old_na || file_tier_) return true;
    const int K = geom_.n;
    int ql[kMaxSlotClasses] = {};
    // Only a slot that holds an expert can send one to RAM: each taken slot evicts at most one expert (its own, or the one its expert moves down
    // onto, kv_take_slot_kernel), an empty one none. A range a prefill workspace lease has just emptied needs no RAM place, although the lease's
    // evictions took reclaimable slots.
    std::vector<int32_t> gid(static_cast<size_t>(old_na - new_na), 0);
    if (dev_active_ && dview_.spare_len) {
        cudaDeviceSynchronize();
        cudaMemcpy(ql, dview_.spare_len, sizeof(int) * static_cast<size_t>(K), cudaMemcpyDeviceToHost);
        if (dview_.slot_gid) cudaMemcpy(gid.data(), dview_.slot_gid + new_na, gid.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    } else {
        for (int k = 0; k < K && k < static_cast<int>(rings_.size()); ++k) ql[k] = rings_[static_cast<size_t>(k)].len;
        for (int s = new_na; s < old_na && s < static_cast<int>(slot_to_expert_.size()); ++s) gid[static_cast<size_t>(s - new_na)] = slot_to_expert_[static_cast<size_t>(s)];
    }
    int s_pre = 0, d_pre = 0;
    for (int c = 0; c < K; ++c) {
        s_pre += ql[c];
        const int lo = std::max(new_na, geom_.first[c]);
        const int hi = std::min(old_na, geom_.first[c + 1]);
        for (int s = lo; s < hi; ++s) d_pre += gid[static_cast<size_t>(s - new_na)] >= 0 ? 1 : 0;
        if (s_pre < d_pre) return false;
    }
    return s_pre >= d_pre + ram_margin;
}

int ExpertCache::lowest_evictable_slot(int old_na, int floor_na, int ram_margin) {
    if (old_na <= floor_na || file_tier_) return std::min(old_na, floor_na);
    const int K = geom_.n;
    int ql[kMaxSlotClasses] = {};
    std::vector<int32_t> gid(static_cast<size_t>(old_na - floor_na), 0);
    if (dev_active_ && dview_.spare_len) {
        cudaDeviceSynchronize();
        cudaMemcpy(ql, dview_.spare_len, sizeof(int) * static_cast<size_t>(K), cudaMemcpyDeviceToHost);
        if (dview_.slot_gid) cudaMemcpy(gid.data(), dview_.slot_gid + floor_na, gid.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    } else {
        for (int k = 0; k < K && k < static_cast<int>(rings_.size()); ++k) ql[k] = rings_[static_cast<size_t>(k)].len;
        for (int s = floor_na; s < old_na && s < static_cast<int>(slot_to_expert_.size()); ++s) gid[static_cast<size_t>(s - floor_na)] = slot_to_expert_[static_cast<size_t>(s)];
    }
    // the check of can_evict_slots_dev for [na, old_na), the range grown one slot at a time from the top (the demand only grows with it)
    int d[kMaxSlotClasses] = {};
    int na = old_na;
    for (int s = old_na - 1; s >= floor_na; --s) {
        const int cs = class_of_index(geom_, s);
        d[cs] += gid[static_cast<size_t>(s - floor_na)] >= 0 ? 1 : 0;
        int s_pre = 0, d_pre = 0;
        bool ok = true;
        for (int c = 0; c < K && ok; ++c) {
            s_pre += ql[c];
            d_pre += d[c];
            ok = s_pre >= d_pre;
        }
        if (!ok || s_pre < d_pre + ram_margin) break;
        na = s;
    }
    return na;
}

void ExpertCache::refresh_all_lm_resident() {
    const int lm_n = kNumLayers * kNumExperts;
    bool all = static_cast<int>(expert_to_slot_.size()) >= lm_n;
    for (int g = 0; g < lm_n && all; ++g)
        if (expert_to_slot_[static_cast<size_t>(g)] < 0) all = false;
    all_lm_resident_.store(all, std::memory_order_relaxed);
}

bool ExpertCache::can_leave_vram(int old_gid) const {
    if (old_gid < 0 || home_[static_cast<size_t>(old_gid)] >= 0) return true;
    return file_tier_ || ring_pick(expert_cls_[static_cast<size_t>(old_gid)]) >= 0;
}

int ExpertCache::slots_in_prefix(uint64_t bytes) const {
    int n = 0;
    for (int c = 0; c < geom_.n; ++c) {
        const int cnt = geom_.first[c + 1] - geom_.first[c];
        if (bytes < geom_.base[c]) break;
        n += static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(cnt), (bytes - geom_.base[c]) / geom_.stride[c]));
        if ((bytes - geom_.base[c]) / geom_.stride[c] < static_cast<uint64_t>(cnt)) break;
    }
    return n;
}

uint64_t ExpertCache::ram_chunk_bytes() const {
    uint64_t total = 0;
    for (size_t c = 0; c + 1 < chunk_lo_.size(); ++c) total += chunk_bytes(static_cast<int>(c));
    const size_t nc = chunk_lo_.empty() ? 0 : chunk_lo_.size() - 1;
    return nc ? total / nc : 0;
}

bool ExpertCache::init(const LoadedModel& model, double vram_budget_gb, std::string& err, const CacheOptions& opt) {
    release();
    model_ = &model;
    opt_ = opt;
    if (model.max_expert_slot_bytes == 0) {
        err = "ExpertCache: max_expert_slot_bytes is 0";
        return false;
    }
    n_layers_ = (model.mtp.loaded && model.header.n_expert_layers >= kNumExpertLayers) ? kNumExpertLayers : kNumLayers;

    // ---- slot size classes of this file's experts (4 KiB-aligned sizes, loaded layers only, largest-first) ----
    {
        std::vector<uint64_t> sz(static_cast<size_t>(n_layers_) * kNumExperts);
        for (size_t g = 0; g < sz.size(); ++g) sz[g] = (static_cast<uint64_t>(model.expert_table[g].total_bytes) + 4095ull) & ~4095ull;
        classes_ = choose_expert_classes(sz);
        if (classes_.bytes.empty()) {
            err = "ExpertCache: the expert table has no expert";
            return false;
        }
        if (classes_.count() == 1) classes_.bytes[0] = model.max_expert_slot_bytes;   // the plain pool: its stride is the largest expert, as ever
        expert_cls_.assign(static_cast<size_t>(kNumExpertLayers) * kNumExperts, 0);
        for (size_t g = 0; g < sz.size(); ++g) expert_cls_[g] = static_cast<uint8_t>(std::max(0, classes_.of[g]));
        slot_stride_ = static_cast<size_t>(classes_.bytes[0]);   // class 0 = largest stride = KV page unit
        // Prefix floors: max over loaded layers of experts with class <= c (classes 0..c).
        pre_floor_.assign(static_cast<size_t>(classes_.count()), 0);
        for (int L = 0; L < n_layers_; ++L) {
            int lc[kMaxSlotClasses] = {};
            for (int e = 0; e < kNumExperts; ++e) ++lc[expert_cls_[static_cast<size_t>(L) * kNumExperts + e]];
            int acc = 0;
            for (int c = 0; c < classes_.count(); ++c) {
                acc += lc[c];
                if (acc > pre_floor_[static_cast<size_t>(c)]) pre_floor_[static_cast<size_t>(c)] = acc;
            }
        }
    }
    const int K = classes_.count();

    CardFree on_card;
    if (!card_free(on_card)) {
        err = "the card does not say how much memory it has";
        return false;
    }
    const size_t free_b = free_by_both(on_card);
    cudaError_t ce = cudaSuccess;

    size_t target_bytes = 0;
    if (vram_budget_gb > 0.0) {
        target_bytes = static_cast<size_t>(vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
    } else {
        // Leave safe WDDM headroom (11/5 GiB on 24-32GB GPUs, scaled to 15% on smaller GPUs)
        // so Windows WDDM never demotes GDDR7 allocations to slow Shared System Memory!
        const size_t max_headroom = static_cast<size_t>((11.0 / 5.0) * 1024.0 * 1024.0 * 1024.0);   // 11/5: the same double the decimal literal rounds to
        size_t headroom = std::min(max_headroom, free_b / 6);
        // Small cards (<= 16 GiB free): free/6 shrinks to ~1.2 GiB, too little for graph capture / lazy module load / cuBLAS
        // workspaces / a growing compositor. Floor of 1.5 GiB + 5%. Larger cards keep the exact old value.
        if (free_b <= (16ull << 30)) {
            const size_t floor_h = static_cast<size_t>(1.5 * 1024.0 * 1024.0 * 1024.0) + free_b / 20;
            headroom = std::max(headroom, std::min(floor_h, free_b / 3));
        }
        target_bytes = (free_b > headroom) ? (free_b - headroom) : (free_b / 2);
    }

    const int max_needed_slots = kNumExpertLayers * kNumExperts;  // 10,496 (40 LM + 1 MTP)
    load_progress::step("memory for the experts");

    // Retry shrinking slightly if Windows WDDM rejects peak allocation
    std::string seg_err;
    if (opt_.segmented && !vmm::supported()) {
        console::warn("--dynamic-vram is not supported by this GPU or driver\n");
    }
    std::vector<int> n_c;
    uint64_t expert_bytes = 0;   // the class slot regions together
    uint64_t pool_bytes = 0;     // class regions + trailing surplus (victim scratch ring follows)
    const uint64_t scratch_bytes = static_cast<uint64_t>(kScratchEntries) * slot_stride_;
    for (uint64_t tgt = target_bytes;;) {
        if (!plan_class_slots(tgt, n_c, pool_bytes, err)) return false;
        expert_bytes = 0;
        int slots = 0;
        for (int c = 0; c < K; ++c) { expert_bytes += static_cast<uint64_t>(n_c[static_cast<size_t>(c)]) * classes_.bytes[static_cast<size_t>(c)]; slots += n_c[static_cast<size_t>(c)]; }
        bool done = false;
        if (opt_.segmented && vmm::supported() && slots + kScratchEntries > kScratchEntries + kTopK * 2) {
            // one address range backed by segments, plus the victim scratch ring as its own allocation (lending cuts the top of the range)
            if (pool_arena_.open(pool_bytes, opt_.segment_bytes, seg_err) && pool_arena_.grow_to(pool_bytes, seg_err)) {
                ce = cudaMalloc(reinterpret_cast<void**>(&scratch_own_), static_cast<size_t>(scratch_bytes));
                if (ce == cudaSuccess) {
                    vram_pool_ = pool_arena_.base();
                    segmented_ = true;
                    done = true;
                } else {
                    scratch_own_ = nullptr;
                    cudaGetLastError();
                }
            }
            if (!done) pool_arena_.close();
        } else {
            ce = cudaMalloc(&vram_pool_, static_cast<size_t>(pool_bytes + scratch_bytes));
            done = (ce == cudaSuccess);
        }
        if (done) break;
        if (!opt_.retry_smaller) break;
        if (K == 1) {   // the retry steps in whole slots (scratch ring included)
            const int total_slots = n_c[0] + kScratchEntries;
            tgt = static_cast<uint64_t>(static_cast<int>(total_slots * 0.75)) * slot_stride_;
        } else {
            tgt = static_cast<uint64_t>(static_cast<double>(tgt) * 0.75);
        }
    }
    if (!vram_pool_) {
        err = std::string("ExpertCache cudaMalloc failed: ") + (seg_err.empty() ? std::string(cudaGetErrorString(ce)) : seg_err);
        return false;
    }

    n_scratch_ = kScratchEntries;
    // geometry: [class 0 (largest) | class 1 | ... | class K-1 (smallest) | surplus | scratch ring]
    geom_ = SlotClassGeom{};
    geom_.n = K;
    {
        uint64_t off = 0;
        int first = 0;
        for (int c = 0; c < K; ++c) {
            geom_.first[c] = first;
            geom_.base[c] = off;
            geom_.stride[c] = classes_.bytes[static_cast<size_t>(c)];
            first += n_c[static_cast<size_t>(c)];
            off += static_cast<uint64_t>(n_c[static_cast<size_t>(c)]) * classes_.bytes[static_cast<size_t>(c)];
        }
        for (int c = K; c <= kMaxSlotClasses; ++c) geom_.first[c] = first;
    }
    int slots = geom_.first[K];
    expert_region_bytes_ = expert_bytes;
    pool_bytes_ = pool_bytes;
    mapped_bytes_ = pool_bytes;
    kv_reserved_pages_ = 0;
    scratch_ = segmented_ ? scratch_own_ : vram_pool_ + static_cast<size_t>(pool_bytes);
    num_slots_ = slots;
    num_active_ = slots;
    used_slots_ = 0;
    expert_to_slot_.assign(max_needed_slots, -1);
    slot_to_expert_.assign(num_slots_, -1);
    fast_.assign(max_needed_slots, 0.0f);
    slow_.assign(max_needed_slots, 0.0f);
    last_.assign(max_needed_slots, 0);
    slot_epoch_.assign(num_slots_, 0u);
    cur_epoch_ = 1;
    last_layer_ = -1;
    window_ = 0;
    loc_host_.assign(max_needed_slots, nullptr);
    ramix_.assign(max_needed_slots, -1);

    stats_ = {};
    stats_.capacity_slots = num_slots_;
    load_progress::step("places of the experts");

    if (!load_exclusive(err) || (!opt_.background && !loaded(err))) return false;
    used_slots_ = num_slots_;
    stats_.occupied_slots = num_slots_;
    return true;
}

// Every expert blob is read from the model file exactly once, either into its initial VRAM slot or into
// the RAM pool. The initial VRAM residents are a uniform, deterministic-shuffle sample of every layer (no ranking), slots
// are numbered round-robin across layers.
bool ExpertCache::load_exclusive(std::string& err) {
    const int nl = n_layers_;
    const int N = nl * kNumExperts;
    const int K = geom_.n;

    RoutingProfile prof;
    std::vector<float> seed_p;       // per gid: P(token routes to the expert) from the profile (0 for layers without one)
    std::vector<std::vector<int>> ranked(nl);   // per layer: the experts hottest first (profile) or in a deterministic shuffle (no ranking)
    const bool have_prof = locate_profile(prof);
    const int pl = have_prof ? std::min(prof.nl, nl) : 0;
    if (have_prof) seed_p.assign(static_cast<size_t>(N), 0.0f);
    for (int L = 0; L < nl; ++L) {
        ranked[L].resize(kNumExperts);
        std::iota(ranked[L].begin(), ranked[L].end(), 0);
        if (!have_prof || L >= pl) {   // no profile for this layer: deterministic shuffle, no ranking
            std::mt19937 rng(0x5EED0000u + static_cast<uint32_t>(L));
            std::shuffle(ranked[L].begin(), ranked[L].end(), rng);
            continue;
        }
        const uint32_t* c = &prof.cnt[static_cast<size_t>(L) * kNumExperts];
        double tot = 0;
        for (int e = 0; e < kNumExperts; ++e) tot += c[e];
        std::stable_sort(ranked[L].begin(), ranked[L].end(), [&](int a, int b) { return c[a] > c[b]; });
        for (int e = 0; e < kNumExperts; ++e) {
            const double pe = tot > 0 ? c[e] / tot : 0.0;
            seed_p[static_cast<size_t>(L) * kNumExperts + e] = static_cast<float>(pe * kTopK);
        }
    }
    {   // the policy the class loop below applies (a profile that does not cover every layer, or no profile, always takes the per-layer quotas)
        char pb[160];
        if (!have_prof) std::snprintf(pb, sizeof(pb), "per-layer quotas, no ranking (no profile)");
        else if (pl < nl) std::snprintf(pb, sizeof(pb), "per-layer quotas, profile ranking inside %d of %d layers (the others shuffled)", pl, nl);
        else std::snprintf(pb, sizeof(pb), "global ranking of the profile");
        placement_policy_ = pb;
    }

    // ---- the initial VRAM residents, class by class: the slots of class c hold experts of class c; the largest class's spare room (budget
    // beyond its own experts: the KV / workspace reserve, or surplus when the budget holds everything) takes the hottest experts left over.
    // Slot order within a class region is hottest first, so the tail slots (taken first by the prefill workspace and the KV pages) hold the
    // coldest residents. With one class this is the single placement the engine always had. ----
    std::vector<char> is_res(static_cast<size_t>(N), 0);
    auto assign = [&](int slot, int gid) {
        slot_to_expert_[static_cast<size_t>(slot)] = gid;
        expert_to_slot_[static_cast<size_t>(gid)] = slot;
        loc_host_[static_cast<size_t>(gid)] = slot_base(slot);
        is_res[static_cast<size_t>(gid)] = 1;
    };
    for (int c = 0; c < K; ++c) {
        const int s0 = geom_.first[c];
        const int s_end = geom_.first[c + 1];
        std::vector<std::vector<int>> rc(static_cast<size_t>(nl));   // the class's experts of each layer, in rank order
        int count_c = 0;
        for (int L = 0; L < nl; ++L) {
            for (int e : ranked[L])
                if (expert_cls_[static_cast<size_t>(L) * kNumExperts + e] == c) rc[static_cast<size_t>(L)].push_back(e);
            count_c += static_cast<int>(rc[static_cast<size_t>(L)].size());
        }
        const int want = std::min(s_end - s0, count_c);
        std::vector<int> quota(static_cast<size_t>(nl), 0);
        if (want > 0 && (!have_prof || pl < nl)) {   // the residents spread over the layers in proportion to the class's members
            std::vector<std::pair<uint64_t, int>> frac;
            int sum = 0;
            for (int L = 0; L < nl; ++L) {
                const uint64_t num = static_cast<uint64_t>(want) * rc[static_cast<size_t>(L)].size();
                quota[static_cast<size_t>(L)] = static_cast<int>(num / static_cast<uint64_t>(count_c));
                sum += quota[static_cast<size_t>(L)];
                frac.push_back({num % static_cast<uint64_t>(count_c), L});
            }
            std::stable_sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) { return a.first > b.first; });   // largest remainder first, ties to the lowest layer
            for (size_t i = 0; sum < want && i < frac.size(); ++i) {
                const int L = frac[i].second;
                if (quota[static_cast<size_t>(L)] < static_cast<int>(rc[static_cast<size_t>(L)].size())) { ++quota[static_cast<size_t>(L)]; ++sum; }
            }
        } else if (want > 0) {
            std::vector<std::pair<float, int>> all;   // (probability, gid)
            for (int L = 0; L < nl; ++L)
                for (int e : rc[static_cast<size_t>(L)]) all.push_back({seed_p[static_cast<size_t>(L) * kNumExperts + e], L * kNumExperts + e});
            std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < want; ++i) ++quota[static_cast<size_t>(all[static_cast<size_t>(i)].second / kNumExperts)];
        }
        int s = s0;
        if (have_prof) {
            std::vector<std::pair<float, int>> res;
            for (int L = 0; L < nl; ++L)
                for (int r = 0; r < std::min(quota[static_cast<size_t>(L)], static_cast<int>(rc[static_cast<size_t>(L)].size())); ++r) {
                    const int gid = L * kNumExperts + rc[static_cast<size_t>(L)][static_cast<size_t>(r)];
                    res.push_back({seed_p[static_cast<size_t>(gid)], gid});
                }
            std::stable_sort(res.begin(), res.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& pr2 : res) {
                if (s >= s_end) break;
                assign(s++, pr2.second);
            }
        } else {
            for (int r = 0; r < kNumExperts && s < s_end; ++r) {   // slots are numbered round-robin across layers
                for (int L = 0; L < nl && s < s_end; ++L) {
                    if (r >= quota[static_cast<size_t>(L)] || r >= static_cast<int>(rc[static_cast<size_t>(L)].size())) continue;
                    assign(s++, L * kNumExperts + rc[static_cast<size_t>(L)][static_cast<size_t>(r)]);
                }
            }
        }
        if (s < s_end) {   // extra room in class c beyond its own experts (e.g. a larger class with spare slots): take hottest leftover eligible experts
            std::vector<int> left;
            for (int g = 0; g < N; ++g) if (!is_res[static_cast<size_t>(g)] && expert_cls_[static_cast<size_t>(g)] >= c) left.push_back(g);
            if (!seed_p.empty()) std::stable_sort(left.begin(), left.end(), [&](int a, int b) { return seed_p[static_cast<size_t>(a)] > seed_p[static_cast<size_t>(b)]; });
            else std::stable_sort(left.begin(), left.end(), [](int a, int b) { return (static_cast<uint32_t>(a) * 2654435761u) < (static_cast<uint32_t>(b) * 2654435761u); });
            for (int g : left) {
                if (s >= s_end) break;
                assign(s++, g);
            }
        }
    }
    {
        int filled = 0;
        for (int sl = 0; sl < num_slots_; ++sl) filled += slot_to_expert_[static_cast<size_t>(sl)] >= 0 ? 1 : 0;
        if (K == 1 && filled != num_slots_) {
            err = "ExpertCache::load_exclusive: initial slot assignment mismatch";
            return false;
        }
    }
    if (have_prof) {
        std::vector<int> qtot(static_cast<size_t>(nl), 0);
        for (int g = 0; g < N; ++g) if (is_res[static_cast<size_t>(g)]) ++qtot[static_cast<size_t>(g / kNumExperts)];
        constexpr float kSeedScale = 0.25f;                   // the profile counts for a quarter: what this run uses soon outweighs it
        for (int g = 0; g < N; ++g) if (seed_p[static_cast<size_t>(g)] > 0) seed_freq(g, seed_p[static_cast<size_t>(g)] * kSeedScale);
    }

    // Experts outside VRAM live in RAM, except the coldest ones when RAM cannot hold them all: those stay in the model file (SSD tier).
    // The limit comes from the engine's estimate (average expert bytes); the pool is built from exact class bytes with its per-class reclaimable
    // places, so when that pool does not fit the memory budget the coldest experts move to the file and the pool is sized again (below).
    std::string ssd_msg;
    int shrink_tries = 0;
retry_ram_limit:
    ssd_msg.clear();
    std::vector<char> keep_ram(static_cast<size_t>(N), 1);
    {
        std::vector<int> outside;
        for (int g = 0; g < N; ++g) if (expert_to_slot_[g] < 0) outside.push_back(g);
        // the second card's experts: the hottest of those outside VRAM; no RAM slot, no file reads
        peer_gids_.clear();
        peer_owned_.assign(static_cast<size_t>(N), 0);
        if (opt_.peer_experts > 0) {
            if (!seed_p.empty()) {
                std::stable_sort(outside.begin(), outside.end(), [&](int a, int b) { return seed_p[static_cast<size_t>(a)] > seed_p[static_cast<size_t>(b)]; });
            } else {
                std::stable_sort(outside.begin(), outside.end(), [](int a, int b) { return (static_cast<uint32_t>(a) * 2654435761u) < (static_cast<uint32_t>(b) * 2654435761u); });
            }
            std::vector<int> rest;
            for (int g : outside) {
                if (static_cast<int>(peer_gids_.size()) < opt_.peer_experts && g < 40 * kNumExperts) {   // the drafter's layer stays on the main card
                    peer_gids_.push_back(g);
                    peer_owned_[static_cast<size_t>(g)] = 1;
                    keep_ram[static_cast<size_t>(g)] = 0;
                } else {
                    rest.push_back(g);
                }
            }
            outside.swap(rest);
        }
        n_file_only_ = 0;
        file_tier_ = false;
        if (static_cast<int>(outside.size()) > opt_.ram_expert_limit) {
            if (!seed_p.empty()) {
                std::stable_sort(outside.begin(), outside.end(), [&](int a, int b) { return seed_p[static_cast<size_t>(a)] > seed_p[static_cast<size_t>(b)]; });
            } else {   // no profile: a deterministic spread over the layers
                std::stable_sort(outside.begin(), outside.end(), [](int a, int b) { return (static_cast<uint32_t>(a) * 2654435761u) < (static_cast<uint32_t>(b) * 2654435761u); });
            }
            const size_t limit = static_cast<size_t>(std::max(0, opt_.ram_expert_limit));
            double mass = 0.0;
            for (size_t i = limit; i < outside.size(); ++i) {
                keep_ram[static_cast<size_t>(outside[i])] = 0;
                if (!seed_p.empty()) mass += seed_p[static_cast<size_t>(outside[i])];
            }
            n_file_only_ = static_cast<int>(outside.size() - limit);
            file_tier_ = true;
            uint64_t stay = 0;
            for (size_t i = limit; i < outside.size(); ++i) stay += model_->expert_table[static_cast<size_t>(outside[i])].total_bytes;
            load_progress::less(stay);
            char mb[320];
            if (!seed_p.empty()) {
                const double share = 100.0 * mass / (static_cast<double>(nl) * kTopK);
                std::snprintf(mb, sizeof(mb), "  [SSD tier] %d of %zu experts outside VRAM stay in the model file (%.1f%% of the profile's routing)%s\n", n_file_only_, outside.size(), share,
                              share > 25.0 ? ": a quarter or more of the routing is read from the drive, expect a slow decode" : "");
            } else {
                std::snprintf(mb, sizeof(mb), "  [SSD tier] %d of %zu experts outside VRAM stay in the model file\n", n_file_only_, outside.size());
            }
            ssd_msg = mb;
        }
    }
    std::vector<int> nram_c(static_cast<size_t>(K), 0);
    int nram = 0;
    for (int g = 0; g < N; ++g) {
        if (expert_to_slot_[g] < 0 && keep_ram[static_cast<size_t>(g)]) { ++nram_c[expert_cls_[static_cast<size_t>(g)]]; ++nram; }
    }
    std::vector<int> resid_c(static_cast<size_t>(K), 0);   // VRAM residents per blob class: the experts a reclaimable place can hold a copy of
    for (int sl = 0; sl < num_slots_; ++sl) {
        const int g = slot_to_expert_[sl];
        if (g >= 0) ++resid_c[static_cast<size_t>(expert_cls_[static_cast<size_t>(g)])];
    }
    // Reclaimable RAM spares: ALWAYS allocated even when every expert is VRAM resident (nram == 0), so KV pages, prefill
    // workspace borrows, vision loans and dynamic-VRAM segment lends always have RAM slots to receive evicted tail experts.
    // Single class (K == 1): identical count to the plain pool. Multiple classes (K > 1, largest-first): size each class's spares
    // to match the exact tail slots inside [pool_bytes_ - X_max, pool_bytes_), plus decode floors when nram > 0 or file_tier_,
    // plus a class-0 margin (64) that covers kRamMargin for every class simultaneously at 1.0x tail RAM cost.
    // The reclaimable slots are one byte budget: the protected working reserve (opt_.reserve_spare_slots: loans, KV, prefill, class floors)
    // plus optional room above it for live copies. size_spares() is the exact class arithmetic for a requested size; when the memory
    // contract's pool budget (exact class bytes of the RAM experts + reclaimable slots) would be exceeded, only the optional part shrinks.
    auto size_spares = [&](int n_req, std::vector<int>& out) {
        out.assign(static_cast<size_t>(K), 0);
        if (K == 1) {
            int sp0 = std::max(n_req, kTopK);
            if (file_tier_) sp0 = std::max(sp0, 256);
            out[0] = sp0;
        } else {
            const uint64_t x_max = static_cast<uint64_t>(std::max(n_req, kTopK)) * slot_stride_;
            const uint64_t tail_lo_b = pool_bytes_ > x_max ? pool_bytes_ - x_max : 0;
            const int tail_lo_s = slots_in_prefix(tail_lo_b);
            std::vector<int> tail_cnt(static_cast<size_t>(K), 0);
            for (int sl = tail_lo_s; sl < num_slots_; ++sl) ++tail_cnt[slot_class(sl)];
            const int dec_min = (nram > 0 || file_tier_) ? (file_tier_ ? 64 : 32) : 0;
            for (int c = 0; c < K; ++c) out[static_cast<size_t>(c)] = std::max(tail_cnt[static_cast<size_t>(c)], dec_min);
            out[0] = std::max(out[0], tail_cnt[0] + 64);
            if (file_tier_) out[0] = std::max(out[0], 256);
        }
    };
    auto spare_bytes_of = [&](const std::vector<int>& sc) {
        uint64_t b = 0;
        for (int c = 0; c < K; ++c) b += static_cast<uint64_t>(sc[static_cast<size_t>(c)]) * geom_.stride[c];
        return b;
    };
    std::vector<int> spare_c;
    int spare_n = opt_.spare_slots;
    size_spares(spare_n, spare_c);
    uint64_t ram_exp_bytes_exact = 0;
    for (int c = 0; c < K; ++c) ram_exp_bytes_exact += static_cast<uint64_t>(nram_c[static_cast<size_t>(c)]) * geom_.stride[c];
    const int reserve_n = std::min(spare_n, std::max(opt_.reserve_spare_slots, kTopK));
    if (opt_.pool_budget_bytes > 0 && spare_n > reserve_n && ram_exp_bytes_exact + spare_bytes_of(spare_c) > opt_.pool_budget_bytes) {
        const uint64_t before = spare_bytes_of(spare_c);
        int lo = reserve_n, hi = spare_n - 1;
        std::vector<int> tmp;
        while (lo < hi) {   // the largest request whose exact class bytes fit (the reserve itself is never cut)
            const int mid = lo + (hi - lo + 1) / 2;
            size_spares(mid, tmp);
            if (ram_exp_bytes_exact + spare_bytes_of(tmp) <= opt_.pool_budget_bytes) lo = mid; else hi = mid - 1;
        }
        spare_n = lo;
        size_spares(spare_n, spare_c);
        console::detail("  [RAM] reclaimable slots trimmed to the memory budget: %.2f -> %.2f GiB (exact class bytes; the protected reserve stays)\n",
                     static_cast<double>(before) / 1073741824.0, static_cast<double>(spare_bytes_of(spare_c)) / 1073741824.0);
    }
    std::vector<int> spare_reserve_c;
    size_spares(reserve_n, spare_reserve_c);
    [[maybe_unused]] const uint64_t spare_reserve_bytes = std::min(spare_bytes_of(spare_reserve_c), spare_bytes_of(spare_c));
    {   // The exact pool with the protected reserve only (the optional places shrink on their own) must fit the memory budget: when it does not, the
        // coldest of the RAM experts go to the model file and everything above is sized again, the reserve untouched.
        uint64_t budget = opt_.pool_budget_bytes;
        if (opt_.pinned_cap_bytes > 0 && (budget == 0 || opt_.pinned_cap_bytes < budget)) budget = opt_.pinned_cap_bytes;
        const uint64_t need = ram_exp_bytes_exact + spare_bytes_of(spare_reserve_c);
        // Only a pool the page-lock cap would refuse is cut: a pool a little over the planner's softer budget (which counts the other pinned memory) has always started.
        const bool refused = opt_.pinned_cap_bytes > 0 && need > opt_.pinned_cap_bytes - std::min<uint64_t>(opt_.pinned_cap_bytes, 64ull << 20);
        if (budget > 0 && (refused || (shrink_tries > 0 && need > budget)) && nram > 0 && shrink_tries < 16) {
            const double avg = static_cast<double>(ram_exp_bytes_exact) / static_cast<double>(nram);
            const int drop = std::max(8, static_cast<int>(std::ceil(1.05 * static_cast<double>(need - budget) / std::max(avg, 1.0))) + 1);
            opt_.ram_expert_limit = std::max(0, nram - drop);
            ++shrink_tries;
            goto retry_ram_limit;
        }
        if (shrink_tries > 0)
            console::detail("  [RAM] the exact pool did not fit the memory budget at the estimated size: the RAM tier keeps %d experts (pool %.2f GiB of %.2f GiB)\n",
                         nram, static_cast<double>(need) / 1073741824.0, static_cast<double>(budget) / 1073741824.0);
        if (!ssd_msg.empty()) console::detail("%s", console::ours(ssd_msg));
    }
    spare_reserve_c_ = spare_reserve_c;
    // The number of places per class follows the need, not the geometry of the VRAM pool's tail: the protected reserve (spare_reserve_c: the
    // prefix-feasible tail displacements and the class floors) stays in every class, and the rest of the SAME byte budget is spread so that
    // every class has the same share of its residents covered by a place (an eviction of a resident needs a place of its class or a larger
    // one, so a place is worth the same in every class). A class whose reserve already exceeds that share keeps the reserve. Every prefix
    // sum of the places stays at or above the reserve's, so the working reserve stays whole.
    const bool by_need = K > 1;
    constexpr int kFreePct = 10;          // share of each class's places that start without a copy
    if (by_need) {
        const uint64_t total_b = spare_bytes_of(spare_c);
        std::vector<int> cap_c(static_cast<size_t>(K));   // more places than residents hold no copy: only the reserve may exceed that
        for (int c = 0; c < K; ++c) cap_c[static_cast<size_t>(c)] = std::max(spare_reserve_c[static_cast<size_t>(c)], resid_c[static_cast<size_t>(c)]);
        auto places_at = [&](double f, std::vector<int>& out) {
            out.assign(static_cast<size_t>(K), 0);
            for (int c = 0; c < K; ++c) {
                const size_t i = static_cast<size_t>(c);
                out[i] = std::min(cap_c[i], std::max(spare_reserve_c[i], static_cast<int>(f * static_cast<double>(resid_c[i]))));
            }
        };
        if (total_b > spare_bytes_of(spare_reserve_c)) {
            std::vector<int> pl;
            double lo = 0.0, hi = 1.0;
            places_at(1.0, pl);
            if (spare_bytes_of(pl) <= total_b) {
                lo = 1.0;
            } else {
                for (int it = 0; it < 40; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    places_at(mid, pl);
                    if (spare_bytes_of(pl) <= total_b) lo = mid; else hi = mid;
                }
            }
            places_at(lo, pl);
            uint64_t used = spare_bytes_of(pl);
            for (;;) {   // what the rounding left over: one more place for the class with the lowest covered share that still fits
                int best = -1;
                double best_share = 1e30;
                for (int c = 0; c < K; ++c) {
                    const size_t i = static_cast<size_t>(c);
                    if (pl[i] >= cap_c[i] || used + geom_.stride[c] > total_b) continue;
                    const double share = resid_c[i] > 0 ? static_cast<double>(pl[i]) / static_cast<double>(resid_c[i]) : 1e29;
                    if (share < best_share) { best_share = share; best = c; }
                }
                if (best < 0) break;
                ++pl[static_cast<size_t>(best)];
                used += geom_.stride[best];
            }
            spare_c = pl;
        } else {
            spare_c = spare_reserve_c;
        }
    }
    int spare = 0;
    for (int c = 0; c < K; ++c) spare += spare_c[static_cast<size_t>(c)];
    file_keep_c_.assign(static_cast<size_t>(K), 0);
    for (int c = 0; c < K; ++c) file_keep_c_[static_cast<size_t>(c)] = file_tier_ ? std::min(256, spare_c[static_cast<size_t>(c)] / 4) : 0;
    file_keep_ = file_keep_c_[0];
    // The read floor per FIFO: what the widest window can take (its class' share of opt_.ssd_window_reads), which a trim keeps free
    file_floor_c_.assign(static_cast<size_t>(K), 0);
    if (file_tier_) {
        std::vector<int> n_cls(static_cast<size_t>(K), 0);
        for (int g = 0; g < N; ++g) ++n_cls[static_cast<size_t>(expert_cls_[static_cast<size_t>(g)])];
        for (int c = 0; c < K; ++c)
            file_floor_c_[static_cast<size_t>(c)] = ssd_read_floor(opt_.ssd_window_reads, n_cls[static_cast<size_t>(c)], N, file_keep_c_[static_cast<size_t>(c)], spare_c[static_cast<size_t>(c)]);
    }
    ramgeom_ = SlotClassGeom{};
    ramgeom_.n = K;
    int pool = 0;
    uint64_t pool_bytes = 0;
    for (int c = 0; c < K; ++c) {
        ramgeom_.first[c] = pool;
        ramgeom_.base[c] = 0;
        ramgeom_.stride[c] = geom_.stride[c];
        pool += nram_c[static_cast<size_t>(c)] + spare_c[static_cast<size_t>(c)];
        pool_bytes += static_cast<uint64_t>(nram_c[static_cast<size_t>(c)] + spare_c[static_cast<size_t>(c)]) * geom_.stride[c];
    }
    for (int c = K; c <= kMaxSlotClasses; ++c) ramgeom_.first[c] = pool;
    if (opt_.pinned_cap_bytes > 0 && pool_bytes > opt_.pinned_cap_bytes) {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "Not enough RAM that can be locked: needs %.1f GB, the system allows %.1f GB\nOptions: close other programs | a shorter --ctx-size | --kv int8 | a smaller level",
                      static_cast<double>(pool_bytes) / 1073741824.0, static_cast<double>(opt_.pinned_cap_bytes) / 1073741824.0);
        err = buf;
        return false;
    }
    {
        std::vector<int> ctr(static_cast<size_t>(K));
        for (int c = 0; c < K; ++c) ctr[static_cast<size_t>(c)] = ramgeom_.first[c];
        for (int g = 0; g < N; ++g) {
            if (expert_to_slot_[g] < 0 && keep_ram[static_cast<size_t>(g)]) ramix_[g] = ctr[expert_cls_[static_cast<size_t>(g)]]++;
        }
    }
    ram_host_.assign(pool, nullptr);
    ram_dev_.assign(pool, nullptr);
    constexpr int kChunkSlots = kRamChunkSlots;
    chunk_lo_.clear();
    std::vector<size_t> chunk_bytes;
    for (int c = 0; c < K; ++c) {   // every chunk holds slots of one class
        const size_t cstride = static_cast<size_t>(geom_.stride[c]);
        for (int c0 = ramgeom_.first[c]; c0 < ramgeom_.first[c + 1]; c0 += kChunkSlots) {
            const int n = std::min(kChunkSlots, ramgeom_.first[c + 1] - c0);
            const size_t bytes = static_cast<size_t>(n) * cstride;
            chunk_lo_.push_back(c0);
            void* buf = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!buf) {
                err = "ExpertCache::load_exclusive: VirtualAlloc of the RAM pool failed";
                return false;
            }
            ram_chunks_.push_back(buf);                       // locked below
            chunk_bytes.push_back(bytes);
            for (int i = 0; i < n; ++i) ram_host_[c0 + i] = static_cast<uint8_t*>(buf) + static_cast<size_t>(i) * cstride;
        }
    }
    chunk_lo_.push_back(pool);
    rings_.assign(static_cast<size_t>(K), Ring{});
    {
        int off = 0;
        for (int c = 0; c < K; ++c) {
            Ring& r = rings_[static_cast<size_t>(c)];
            r.off = off;
            r.cap = std::max(1, nram_c[static_cast<size_t>(c)] + spare_c[static_cast<size_t>(c)]);
            r.head = 0;
            r.len = spare_c[static_cast<size_t>(c)];
            off += r.cap;
        }
        spare_q_.assign(static_cast<size_t>(off), 0);
    }
    spare_cap_c_ = spare_c;
    spare_cap_ = spare_c[0];
    chunks_retired_ = 0;
    retired_order_.clear();
    holder_.assign(pool, -1);
    home_.assign(expert_to_slot_.size(), -1);
    qpos_.assign(pool, 0);
    for (int g = 0; g < N; ++g) {
        if (ramix_[g] >= 0) holder_[ramix_[g]] = g;
    }
    for (int c = 0; c < K; ++c) {
        for (int i = 0; i < spare_c[static_cast<size_t>(c)]; ++i) {
            const int sp = ramgeom_.first[c] + nram_c[static_cast<size_t>(c)] + i;
            spare_q_[static_cast<size_t>(rings_[static_cast<size_t>(c)].off + i)] = sp;
            qpos_[sp] = rings_[static_cast<size_t>(c)].off + i;
        }
    }
    // The spare RAM slots start as stale-valid homes instead of garbage. The loader reads every VRAM-resident expert from the file
    // anyway (through its staging buffer), so copying that blob into a spare slot costs one host memcpy and no extra allocation: the
    // slot is the same RAM slot the pool owns either way, and the FIFO reclaims it exactly like any stale home. An initial resident that
    // owns a home is evicted CLEAN (no write-back) while the home survives. Homes go to the highest slots first (the coldest residents
    // of a profile placement; also the prefill workspace lease and the KV carve-out take the tail, so those evictions are clean too).
    // A home is a slot of the expert's own class, or of a larger one when its class has none left.
    std::vector<int> init_home(N, -1);
    int n_init_home = 0;
    std::vector<int> homes_c(static_cast<size_t>(K), 0);
    {
        {
            // Every class gets copies of its own residents, in places of its own class. A resident that is likely to leave soon saves the most
            // (a copy turns its eviction into a clean one): the lowest profile probability first, ties to the higher slot (the prefill
            // workspace and the KV pages take the tail). The write-back of an eviction reclaims the OLDEST reclaimable place, so the places
            // without a copy come first in the FIFO and the copies follow in rising value: the most valuable copy is reclaimed last.
            for (int k = 0; k < K; ++k) {
                std::vector<std::pair<float, int>> cand;   // (profile probability, gid)
                for (int sl = num_slots_ - 1; sl >= 0; --sl) {
                    const int g = slot_to_expert_[sl];
                    if (g >= 0 && expert_cls_[static_cast<size_t>(g)] == k) cand.push_back({seed_p.empty() ? 0.0f : seed_p[static_cast<size_t>(g)], g});
                }
                std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                // a share of the places starts without a copy (the first of the FIFO): the first write-backs take those and keep the copies
                const int free_k = by_need ? std::min(spare_c[static_cast<size_t>(k)], (spare_c[static_cast<size_t>(k)] * kFreePct + 99) / 100) : 0;
                const int nk = std::min(spare_c[static_cast<size_t>(k)] - free_k, static_cast<int>(cand.size()));
                for (int j = 0; j < nk; ++j) {   // j = 0 is the most valuable copy: it takes the last place of the FIFO
                    const int g = cand[static_cast<size_t>(j)].second;
                    const int sp = ramgeom_.first[k] + nram_c[static_cast<size_t>(k)] + (spare_c[static_cast<size_t>(k)] - 1 - j);
                    init_home[g] = sp;
                    holder_[sp] = g;
                    home_[g] = sp;
                }
                homes_c[static_cast<size_t>(k)] = nk;
                n_init_home += nk;
            }
        }
    }

    bool cached_pass = false;
    {   // The start keeps the model file in spare memory for a first plan that has every expert on the card, or nearly (cache/direct_file.hpp). This pass places the final plan: when it leaves an expert off the
        // card, copies take all the RAM there is, and the file is read around the memory from here on.
        bool every_on_card = true;
        for (int g = 0; g < N && every_on_card; ++g) every_on_card = expert_to_slot_[static_cast<size_t>(g)] >= 0;
        if (!every_on_card && cached_reads_for(model_->model_path)) set_cached_reads("");
        cached_pass = cached_reads_for(model_->model_path);
    }
    // The pool's memory is locked before anybody writes there (memory/locked_ram.hpp says why); the card sees it at addresses of its own from now on.
    load_progress::step("locking the RAM");
    for (size_t k = 0; k + 1 < chunk_lo_.size(); ++k) {
        const int c0 = chunk_lo_[k], n = chunk_lo_[k + 1] - c0;
        const size_t cstride = static_cast<size_t>(ram_host_[static_cast<size_t>(c0 + (n > 1))] - ram_host_[static_cast<size_t>(c0)]);
        void* dp = nullptr;
        touch_pages(ram_chunks_[k], chunk_bytes[k]);
        cudaError_t ce = cudaHostRegister(ram_chunks_[k], chunk_bytes[k], cudaHostRegisterDefault);
        if (ce == cudaSuccess) ce = cudaHostGetDevicePointer(&dp, ram_chunks_[k], 0);
        if (ce != cudaSuccess) {
            err = std::string("ExpertCache::load_exclusive: cudaHostRegister failed: ") + cudaGetErrorString(ce);
            return false;
        }
        for (int i = 0; i < n; ++i) ram_dev_[static_cast<size_t>(c0 + i)] = static_cast<uint8_t*>(dp) + static_cast<size_t>(i) * cstride;
    }
    {   // The bytes: every expert once, to its slot on the card and to its place in RAM (a copy of one on the card has both), each compared with its checksum. Threads of their own read them, so that what
        // the start still has to do goes on meanwhile; whoever needs an expert waits in settle().
        std::vector<TensorPlace> place;
        place.reserve(static_cast<size_t>(N));
        for (int g = 0; g < N; ++g) {
            const int slot = expert_to_slot_[static_cast<size_t>(g)], home = slot < 0 ? ramix_[static_cast<size_t>(g)] : init_home[static_cast<size_t>(g)];
            if (slot < 0 && home < 0) continue;               // it stays in the model file, or the second card reads it
            const auto& ent = model_->expert_table[static_cast<size_t>(g)];
            place.push_back({g, ent.file_offset, ent.total_bytes, slot < 0 ? nullptr : slot_base(slot), home < 0 ? nullptr : ram_host_[static_cast<size_t>(home)]});
        }
        if (model_->verify_integrity && model_->sums.experts.size() < static_cast<size_t>(N)) { err = "integrity: the checksums of the experts are missing"; return false; }
        read_stop_ = false;
        read_err_.clear();
        reader_ = std::thread([this, place = std::move(place), cached_pass] {
            const auto from = std::chrono::steady_clock::now();
            cudaSetDevice(kMainDevice);
            const auto name = [](int g) { return "expert " + std::to_string(g % kNumExperts) + " of layer " + std::to_string(g / kNumExperts); };
            if (!TensorWalk{model_->model_path, model_->verify_integrity ? model_->sums.experts.data() : nullptr, name, cached_pass, kWalkThreads, &read_stop_}.run(place, read_err_)) {
                if (read_err_.empty()) read_err_ = "the experts could not be read";
                return;
            }
            uint64_t bytes = 0;
            for (const TensorPlace& p : place) bytes += p.bytes;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
            console::detail("  [experts] read %.1f GB in %.1f s, %.1f GB/s; the file %s\n", static_cast<double>(bytes) / 1e9, s, static_cast<double>(bytes) / 1e9 / std::max(s, 1e-3),
                         cached_pass ? "stays in the memory that the computer has to spare, for the next start" : "does not stay in memory");
        });
    }
    for (int g = 0; g < N; ++g)
        if (ramix_[static_cast<size_t>(g)] >= 0) loc_host_[static_cast<size_t>(g)] = ram_dev_[static_cast<size_t>(ramix_[static_cast<size_t>(g)])];

    int n_vram = 0;
    for (int sl = 0; sl < num_slots_; ++sl) n_vram += slot_to_expert_[static_cast<size_t>(sl)] >= 0 ? 1 : 0;
    stats_.ram_pool_slots = pool;
    stats_.ram_spare_slots = spare;
    stats_.ram_pool_bytes = pool_bytes;
    {   // the optional part of the reclaimable RAM (above the protected reserve): the copies that yield when cold KV needs the room
        const uint64_t all_b = spare_bytes_of(spare_c);
        stats_.ram_optional_bytes = all_b > spare_reserve_bytes ? all_b - spare_reserve_bytes : 0;
    }
    stats_.vram_resident_experts = n_vram;
    console::detail("  [experts] %d in VRAM, %d in RAM and room for %d more there, %d of them copies of experts in VRAM: %.2f GB of page-locked RAM\n",
                 n_vram, nram, spare, n_init_home, static_cast<double>(stats_.ram_pool_bytes) / (1024.0 * 1024.0 * 1024.0));
    refresh_all_lm_resident();
    return true;
}

void ExpertCache::settle() {
    if (reader_.joinable()) reader_.join();
}

bool ExpertCache::loaded(std::string& err) {
    settle();
    if (!read_err_.empty()) { err = read_err_; return false; }
    return true;
}

// ---- SSD tier ---------------------------------------------------------------------------------------------------------------

bool ExpertCache::file_open(std::string& err) {
    file_close();
    const size_t ring_bytes = sizeof(FileReq) * kFileRing;
    const size_t mapped_bytes = ring_bytes + 3 * 256;
    void* p = nullptr;
    if (cudaHostAlloc(&p, mapped_bytes, cudaHostAllocMapped) != cudaSuccess) { err = "SSD tier: cannot allocate the request ring"; return false; }
    std::memset(p, 0, mapped_bytes);
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess) { cudaFreeHost(p); err = "SSD tier: cannot map the request ring"; return false; }
    auto* hb = static_cast<uint8_t*>(p);
    auto* db = static_cast<uint8_t*>(dp);
    h_req_ring_ = reinterpret_cast<FileReq*>(hb);
    h_req_wr_ = reinterpret_cast<uint32_t*>(hb + ring_bytes);
    h_req_done_ = reinterpret_cast<uint32_t*>(hb + ring_bytes + 256);
    h_file_status_ = reinterpret_cast<int32_t*>(hb + ring_bytes + 512);
    d_req_ring_ = reinterpret_cast<FileReq*>(db);
    d_req_wr_ = reinterpret_cast<uint32_t*>(db + ring_bytes);
    d_req_done_ = reinterpret_cast<uint32_t*>(db + ring_bytes + 256);
    d_file_status_ = reinterpret_cast<int32_t*>(db + ring_bytes + 512);
    if (file_tier_ && !file_reader_start(err)) return false;  // an empty tier opens the file when it is entered: until then the file may stay in spare memory, where opening it around that would drop it
    if (file_tier_)
        console::detail("  [SSD tier] model-file reads go %s\n", opt_.ssd_cached ? "through the OS file cache: free RAM keeps the experts read last" : "around the OS file cache");
    else
        console::detail("  [SSD tier] armed and empty: every expert outside VRAM is in RAM; when RAM is given back to the PC the coldest of them can stay in the model file\n");
    reported_file_error_ = false;
    file_feeder_stop_.store(false);
    file_feeder_ = std::thread([this] { file_feeder_main(); });
    return true;
}

bool ExpertCache::file_reader_start(std::string& err) {
    if (file_reader_.is_open()) return true;
    if (!file_reader_.open(model_->model_path, 8, err, opt_.ssd_cached)) {
        err = "SSD tier: " + err;
        return false;
    }
    file_reader_.set_done_word(reinterpret_cast<volatile uint32_t*>(h_req_done_));
    return true;
}

void ExpertCache::file_close() {
    {
        std::lock_guard<std::mutex> lk(file_feeder_mu_);
        file_feeder_stop_.store(true);
    }
    file_feeder_cv_.notify_all();
    if (opt_.activity) opt_.activity->wake();
    if (file_feeder_.joinable()) file_feeder_.join();
    file_live_now_.store(false);
    file_reader_.close();
    file_stage_close();
    if (h_req_ring_) { cudaFreeHost(h_req_ring_); h_req_ring_ = nullptr; }
    h_req_wr_ = h_req_done_ = nullptr;
    h_file_status_ = nullptr;
    d_req_ring_ = nullptr;
    d_req_wr_ = d_req_done_ = nullptr;
    d_file_status_ = nullptr;
}

// Turns the planner's posted requests into reads of the model file straight into their RAM slots. It spins while cycles run (a read
// is on the critical path of the window that posted it) and sleeps between requests. While the armed tier is empty no request can be
// posted (the planner's switch is off): it waits until the tier is entered.
void ExpertCache::file_feeder_main() {
    uint32_t fed = 0;
    std::vector<FileRead> batch;
    unsigned idle = 0;
    while (!file_feeder_stop_.load(std::memory_order_relaxed)) {
        if (!file_live_now_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(file_feeder_mu_);
            file_feeder_cv_.wait(lk, [this] { return file_feeder_stop_.load() || file_live_now_.load(std::memory_order_acquire); });
            continue;
        }
        const uint32_t wr = *reinterpret_cast<volatile uint32_t*>(h_req_wr_);
        if (wr != fed) {
            batch.clear();
            for (uint32_t i = fed; i != wr; ++i) {
                const FileReq r = h_req_ring_[i & (kFileRing - 1)];
                const auto& ent = model_->expert_table[r.gid];
                batch.push_back(FileRead{ent.file_offset, ent.total_bytes, ram_host_[r.slot]});
            }
            file_reader_.submit(batch.data(), static_cast<int>(batch.size()));
            fed = wr;
            idle = 0;
            continue;
        }
        if (steady_ns() - file_wake_ns_.load(std::memory_order_relaxed) < 50'000'000ll) {
            _mm_pause();
            if ((++idle & 0x3FFu) == 0) std::this_thread::yield();
        } else if (opt_.activity && !opt_.activity->working()) {
            opt_.activity->wait([this] { return file_feeder_stop_.load() || opt_.activity->working(); });
        } else {
            precise_sleep_ms(1.0);   // idle: a cycle wakes the thread first (file_wake), so this only bounds the latency of the first read
        }
    }
}

std::string ExpertCache::file_error() {
    if (!file_armed_ || !h_file_status_) return std::string();
    std::string why;
    if (file_reader_.failed(&why) || file_stager_.reader().failed(&why)) return "SSD tier: " + why;
    volatile int32_t* st = reinterpret_cast<volatile int32_t*>(h_file_status_);
    if (*st & (1 | 4)) {
        const int32_t word = *st;
        *st &= ~(1 | 4 | 0xFFFF00);
        const int fail_cls = ((word >> 8) & 0xFF) - 1, fail_layer = ((word >> 16) & 0xFF) - 1;
        // two causes, two bits: the fill kernel saw no read complete for 30 s (bit 2), or the planner found no slot for a read (bit 0, with the class and
        // layer). Reads in flight when the host looks tell nothing: under a busy decode some always are.
        const uint64_t sub = file_reader_.submitted(), done = file_reader_.completed();
        const bool stalled = (word & 4) != 0;
        std::string lv;
        {   // the free read slots per FIFO and the cold experts that gave their slot up, for the log
            int l[kMaxSlotClasses] = {};
            const int n = std::min(geom_.n, kMaxSlotClasses);
            if (dev_active_ && dview_.spare_len) {
                cudaDeviceSynchronize();
                cudaMemcpy(l, dview_.spare_len, sizeof(int) * static_cast<size_t>(n), cudaMemcpyDeviceToHost);
            } else {
                for (int k = 0; k < n && k < static_cast<int>(rings_.size()); ++k) l[k] = rings_[static_cast<size_t>(k)].len;
            }
            int32_t tail[3] = {};   // slots taken, the scan's cursor, slots taken outside the lists (DeviceCacheView::sac)
            if (d_sac_) cudaMemcpy(tail, d_sac_ + static_cast<size_t>(kMaxSlotClasses) * kSacStride, sizeof(tail), cudaMemcpyDeviceToHost);
            lv = "free read slots per class [";
            for (int k = 0; k < n; ++k) lv += (k ? " " : "") + std::to_string(l[k]) + "/" + std::to_string(static_cast<size_t>(k) < file_floor_c_.size() ? file_floor_c_[static_cast<size_t>(k)] : 0);
            lv += "] (free/floor), cold experts that gave their slot up since the last trim " + std::to_string(tail[0]) + " (" + std::to_string(tail[2]) + " of them not listed)";
        }
        char at[80] = "";
        if (fail_cls >= 0) std::snprintf(at, sizeof(at), " (an expert of class %d in layer %d)", fail_cls, fail_layer);
        console::detail("  [SSD tier] %s%s: reads posted %llu, completed %llu; %s\n", stalled ? "no read completed for 30 s" : "no RAM slot was left for a read", console::ours(at),
                     static_cast<unsigned long long>(sub), static_cast<unsigned long long>(done), console::ours(lv));
        return stalled ? "no answer from the drive of the model for 30 s"
                       : "not enough RAM for the parts of the model that are read from the drive";
    }
    return std::string();
}

int ExpertCache::retire_ram_chunks(int want, const RetireNeeds& needs, std::string& err) {
    settle();
    if (want <= 0 || ram_chunks_.empty() || spare_q_.empty()) { err = "no RAM chunk to retire"; return 0; }
    drop_staged();   // chunks prepared for a take-back are not wanted any more
    const auto t_begin = std::chrono::steady_clock::now();
    RamMove mv;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    cudaDeviceSynchronize();
    const int K = static_cast<int>(rings_.size());
    const int pool = static_cast<int>(ram_host_.size());
    const int N = n_layers_ * kNumExperts;
    // What giving a chunk back costs: nothing for places without a copy, a stale copy (home) for each place that keeps one, and the heat of the experts that live
    // only in it (they stay in the model file with the SSD tier, or are copied to another place). Cheapest first: the copies go before the cold experts, the hot
    // experts last. A take-back goes the other way round (retired_order_).
    const int n_ch = static_cast<int>(ram_chunks_.size());
    auto chunk_of = [&](int sp) { return static_cast<int>(std::upper_bound(chunk_lo_.begin(), chunk_lo_.begin() + n_ch, sp) - chunk_lo_.begin()) - 1; };
    // With the SSD tier a read the planner posted may still be filling a slot: wait (bounded) until the reader is idle, and never take a chunk that holds
    // a slot a window claimed for a read whose bytes are not published (nothing may land in memory the system takes back, no window may find its slot gone).
    if (file_tier_) {
        const auto t_wait = std::chrono::steady_clock::now();
        while (file_reader_.completed() < file_reader_.submitted()) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wait).count() > 5.0) { err = "model-file reads are still in flight"; return 0; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    std::vector<RetireChunk> info(static_cast<size_t>(n_ch));
    for (int c = 0; c < n_ch; ++c) info[static_cast<size_t>(c)].index = c;
    for (int g = 0; g < N; ++g) {
        if (ramix_[g] < 0) continue;
        RetireChunk& ci = info[static_cast<size_t>(chunk_of(ramix_[g]))];
        ++ci.n_live;
        ci.heat += static_cast<double>(host_score(g));
        if (holder_[ramix_[g]] != g) ++ci.n_inflight;   // claimed for a read (or a write-back) whose bytes are not confirmed
    }
    for (int sp = 0; sp < pool; ++sp) {
        const int hh = holder_[sp];
        if (hh >= 0 && home_[hh] == sp) ++info[static_cast<size_t>(chunk_of(sp))].n_home;
    }
    std::vector<RetireChunk> usable;
    for (int c = 0; c < n_ch; ++c)
        if (ram_chunks_[c]) usable.push_back(info[static_cast<size_t>(c)]);
    const std::vector<int> order = ssd_retire_order(usable);
    // The pool as the decision sees it (cache/ram_retire.hpp): the FIFOs in their order, the experts that live only in RAM.
    RetirePool rp;
    rp.classes = K;
    rp.class_first.assign(ramgeom_.first, ramgeom_.first + K + 1);
    for (int k = 0; k < K; ++k) rp.class_bytes.push_back(geom_.stride[k]);
    rp.chunk_lo = chunk_lo_;
    rp.fifo.resize(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        const Ring& r = rings_[static_cast<size_t>(k)];
        for (int i = 0; i < r.len; ++i) rp.fifo[static_cast<size_t>(k)].push_back(spare_q_[static_cast<size_t>(r.off + (r.head + i) % r.cap)]);
    }
    for (int g = 0; g < N; ++g)
        if (ramix_[g] >= 0) rp.live.push_back(RetireLive{g, ramix_[g], geom_.n > 1 ? static_cast<int>(expert_cls_[static_cast<size_t>(g)]) : 0, host_score(g)});
    // The floor of the reclaimable slots that stay, per class prefix (the slots that hold a class and every larger one). With experts in the model file:
    // the keep levels of its reads (a victim can always go to the file). Without: the protected reserve, and the places one full prompt chunk's workspace
    // lease takes (the experts it displaces from the tail slots, + 16: the lease's own margin); a prompt after a deep give-back keeps its full chunk.
    // On top of both: the bytes of cold KV promised to the running requests that have not been yielded yet.
    RetireFloor floor;
    floor.prefix.assign(static_cast<size_t>(K), 0);
    {
        const std::vector<int>& base_c = file_tier_ ? file_keep_c_ : spare_reserve_c_;
        int pre = 0;
        for (int k = 0; k < K; ++k) {
            pre += k < static_cast<int>(base_c.size()) ? base_c[static_cast<size_t>(k)] : 0;
            floor.prefix[static_cast<size_t>(k)] = pre;
        }
        floor.total = file_tier_ ? std::max(file_keep_, 64) : 64;
        if (!file_tier_ && needs.lease_pages > 0) {
            std::vector<int> keys;
            lease_place_keys(needs.lease_pages, needs.lease_min_experts, keys);
            const std::vector<int> lease = lease_floor_prefix(keys, K, 16);
            for (int k = 0; k < K; ++k) floor.prefix[static_cast<size_t>(k)] = std::max(floor.prefix[static_cast<size_t>(k)], lease[static_cast<size_t>(k)]);
            floor.total = std::max(floor.total, lease.back());
        }
        floor.bytes = floor_bytes(floor.prefix, rp.class_bytes, needs.cold_bytes);
    }
    // Where the experts of a chunk that goes go: the model file when experts live there already (the reclaimable slots are the reads' places), else
    // reclaimable slots, and with the tier armed the model file for the coldest when those slots are too few.
    const RetireMode mode = file_tier_ ? RetireMode::File : file_armed_ ? RetireMode::CopyOrFile : RetireMode::Copy;
    RetirePlan plan = plan_ram_retire(rp, order, want, floor, mode);
    if (plan.dropped > 0 && !file_tier_) {   // the first experts to stay in the model file: the host reads must be there for the prompts that use them
        std::string ferr;
        if (!file_stager_.is_open() && !file_stage_open(ferr)) {
            console::detail("  [SSD tier] %s: a RAM give-back copies experts only\n", console::reason(ferr));
            plan = plan_ram_retire(rp, order, want, floor, RetireMode::Copy);
        }
    }
    if (plan.chunks.empty()) {
        err = mode == RetireMode::Copy ? "the reclaimable RAM slots that would be left are too few"
                                       : "the reclaimable RAM slots that would be left are below their floor (the reads of the model file, a prompt's workspace, promised cold KV)";
        return 0;
    }
    const std::vector<int>& chosen = plan.chunks;
    std::vector<char> gone(static_cast<size_t>(pool), 0);
    for (int c : chosen)
        for (int sp = chunk_lo_[static_cast<size_t>(c)]; sp < chunk_lo_[static_cast<size_t>(c) + 1]; ++sp) gone[static_cast<size_t>(sp)] = 1;
    // the FIFOs without the retired slots, in their order
    std::vector<std::vector<int>> ring(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        for (const int sp : rp.fifo[static_cast<size_t>(k)]) {
            if (gone[static_cast<size_t>(sp)]) {
                const int hh = holder_[sp];
                if (hh >= 0 && home_[hh] == sp) home_[hh] = -1;   // a stale-valid copy goes away: that expert's next eviction writes back
                holder_[sp] = -1;
            } else {
                ring[static_cast<size_t>(k)].push_back(sp);
            }
        }
    }
    for (const RetireMove& m : plan.moves) {   // relocation targets are the front of a FIFO (the oldest stale slots), in the plan's order
        const int g = m.gid, sp = m.from;
        if (m.to < 0) {   // stays in the model file
            ramix_[g] = -1;
            loc_host_[g] = nullptr;
            holder_[sp] = -1;
            ++n_file_only_;
            ++mv.dropped;
        } else {
            const int dst = m.to;
            const int hh = holder_[dst];
            if (hh >= 0 && home_[hh] == dst) home_[hh] = -1;
            const auto& ent = model_->expert_table[g];
            std::memcpy(ram_host_[dst], ram_host_[sp], static_cast<size_t>(ent.dn_offset) + ent.dn_bytes);
            ++mv.relocated;
            mv.copied_bytes += static_cast<uint64_t>(ent.dn_offset) + ent.dn_bytes;
            ramix_[g] = dst;
            loc_host_[g] = ram_dev_[dst];
            holder_[dst] = g;
            holder_[sp] = -1;
        }
    }
    for (int k = 0; k < K; ++k) {
        Ring& r = rings_[static_cast<size_t>(k)];
        const size_t tk = static_cast<size_t>(plan.take_front[static_cast<size_t>(k)]);
        r.head = 0;
        r.len = static_cast<int>(ring[static_cast<size_t>(k)].size() - tk);
        for (int i = 0; i < r.len; ++i) {
            const int sp = ring[static_cast<size_t>(k)][tk + static_cast<size_t>(i)];
            spare_q_[static_cast<size_t>(r.off + i)] = sp;
            qpos_[sp] = r.off + i;
        }
    }
    spare_cap_c_.resize(rings_.size());
    for (size_t k = 0; k < rings_.size(); ++k) spare_cap_c_[k] = rings_[k].len;
    spare_cap_ = rings_[0].len;
    const auto t_lock = std::chrono::steady_clock::now();
    for (int c : chosen) {
        cudaHostUnregister(ram_chunks_[c]);
        VirtualFree(ram_chunks_[c], 0, MEM_RELEASE);
        ram_chunks_[c] = nullptr;
        for (int sp = chunk_lo_[static_cast<size_t>(c)]; sp < chunk_lo_[static_cast<size_t>(c) + 1]; ++sp) { ram_host_[sp] = nullptr; ram_dev_[sp] = nullptr; }
        ++chunks_retired_;
        retired_order_.push_back(c);
    }
    ram_ptr_dirty_ = true;
    stats_.ram_pool_bytes = 0;
    for (int sp = 0; sp < pool; ++sp) if (ram_host_[sp]) stats_.ram_pool_bytes += geom_.stride[ram_class_of(sp)];
    if (mv.dropped > 0 && !file_tier_) {   // the first experts that live only in the model file: every rule of the tier applies from the next window on
        std::string ferr;
        file_tier_enter(ferr);             // (the host reads are open: nothing in it can fail any more)
    }
    const auto t_end = std::chrono::steady_clock::now();
    mv.lock_ms = std::chrono::duration<double, std::milli>(t_end - t_lock).count();
    mv.ms = std::chrono::duration<double, std::milli>(t_end - t_begin).count();
    last_ram_move_ = mv;
    return static_cast<int>(chosen.size());
}

// The tier is entered at a quiescent point once an expert lives only in the model file: the keep levels of the reads and the read floor of a load
// with an SSD tier (load_exclusive), from the reclaimable slots as they are now; the planner's switch on; the reader's thread awake.
bool ExpertCache::file_tier_enter(std::string& err) {
    if (file_tier_) return true;
    if (!file_armed_) { err = "SSD tier: not armed"; return false; }
    if (!file_reader_start(err)) return false;
    if (!file_stager_.is_open() && !file_stage_open(err)) return false;
    const int K = static_cast<int>(rings_.size());
    const int N = n_layers_ * kNumExperts;
    file_keep_c_.assign(static_cast<size_t>(K), 0);
    for (int k = 0; k < K; ++k) file_keep_c_[static_cast<size_t>(k)] = std::min(256, rings_[static_cast<size_t>(k)].len / 4);
    file_keep_ = K > 0 ? file_keep_c_[0] : 0;
    std::vector<int> n_cls(static_cast<size_t>(K), 0);
    for (int g = 0; g < N; ++g) ++n_cls[static_cast<size_t>(std::min(K - 1, static_cast<int>(expert_cls_[static_cast<size_t>(g)])))];
    file_floor_c_.assign(static_cast<size_t>(K), 0);
    for (int k = 0; k < K; ++k)
        file_floor_c_[static_cast<size_t>(k)] = ssd_read_floor(opt_.ssd_window_reads, n_cls[static_cast<size_t>(k)], N, file_keep_c_[static_cast<size_t>(k)], rings_[static_cast<size_t>(k)].len);
    file_tier_ = true;
    recount_file_only();
    file_live_upload();
    console::detail("  [SSD tier] %d experts now stay in the model file (RAM went back to the PC): they are read from the drive when they are used\n", n_file_only_);
    return true;
}

// Quiescent point, host tables current: once no expert lives only in the model file any more the tier is left (the paths without a tier, the pinned
// slots of the host reads freed); it is entered again by the next give-back that leaves experts there.
void ExpertCache::file_tier_follow() {
    if (!file_tier_ || !file_armed_) return;
    recount_file_only();
    if (n_file_only_ > 0) return;
    if (file_reader_.completed() < file_reader_.submitted()) return;   // (none can be pending at a quiescent point; a read in flight keeps the tier)
    file_tier_ = false;
    std::fill(file_keep_c_.begin(), file_keep_c_.end(), 0);
    std::fill(file_floor_c_.begin(), file_floor_c_.end(), 0);
    file_keep_ = 0;
    if (h_file_status_) *reinterpret_cast<volatile int32_t*>(h_file_status_) &= ~(2 | 8);   // a trim asked for before is moot
    file_live_upload();
    file_stage_close();
    console::detail("  [SSD tier] every expert is in VRAM or RAM again: the tier is armed and empty\n");
}

void ExpertCache::file_live_upload() {
    if (d_file_live_ == nullptr) return;
    int32_t w[1 + kMaxSlotClasses] = {};
    w[0] = file_tier_ ? 1 : 0;
    for (int k = 0; k < kMaxSlotClasses && k < static_cast<int>(file_keep_c_.size()); ++k) w[1 + k] = file_tier_ ? file_keep_c_[static_cast<size_t>(k)] : 0;
    cudaMemcpy(d_file_live_, w, sizeof(w), cudaMemcpyHostToDevice);
    {
        std::lock_guard<std::mutex> lk(file_feeder_mu_);
        file_live_now_.store(file_tier_, std::memory_order_release);
    }
    file_feeder_cv_.notify_all();
}

bool ExpertCache::stage_ram_chunks(int want) {
    if (stage_busy_.load()) return false;
    if (stage_thread_.joinable()) stage_thread_.join();
    std::vector<int> todo;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        int have = static_cast<int>(staged_.size());
        for (auto it = retired_order_.rbegin(); it != retired_order_.rend() && have < want; ++it) {   // the chunk given back last (the most costly one) first
            const int c = *it;
            bool taken = false;
            for (const auto& sc : staged_) taken = taken || sc.idx == c;
            if (taken) continue;
            todo.push_back(c);
            ++have;
        }
    }
    if (todo.empty()) return true;
    stage_busy_.store(true);
    stage_thread_ = std::thread([this, todo] {
        cudaSetDevice(0);
        for (int c : todo) {
            const auto t0 = std::chrono::steady_clock::now();
            const size_t bytes = chunk_bytes(c);
            std::string why;
            void* buf = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            void* dp = nullptr;
            if (!buf) {
                why = "VirtualAlloc of a RAM chunk failed";
            } else if (cudaHostRegister(buf, bytes, cudaHostRegisterDefault) != cudaSuccess) {
                cudaGetLastError();
                VirtualFree(buf, 0, MEM_RELEASE);
                why = "cudaHostRegister of a RAM chunk failed";
            } else if (cudaHostGetDevicePointer(&dp, buf, 0) != cudaSuccess) {
                cudaGetLastError();
                cudaHostUnregister(buf);
                VirtualFree(buf, 0, MEM_RELEASE);
                why = "cudaHostGetDevicePointer of a RAM chunk failed";
            }
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (!why.empty()) { stage_err_ = why; break; }
            staged_.push_back(StagedChunk{c, buf, dp, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()});
        }
        stage_busy_.store(false);
        if (opt_.wake) opt_.wake();
    });
    return false;
}

int ExpertCache::ram_chunks_staged() const {
    std::lock_guard<std::mutex> lk(stage_mu_);
    return static_cast<int>(staged_.size());
}

// Frees chunks that were staged but not swapped in (the system asked for memory again, or the cache is closing).
void ExpertCache::drop_staged() {
    if (stage_thread_.joinable()) stage_thread_.join();
    std::lock_guard<std::mutex> lk(stage_mu_);
    for (auto& sc : staged_) {
        cudaHostUnregister(sc.buf);
        VirtualFree(sc.buf, 0, MEM_RELEASE);
    }
    staged_.clear();
}

int ExpertCache::restore_ram_chunks(int want, std::string& err) {
    if (want <= 0 || chunks_retired_ == 0) { err = "no retired RAM chunk"; return 0; }
    const auto t_begin = std::chrono::steady_clock::now();
    if (ram_chunks_staged() == 0) {   // nothing was prepared in the background: prepare now and wait
        stage_ram_chunks(want);
        if (stage_thread_.joinable()) stage_thread_.join();
    }
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    cudaDeviceSynchronize();
    const int pool = static_cast<int>(ram_host_.size());
    int done = 0;
    double bg_ms = 0;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        auto pos_of = [&](int c) { return static_cast<int>(std::find(retired_order_.begin(), retired_order_.end(), c) - retired_order_.begin()); };
        std::sort(staged_.begin(), staged_.end(), [&](const StagedChunk& a, const StagedChunk& b) { return pos_of(a.idx) > pos_of(b.idx); });
        size_t used = 0;
        while (used < staged_.size() && done < want) {
            const StagedChunk& sc = staged_[used];
            const int c = sc.idx;
            const int n = static_cast<int>(chunk_slots(c));
            const int k = chunk_class(c);
            const size_t cstride = static_cast<size_t>(geom_.stride[k]);
            if (rings_[static_cast<size_t>(k)].len + n > rings_[static_cast<size_t>(k)].cap) { err = "the reclaimable-slot FIFO has no room for another chunk"; break; }
            ram_chunks_[c] = sc.buf;
            for (int i = 0; i < n; ++i) {
                const int sp = chunk_lo_[static_cast<size_t>(c)] + i;
                ram_host_[sp] = static_cast<uint8_t*>(sc.buf) + static_cast<size_t>(i) * cstride;
                ram_dev_[sp] = static_cast<uint8_t*>(sc.dev) + static_cast<size_t>(i) * cstride;
                holder_[sp] = -1;
                ring_push(k, sp);
            }
            bg_ms += sc.ms;
            --chunks_retired_;
            retired_order_.erase(std::remove(retired_order_.begin(), retired_order_.end(), c), retired_order_.end());
            ++done;
            ++used;
        }
        staged_.erase(staged_.begin(), staged_.begin() + static_cast<long>(used));
        if (done == 0 && err.empty()) err = stage_err_.empty() ? std::string("no RAM chunk could be prepared") : stage_err_;
    }
    if (done > 0) {
        RamMove mv;
        mv.background_ms = bg_ms;
        mv.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
        last_ram_move_ = mv;
        spare_cap_c_.resize(rings_.size());
        for (size_t k = 0; k < rings_.size(); ++k) spare_cap_c_[k] = rings_[k].len;
        spare_cap_ = rings_[0].len;
        ram_ptr_dirty_ = true;
        stats_.ram_pool_bytes = 0;
        for (int sp = 0; sp < pool; ++sp) if (ram_host_[sp]) stats_.ram_pool_bytes += geom_.stride[ram_class_of(sp)];
    }
    return done;
}

// ---- SSD tier: trims (cache/ssd_slots.hpp has the policy) ----------------------------------------------------------------------

void ExpertCache::trim_reset() {
    trim_cfg_ = SsdTrimConfig{};
    trim_track_.clear();
    trim_slots_seen_.clear();
    trim_last_ns_ = 0;
    trim_latched_ = false;
    trim_reads_refill_ = 0;
    trim_budget_ = 0;
    trim_drain_ = 1.0;
    trim_reads_sum_ = 0.0;
    trim_reads_trim_ = 0;
    trim_reads_prev_ = 0;
    trim_reads_peak_ = 0.0;
    sac_img_.clear();
}

void ExpertCache::trim_begin() {
    const int K = static_cast<int>(rings_.size());
    if (trim_track_.size() == static_cast<size_t>(K)) return;
    trim_cfg_ = {};
    trim_track_.assign(static_cast<size_t>(K), SsdFifoTrack{});
    for (int k = 0; k < K; ++k) trim_track_[static_cast<size_t>(k)].base = rings_[static_cast<size_t>(k)].len;
    trim_slots_seen_.assign(static_cast<size_t>(K), 0);
    for (size_t sp = 0; sp < ram_host_.size(); ++sp)
        if (ram_host_[sp]) ++trim_slots_seen_[static_cast<size_t>(ram_class_of(static_cast<int>(sp)))];
    trim_last_ns_ = steady_ns();
    trim_reads_prev_ = trim_reads_trim_ = h_req_wr_ ? *reinterpret_cast<volatile uint32_t*>(h_req_wr_) : 0;
}

void ExpertCache::trim_note_refill(const std::vector<int>& listed) {
    const int K = static_cast<int>(rings_.size());
    if (K <= 0 || static_cast<int>(listed.size()) < K || trim_track_.size() != static_cast<size_t>(K)) return;
    // each FIFO's share of the reads: what it gave out (decayed); before anything was measured, the experts that live only in the file by their
    // class (a read takes a slot of its own class first)
    std::vector<double> share(static_cast<size_t>(K), 0.0);
    double tot = 0.0;
    for (int k = 0; k < K; ++k) tot += (share[static_cast<size_t>(k)] = trim_track_[static_cast<size_t>(k)].demand);
    if (tot <= 0.0) {
        const int N = n_layers_ * kNumExperts;
        for (int g = 0; g < N; ++g)
            if (expert_to_slot_[static_cast<size_t>(g)] < 0 && ramix_[static_cast<size_t>(g)] < 0 && !peer_owned(g)) share[static_cast<size_t>(expert_cls_[static_cast<size_t>(g)])] += 1.0;
    }
    std::vector<int> len(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) len[static_cast<size_t>(k)] = rings_[static_cast<size_t>(k)].len;
    trim_budget_ = ssd_read_budget(len.data(), listed.data(), share.data(), K, trim_cfg_.budget_margin, trim_cfg_.share_floor);
    trim_drain_ = ssd_drain_per_read(tot, trim_reads_sum_);
    trim_reads_refill_ = h_req_wr_ ? *reinterpret_cast<volatile uint32_t*>(h_req_wr_) : 0;
}

void ExpertCache::trim_book_taken() {
    if (sac_img_.empty() || trim_track_.empty() || d_sac_ == nullptr) return;
    const int K = std::min({static_cast<int>(rings_.size()), static_cast<int>(trim_track_.size()), kMaxSlotClasses});
    int32_t hdr[kMaxSlotClasses][2] = {};   // per class: entries, next to try (the planner went past every entry before it)
    if (cudaMemcpy2D(hdr, 2 * sizeof(int32_t), d_sac_, static_cast<size_t>(kSacStride) * sizeof(int32_t), 2 * sizeof(int32_t), static_cast<size_t>(K),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    for (int k = 0; k < K; ++k) {
        const int32_t* rec = sac_img_.data() + static_cast<size_t>(k) * kSacStride;
        const int upto = std::min(hdr[k][1], rec[0]);
        for (int i = 0; i < upto; ++i) {   // an entry passed over and still in RAM (busy, or routed by that layer) did not give its slot up
            const int g = rec[2 + 2 * i];
            if (g >= 0 && g < static_cast<int>(ramix_.size()) && ramix_[static_cast<size_t>(g)] < 0 && expert_to_slot_[static_cast<size_t>(g)] < 0)
                ++trim_track_[static_cast<size_t>(k)].sac_taken;
        }
    }
}

bool ExpertCache::file_trim_due() {
    if (!file_tier_ || !h_file_status_ || !h_req_wr_) return false;
    if (trim_latched_) return true;
    const uint32_t reads = *reinterpret_cast<volatile uint32_t*>(h_req_wr_);
    // the reads between two checks are about one window's: each window still in flight (the queue holds two) may post that many before the
    // quiescent point
    trim_reads_peak_ = std::max(static_cast<double>(reads - trim_reads_prev_), trim_reads_peak_ * (15.0 / 16.0));
    trim_reads_prev_ = reads;
    const int32_t st = *reinterpret_cast<volatile int32_t*>(h_file_status_);
    const bool few = (st & 2) != 0;   // (bit 3, the lists ran dry, always comes with it)
    if (!few) return false;
    const double since = static_cast<double>(steady_ns() - trim_last_ns_) * 1e-9;
    const double in_flight = 2.0 * std::ceil(trim_reads_peak_) + 64.0;
    const double used = (static_cast<double>(static_cast<uint32_t>(reads - trim_reads_refill_)) + in_flight) * trim_drain_;
    trim_latched_ = ((st & 8) != 0 && since >= trim_cfg_.min_spacing_s) || ssd_trim_due(few, since, static_cast<long long>(std::ceil(used)), trim_budget_, trim_cfg_);
    return trim_latched_;
}

int ExpertCache::trim_ram_tier() {
    if (!file_tier_) return 0;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();   // (books the listed experts that gave their slot up)
    cudaDeviceSynchronize();
    if (h_file_status_) *reinterpret_cast<volatile int32_t*>(h_file_status_) &= ~(2 | 8);
    trim_latched_ = false;
    trim_begin();
    const int K = static_cast<int>(rings_.size());
    const int N = n_layers_ * kNumExperts;
    const int64_t now = steady_ns();
    std::vector<int> slots_c(static_cast<size_t>(K), 0);   // RAM slots per class now (chunks given back to the system are not counted)
    for (size_t sp = 0; sp < ram_host_.size(); ++sp)
        if (ram_host_[sp]) ++slots_c[static_cast<size_t>(ram_class_of(static_cast<int>(sp)))];
    // a give-back or a take-back since the last trim changed the FIFOs by whole chunks: that difference is not consumption
    const bool rebase = slots_c != trim_slots_seen_;
    const double dt = static_cast<double>(now - trim_last_ns_) * 1e-9;
    const uint32_t reads_now = h_req_wr_ ? *reinterpret_cast<volatile uint32_t*>(h_req_wr_) : 0;
    if (!rebase) trim_reads_sum_ = ssd_demand_update(trim_reads_sum_, static_cast<int>(std::min<uint32_t>(reads_now - trim_reads_trim_, 0x7FFFFFFFu)), dt, trim_cfg_.half_life_s);
    trim_reads_trim_ = reads_now;
    std::vector<std::vector<TrimCandidate>> cand(static_cast<size_t>(K));   // the RAM-tier experts (bytes published), per class of their slot
    for (int g = 0; g < N; ++g) {
        const int sp = ramix_[static_cast<size_t>(g)];
        if (sp < 0 || holder_[static_cast<size_t>(sp)] != g) continue;
        cand[static_cast<size_t>(ram_class_of(sp))].push_back(TrimCandidate{g, host_score(g), window_ - last_[static_cast<size_t>(g)] < trim_cfg_.recent_steps});
    }
    int freed = 0;
    for (int k = 0; k < K; ++k) {   // per FIFO: up to its high-water mark, the coldest experts of its class that were not used recently go back to the file
        const size_t ik = static_cast<size_t>(k);
        Ring& r = rings_[ik];
        const SsdTrimPolicy pol{file_keep_c_[ik], slots_c[ik], ik < file_floor_c_.size() ? file_floor_c_[ik] : 0, ssd_trim_base(file_keep_c_[ik], slots_c[ik], K)};
        const int target = ssd_trim_target(trim_track_[ik], pol, r.len, dt, rebase, trim_cfg_);
        for (const int g : ssd_pick_returns(std::move(cand[ik]), target - r.len)) {
            const int sp = ramix_[static_cast<size_t>(g)];
            ramix_[static_cast<size_t>(g)] = -1;
            loc_host_[static_cast<size_t>(g)] = nullptr;
            holder_[static_cast<size_t>(sp)] = -1;
            ring_push(k, sp);
            ++n_file_only_;
            ++freed;
        }
        trim_track_[ik].base = r.len;
    }
    trim_slots_seen_ = slots_c;
    trim_last_ns_ = now;
    return freed;
}

const uint8_t* ExpertCache::file_stage(int gid, int& token, std::string& err) {
    token = -1;
    if (!file_tier_ || !file_stager_.is_open()) { err = "ExpertCache::file_stage: no SSD tier"; return nullptr; }
    const auto& ent = model_->expert_table[gid];
    std::string why;
    const uint8_t* p = file_stager_.take(StageRecord{gid, ent.file_offset, ent.total_bytes}, token, why);
    if (!p) err = "SSD tier: " + why;
    return p;
}

void ExpertCache::file_release(int token, cudaStream_t after) {
    if (token < 0 || token >= kBounceSlots) return;
    cudaEventRecord(bounce_ev_[token], after);   // the slot is read again only once this copy has run
    file_stager_.release(token);
}

void ExpertCache::file_post(const int* gids, int n) {
    if (!file_tier_ || !file_stager_.is_open() || gids == nullptr || n <= 0) return;
    std::vector<StageRecord> recs;
    recs.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto& ent = model_->expert_table[static_cast<size_t>(gids[i])];
        recs.push_back(StageRecord{gids[i], ent.file_offset, ent.total_bytes});
    }
    file_stager_.post(recs.data(), n);
}

void ExpertCache::file_post_clear() {
    if (file_stager_.is_open()) file_stager_.clear();
}

// The host reads (prefill, warm-up): pinned bounce slots with one copy event each, and the stager, whose reader keeps 8 reads in flight.
bool ExpertCache::file_stage_open(std::string& err) {
    file_stage_close();
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_bounce_), static_cast<size_t>(kBounceSlots) * slot_stride_, cudaHostAllocDefault) != cudaSuccess) {
        h_bounce_ = nullptr;
        err = "SSD tier: cannot allocate the bounce slots";
        return false;
    }
    std::vector<uint8_t*> slots;
    for (int t = 0; t < kBounceSlots; ++t) {
        cudaEventCreateWithFlags(&bounce_ev_[t], cudaEventDisableTiming);
        slots.push_back(h_bounce_ + static_cast<size_t>(t) * slot_stride_);
    }
    // a slot is read into again once the copy out of it (recorded by file_release) has run; an event never recorded is complete
    auto reusable = [this](int t) { return cudaEventQuery(bounce_ev_[t]) != cudaErrorNotReady; };
    if (!file_stager_.open(model_->model_path, 8, opt_.ssd_cached, std::move(slots), slot_stride_, reusable, err)) {
        err = "SSD tier: " + err;
        return false;
    }
    return true;
}

void ExpertCache::file_stage_close() {
    file_stager_.close();   // drains the reads in flight: nothing lands in a bounce slot after this
    for (auto& ev : bounce_ev_) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    if (h_bounce_) { cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
}

void ExpertCache::reset_stats() {
    if (dev_ready_) {
        fetch_device_stats(dev_stats_reset_);
        if (dev_active_ && dview_.spare_len) cudaMemcpy(free_at_reset_, dview_.spare_len, sizeof(int) * static_cast<size_t>(geom_.n), cudaMemcpyDeviceToHost);
        else for (int k = 0; k < geom_.n && k < static_cast<int>(rings_.size()); ++k) free_at_reset_[k] = rings_[static_cast<size_t>(k)].len;
    }
    stats_.total_lookups = 0;
    stats_.vram_hits = 0;
    stats_.ram_misses = 0;
    stats_.pcie_bytes_transferred = 0;
    host_evictions_ = host_evictions_written_ = 0;
}

float ExpertCache::host_score(int gid) const {
    const float age = static_cast<float>(window_ - last_[gid]);
    const float wf = opt_.fast_weight / opt_.fast_half_life;
    const float ws = (1.0f - opt_.fast_weight) / opt_.slow_half_life;
    return wf * fast_[gid] * std::exp2(-age / opt_.fast_half_life) + ws * slow_[gid] * std::exp2(-age / opt_.slow_half_life);
}

void ExpertCache::host_touch(int gid) {
    const float age = static_cast<float>(window_ - last_[gid]);
    fast_[gid] = fast_[gid] * std::exp2(-age / opt_.fast_half_life) + 1.0f;
    slow_[gid] = slow_[gid] * std::exp2(-age / opt_.slow_half_life) + 1.0f;
    last_[gid] = window_;
}

int ExpertCache::victim_dest_class_host(int old_gid, bool& leave) const {
    leave = true;
    if (old_gid < 0) return -1;
    const int kw = ring_pick(expert_cls_[static_cast<size_t>(old_gid)]);
    if (file_tier_ && (kw < 0 || rings_[static_cast<size_t>(kw)].len <= file_keep_c_[static_cast<size_t>(kw)])) return -1;
    const int h = home_[static_cast<size_t>(old_gid)];
    if (h >= 0) return ram_class_of(h);
    leave = kw >= 0;
    return kw;
}

bool ExpertCache::xchg_slack_ok_host(int d, int r) const {
    int pre = 0, fl = 0;
    for (int k = 0; k < r && k < static_cast<int>(rings_.size()); ++k) {
        pre += rings_[static_cast<size_t>(k)].len;
        fl += xchg_floor_[k];
        if (k >= d && pre - 1 < fl) return false;
    }
    return true;
}

// Free slots first, then the lowest decayed frequency (ties: lowest slot). Slots of the current pass (epoch) are never taken. The slot must be of
// a class that holds the incoming expert, and its expert must be able to leave (a clean eviction, or a reclaimable RAM slot of its class).
// Several classes (balanced exchange): among those the lowest-scoring victim that takes a RAM place of at least the class of the place the
// incoming expert gives back wins; when there is none the plain lowest score does (a host path has no bypass: it must find a slot).
int ExpertCache::acquire_freq_slot(int incoming_gid) {
    victim_old_ = -1;
    const int need_cls = geom_.n > 1 ? expert_cls_[static_cast<size_t>(incoming_gid)] : 0;
    const int limit = borrowed_lo_ >= 0 ? borrowed_lo_ : num_active_.load();
    if (used_slots_ < limit && slot_to_expert_[used_slots_] < 0 && (geom_.n == 1 || slot_class(used_slots_) <= need_cls)) {
        stats_.occupied_slots = used_slots_ + 1;
        return used_slots_++;
    }
    int best = -1, bal = -1;
    float best_sc = 0.0f, bal_sc = 0.0f;
    const bool xch = xchg_on_ && geom_.n > 1;
    const int rcls = (xch && ramix_[static_cast<size_t>(incoming_gid)] >= 0) ? ram_class_of(ramix_[static_cast<size_t>(incoming_gid)]) : 0;
    for (int s = 0; s < limit; ++s) {
        if (slot_epoch_[s] == cur_epoch_) continue;
        if (geom_.n > 1 && slot_class(s) > need_cls) continue;
        const int g = slot_to_expert_[s];
        if (g >= 0 && geom_.n > 1 && !can_leave_vram(g)) continue;
        const float sc = (g < 0) ? -1.0f : host_score(g);
        if (best < 0 || sc < best_sc) {
            best = s;
            best_sc = sc;
        }
        if (xch && (bal < 0 || sc < bal_sc)) {
            bool leave = true;
            const int d = victim_dest_class_host(g, leave);
            if (leave && (d < 0 || d >= rcls)) { bal = s; bal_sc = sc; }
        }
    }
    if (best < 0) return -1;
    if (xch) {
        if (bal >= 0) {
            if (bal != best) ++host_xchg_balanced_;
            best = bal;
        } else {
            ++host_xchg_deficit_;
        }
    }
    victim_old_ = slot_to_expert_[best];
    if (victim_old_ >= 0) expert_to_slot_[victim_old_] = -1;
    slot_to_expert_[best] = -1;
    return best;
}

const uint8_t* ExpertCache::exclusive_swap_host(int gid, int slot, int old_gid, cudaStream_t stream) {
    settle();
    const int rr = ramix_[gid];   // -1: the expert comes from the model file (SSD tier) and has no RAM slot to give back
    const uint8_t* src = rr >= 0 ? ram_host_[rr] : nullptr;
    uint8_t* base = slot_base(slot);
    auto make_reclaimable = [&](int sp) { ring_push(ram_class_of(sp), sp); };
    if (old_gid >= 0) {
        ++host_evictions_;
        const int h = home_[old_gid];
        const int kw = ring_pick(expert_cls_[static_cast<size_t>(old_gid)]);   // the FIFO a write-back of the victim takes its slot from
        if (file_tier_ && (kw < 0 || rings_[static_cast<size_t>(kw)].len <= file_keep_c_[static_cast<size_t>(kw)])) {   // few reclaimable slots: the victim is not kept in RAM, the file has it
            if (h >= 0) { home_[old_gid] = -1; holder_[h] = -1; }
            ramix_[old_gid] = -1;
            loc_host_[old_gid] = nullptr;
            if (rr >= 0) make_reclaimable(rr);
        } else if (h >= 0) {   // clean: the victim's stale-valid RAM slot is still intact -> take it back, no write
            home_[old_gid] = -1;
            ramix_[old_gid] = h;
            loc_host_[old_gid] = ram_dev_[h];
            const int pos = qpos_[h];
            const int kh = ram_class_of(h);
            if (rr >= 0 && ram_class_of(rr) == kh) {
                spare_q_[pos] = rr;
                qpos_[rr] = pos;
            } else {   // the slot leaves its FIFO (the youngest entry fills the hole); the promoted expert's slot joins the FIFO of its own class
                ring_remove(kh, pos);
                if (rr >= 0) make_reclaimable(rr);
            }
        } else {        // reclaim the oldest stale slot and write the victim into it (queued D2H before the H2D below)
            ++host_evictions_written_;
            const int sp = ring_pop(kw);
            const int hh = holder_[sp];
            if (hh >= 0) home_[hh] = -1;
            holder_[sp] = old_gid;
            const auto& oe = model_->expert_table[old_gid];
            const size_t ob = static_cast<size_t>(oe.dn_offset) + static_cast<size_t>(oe.dn_bytes);
            cudaMemcpyAsync(ram_host_[sp], base, ob, cudaMemcpyDeviceToHost, stream);
            ramix_[old_gid] = sp;
            loc_host_[old_gid] = ram_dev_[sp];
            if (rr >= 0) make_reclaimable(rr);
        }
    } else if (rr >= 0) {   // free VRAM slot: nothing to evict, rr just becomes reclaimable
        make_reclaimable(rr);
    }
    home_[gid] = rr;
    ramix_[gid] = -1;
    loc_host_[gid] = base;
    return src;
}

void ExpertCache::admit_prepare(int layer_limit, int max_n) {
    admit_q_.clear();
    admit_used_.clear();
    admit_qi_ = 0;
    if (max_n <= 0) return;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    const int limit = borrowed_lo_ >= 0 ? borrowed_lo_ : num_active_.load();
    for (int sl = 0; sl < limit; ++sl) {
        const int g = slot_to_expert_[sl];
        if (g < 0 || g / kNumExperts >= layer_limit) continue;   // (layers >= layer_limit may still be referenced by staged / decoded jobs in flight)
        if (home_[g] < 0) continue;   // only CLEAN victims: a dirty one is a copy back to RAM on the compute stream
        admit_q_.push_back({host_score(g), sl});
    }
    const size_t k = std::min<size_t>(static_cast<size_t>(max_n), admit_q_.size());
    std::partial_sort(admit_q_.begin(), admit_q_.begin() + static_cast<long>(k), admit_q_.end());
    admit_q_.resize(k);
    admit_used_.assign(k, 0);
}

bool ExpertCache::admit_swap(int gid, float p, const uint8_t* src_vram, size_t bytes, cudaStream_t s) {
    settle();
    if (admit_qi_ >= admit_q_.size() || gid < 0 || expert_to_slot_[gid] >= 0 || ramix_[gid] < 0) return false;
    LayoutWrite lw(*this);
    // the lowest-scoring victim whose slot is of a class that holds the expert (the entries are sorted; one class: the next unused one)
    const int need_cls = geom_.n > 1 ? expert_cls_[static_cast<size_t>(gid)] : 0;
    size_t qi = admit_qi_;
    while (qi < admit_q_.size() && (admit_used_[qi] || (geom_.n > 1 && slot_class(admit_q_[qi].second) > need_cls))) ++qi;
    if (qi >= admit_q_.size()) return false;
    if (xchg_on_ && geom_.n > 1) {   // balanced exchange: a victim whose home is of at least the class of the place this expert gives back, else a deficit above the floors
        const int rcls = ram_class_of(ramix_[static_cast<size_t>(gid)]);
        size_t pick = SIZE_MAX, fb = SIZE_MAX;
        int seen = 0;
        for (size_t q = qi; q < admit_q_.size() && seen < PlanSearch::kMaxExamined; ++q) {
            if (admit_used_[q] || slot_class(admit_q_[q].second) > need_cls) continue;
            ++seen;
            bool leave = true;
            const int d = victim_dest_class_host(slot_to_expert_[admit_q_[q].second], leave);
            if (!leave) continue;
            if (d < 0 || d >= rcls) { pick = q; break; }
            if (fb == SIZE_MAX && xchg_slack_ok_host(d, rcls)) fb = q;
        }
        if (pick != SIZE_MAX) { if (pick != qi) ++host_xchg_balanced_; }
        else if (fb != SIZE_MAX) { pick = fb; ++host_xchg_deficit_; }
        else { ++host_xchg_refused_; return false; }
        qi = pick;
    }
    const float best_sc = admit_q_[qi].first;
    const int best = admit_q_[qi].second;
    const int old_gid = slot_to_expert_[best];
    if (old_gid < 0) return false;
    seed_freq(gid, p);   // (the prefill seeded it already with the same value when it saw the layer's routing)
    if (!(host_score(gid) > best_sc)) return false;   // admission control: the victims are sorted, a later one would not be lower
    admit_used_[qi] = 1;
    while (admit_qi_ < admit_q_.size() && admit_used_[admit_qi_]) ++admit_qi_;
    expert_to_slot_[old_gid] = -1;
    slot_to_expert_[best] = gid;
    expert_to_slot_[gid] = best;
    exclusive_swap_host(gid, best, old_gid, s);   // tables + (dirty victim) D2H of the slot on `s`, ordered before the copy below
    cudaMemcpyAsync(slot_base(best), src_vram, bytes, cudaMemcpyDeviceToDevice, s);
    return true;
}

bool ExpertCache::lend_tail(int n, int min_experts, TailLoan& loan) {
    settle();
    loan = TailLoan{};
    if (n <= 0 || n > lendable_slots(min_experts)) return false;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    const uint64_t end_bytes = active_bytes();
    const uint64_t borrow_bytes = static_cast<uint64_t>(n) * slot_stride_;
    if (borrow_bytes > end_bytes) return false;
    const uint64_t lo_bytes = end_bytes - borrow_bytes;
    loan.lo = slots_in_prefix(lo_bytes);
    loan.hi = num_active_.load();
    loan.used_before = used_slots_;
    loan.gids.assign(slot_to_expert_.begin() + loan.lo, slot_to_expert_.begin() + loan.hi);
    uint8_t* p = borrow_tail(n, min_experts);
    if (!p) {
        loan = TailLoan{};
        return false;
    }
    loan.base = p;
    return true;
}

bool ExpertCache::return_tail(TailLoan& loan, cudaStream_t s, std::string& err) {
    settle();
    if (!loan.active()) return true;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    cudaStreamSynchronize(s);
    end_borrow();
    bool ok = true;
    for (size_t i = 0; i < loan.gids.size() && ok; ++i) {
        const int gid = loan.gids[i];
        if (gid < 0) continue;
        const int slot = loan.lo + static_cast<int>(i);
        const auto& e = model_->expert_table[gid];
        const size_t bytes = static_cast<size_t>(e.dn_offset) + e.dn_bytes;
        const uint8_t* src = nullptr;
        int token = -1;
        if (ramix_[gid] >= 0) {
            src = ram_host_[ramix_[gid]];
        } else if (file_tier_) {
            src = file_stage(gid, token, err);   // the expert went back to the model file
            if (!src) { ok = false; break; }
        } else {
            err = "expert cache: a lent expert has no copy to come back from";
            ok = false;
            break;
        }
        expert_to_slot_[gid] = slot;
        slot_to_expert_[slot] = gid;
        exclusive_swap_host(gid, slot, -1, s);
        if (cudaMemcpyAsync(slot_base(slot), src, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "expert cache: refilling a lent slot failed";
            ok = false;
        }
        if (token >= 0) file_release(token, s);
    }
    if (cudaStreamSynchronize(s) != cudaSuccess && ok) {
        err = "expert cache: refilling the lent slots failed";
        ok = false;
    }
    used_slots_ = loan.used_before;
    stats_.occupied_slots = used_slots_;
    refresh_all_lm_resident();
    loan = TailLoan{};
    return ok;
}

// Would a lease of `n` pages find a RAM place for every expert it sends back: the experts of the tail slots that keep a stale copy take it again, the
// others reclaim a reclaimable slot of a class that holds them, and a margin of reclaimable slots stays. Reads the host tables: the device tables must
// have been pulled back (device mode left) by the caller. Changes nothing.
int ExpertCache::rebalance_lease_tail(int lo, int end) {
    settle();
    const int K = static_cast<int>(rings_.size());
    if (K <= 1 || file_tier_ || lo <= 0) return 0;
    // lease_ring_fits' accounting: what each class has left once the tail's experts with a stale-valid home take it back
    int rem[kMaxSlotClasses] = {};
    for (int k = 0; k < K; ++k) rem[k] = rings_[static_cast<size_t>(k)].len;
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[static_cast<size_t>(s)];
        if (gid >= 0 && home_[static_cast<size_t>(gid)] >= 0) --rem[ram_class_of(home_[static_cast<size_t>(gid)])];
    }
    std::vector<int> shorts;   // tail slots whose expert finds no place
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[static_cast<size_t>(s)];
        if (gid < 0 || home_[static_cast<size_t>(gid)] >= 0) continue;
        int kw = expert_cls_[static_cast<size_t>(gid)];
        while (kw >= 0 && rem[kw] <= 0) --kw;
        if (kw < 0) { shorts.push_back(s); continue; }
        --rem[kw];
    }
    int moved = 0;
    for (const int s : shorts) {
        const int g = slot_to_expert_[static_cast<size_t>(s)];
        const int cg = expert_cls_[static_cast<size_t>(g)];
        // the slot outside the tail that holds g: a free one, else the coldest smaller expert's whose RAM place comes from a class smaller than g's
        int best_t = -1;
        float best_sc = std::numeric_limits<float>::max();
        for (int t = 0; t < lo; ++t) {
            if (slot_class(t) > cg) continue;
            const int h = slot_to_expert_[static_cast<size_t>(t)];
            if (h < 0) { best_t = t; break; }
            const int ch = expert_cls_[static_cast<size_t>(h)];
            if (ch <= cg) continue;
            if (home_[static_cast<size_t>(h)] >= 0) {
                if (ram_class_of(home_[static_cast<size_t>(h)]) <= cg) continue;
            } else {
                int hk = ch;
                while (hk > cg && rem[hk] <= 0) --hk;
                if (hk <= cg) continue;
            }
            const float sc = host_score(h);
            if (sc < best_sc) { best_sc = sc; best_t = t; }
        }
        if (best_t < 0) break;
        const int t = best_t;
        const int h = slot_to_expert_[static_cast<size_t>(t)];
        if (h >= 0) {   // h leaves VRAM: back to its stale-valid home, or written back into a place of its class
            if (home_[static_cast<size_t>(h)] >= 0) {
                const int hp = home_[static_cast<size_t>(h)];
                ring_remove(ram_class_of(hp), qpos_[static_cast<size_t>(hp)]);
                --rem[ram_class_of(hp)];
                home_[static_cast<size_t>(h)] = -1;
                ramix_[static_cast<size_t>(h)] = hp;
                loc_host_[static_cast<size_t>(h)] = ram_dev_[static_cast<size_t>(hp)];
            } else {
                int kw = expert_cls_[static_cast<size_t>(h)];
                while (kw > cg && (rem[kw] <= 0 || rings_[static_cast<size_t>(kw)].len <= 0)) --kw;
                if (kw <= cg) break;   // (cannot happen: the pick above checked it)
                const int sp = ring_pop(kw);
                --rem[kw];
                const int hh = holder_[static_cast<size_t>(sp)];
                if (hh >= 0) home_[static_cast<size_t>(hh)] = -1;
                holder_[static_cast<size_t>(sp)] = h;
                const auto& he = model_->expert_table[h];
                cudaMemcpy(ram_host_[static_cast<size_t>(sp)], slot_base(t), static_cast<size_t>(he.dn_offset) + he.dn_bytes, cudaMemcpyDeviceToHost);
                ramix_[static_cast<size_t>(h)] = sp;
                loc_host_[static_cast<size_t>(h)] = ram_dev_[static_cast<size_t>(sp)];
                ++host_evictions_written_;
            }
            expert_to_slot_[static_cast<size_t>(h)] = -1;
            if (h < kNumLayers * kNumExperts) all_lm_resident_.store(false, std::memory_order_relaxed);
            displaced_.push_back(h);
            ++host_evictions_;
        }
        // g into slot t (device to device, its own bytes); its tail slot is free for the lease
        const auto& ge = model_->expert_table[g];
        cudaMemcpy(slot_base(t), slot_base(s), static_cast<size_t>(ge.dn_offset) + ge.dn_bytes, cudaMemcpyDeviceToDevice);
        slot_to_expert_[static_cast<size_t>(t)] = g;
        expert_to_slot_[static_cast<size_t>(g)] = t;
        loc_host_[static_cast<size_t>(g)] = slot_base(t);
        slot_to_expert_[static_cast<size_t>(s)] = -1;
        ++moved;
    }
    return moved;
}

bool ExpertCache::lease_ring_fits(int n) const {
    const uint64_t end_bytes = active_bytes();
    const uint64_t borrow_bytes = static_cast<uint64_t>(n) * slot_stride_;
    if (borrow_bytes > end_bytes) return false;
    const int lo = slots_in_prefix(end_bytes - borrow_bytes);
    const int end = num_active_.load();
    const int span = std::max(0, end - lo);
    if (span <= 0 || file_tier_) return true;
    const int K = static_cast<int>(rings_.size());
    int rem[kMaxSlotClasses] = {};
    for (int k = 0; k < K; ++k) rem[k] = rings_[static_cast<size_t>(k)].len;
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[s];
        if (gid >= 0 && home_[gid] >= 0) --rem[ram_class_of(home_[gid])];
    }
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[s];
        if (gid < 0 || home_[gid] >= 0) continue;
        int kw = expert_cls_[static_cast<size_t>(gid)];
        while (kw >= 0 && rem[kw] <= 0) --kw;
        if (kw < 0) return false;
        --rem[kw];
    }
    int tot_left = 0;
    for (int k = 0; k < K; ++k) tot_left += rem[k];
    return tot_left >= 16;   // keep a reclaim margin
}

// The same tail range as lease_ring_fits for a lease of `pages` pages (no more than the card can lend above `min_experts`): per expert in it, the class of
// the place it takes when the lease sends it back (its stale-valid copy's class when it has one, else its own class: it then takes a place of that
// class or a larger one).
void ExpertCache::lease_place_keys(int pages, int min_experts, std::vector<int>& keys) const {
    keys.clear();
    pages = std::min(pages, lendable_slots(min_experts));
    if (pages <= 0 || slot_stride_ == 0) return;
    const uint64_t end_bytes = active_bytes();
    const uint64_t borrow_bytes = static_cast<uint64_t>(pages) * slot_stride_;
    if (borrow_bytes > end_bytes) return;
    const int lo = slots_in_prefix(end_bytes - borrow_bytes);
    const int end = num_active_.load();
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[static_cast<size_t>(s)];
        if (gid < 0) continue;
        const int h = home_[static_cast<size_t>(gid)];
        keys.push_back(h >= 0 ? ram_class_of(h) : (geom_.n > 1 ? static_cast<int>(expert_cls_[static_cast<size_t>(gid)]) : 0));
    }
}

bool ExpertCache::can_borrow_tail(int n, int min_experts) {
    if (n <= 0 || n > lendable_slots(min_experts)) return false;
    if (dev_active_) leave_device_mode();
    return lease_ring_fits(n);
}

// Exclusive-mode prefill workspace: takes `n` pages of slot_bytes() from the end of active_bytes() (surplus first, then
// evicting every expert slot intersecting [active_bytes() - n * slot_bytes(), active_bytes()) back to RAM). Synchronous.
uint8_t* ExpertCache::borrow_tail_exclusive(int n) {
    settle();
    LayoutWrite lw(*this);   // (borrow_tail already holds one: nested)
    if (dev_active_) leave_device_mode();
    cudaDeviceSynchronize();
    refresh_all_lm_resident();   // (the flag may be stale after host-side fills)
    const bool was_all_resident = all_lm_resident_.load(std::memory_order_relaxed);
    displaced_.clear();
    displaced_all_resident_ = was_all_resident;
    const uint64_t end_bytes = active_bytes();
    const uint64_t borrow_bytes = static_cast<uint64_t>(n) * slot_stride_;
    if (borrow_bytes > end_bytes) return nullptr;
    const uint64_t lo_bytes = end_bytes - borrow_bytes;
    const int lo = slots_in_prefix(lo_bytes);
    const int end = num_active_.load();
    const int span = std::max(0, end - lo);
    // Dry-run per-class RAM spare check BEFORE mutating any ring or evicting any slot.
    if (!lease_ring_fits(n)) {
        // The decode's exchanges keep hot small experts in large slots and send cold large ones to the large classes' places, so a lease tail
        // can hold large experts whose classes have no place left: they move into the slots of cold small experts first (those take places of
        // their own classes, which have room), instead of the lease shrinking its chunk.
        const int moved = rebalance_lease_tail(lo, end);
        if (moved == 0 || !lease_ring_fits(n)) return nullptr;
    }
    // pass 1: experts whose stale-valid RAM copy is still there just take it back
    std::vector<uint8_t> clean(static_cast<size_t>(span), 0);
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[s];
        if (gid < 0 || home_[gid] < 0) continue;
        const int h = home_[gid];
        ring_remove(ram_class_of(h), qpos_[h]);
        home_[gid] = -1;
        ramix_[gid] = h;
        loc_host_[gid] = ram_dev_[h];
        clean[static_cast<size_t>(s - lo)] = 1;
    }
    // pass 2: the others reclaim the oldest stale slots of a fitting class and are written back (synchronously)
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[s];
        if (gid < 0 || clean[static_cast<size_t>(s - lo)]) continue;
        const int kw = ring_pick(expert_cls_[static_cast<size_t>(gid)]);
        if (file_tier_ && (kw < 0 || rings_[static_cast<size_t>(kw)].len <= file_keep_c_[static_cast<size_t>(kw)])) {
            ramix_[gid] = -1;
            loc_host_[gid] = nullptr;
            ++host_evictions_;
            continue;
        }
        const int sp = ring_pop(kw);
        const int hh = holder_[sp];
        if (hh >= 0) home_[hh] = -1;
        holder_[sp] = gid;
        const auto& oe = model_->expert_table[gid];
        cudaMemcpy(ram_host_[sp], slot_base(s),
                   static_cast<size_t>(oe.dn_offset) + oe.dn_bytes, cudaMemcpyDeviceToHost);
        ramix_[gid] = sp;
        loc_host_[gid] = ram_dev_[sp];
        ++host_evictions_;
        ++host_evictions_written_;
    }
    for (int s = lo; s < end; ++s) {
        const int gid = slot_to_expert_[s];
        if (gid >= 0 && clean[static_cast<size_t>(s - lo)]) ++host_evictions_;
        if (gid >= 0) {
            expert_to_slot_[gid] = -1;
            if (gid < kNumLayers * kNumExperts) all_lm_resident_.store(false, std::memory_order_relaxed);
            displaced_.push_back(gid);
        }
        slot_to_expert_[s] = -1;
    }
    borrowed_lo_ = lo;
    if (used_slots_ > lo) used_slots_ = lo;
    stats_.occupied_slots = used_slots_;
    return vram_pool_ + lo_bytes;
}
bool ExpertCache::restore_displaced_experts(cudaStream_t s, int& restored, std::string& err) {
    settle();
    restored = 0;
    if (displaced_.empty() || ws_borrowed_) return true;
    const size_t n_displaced = displaced_.size();
    std::vector<int32_t> todo;
    todo.swap(displaced_);
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    todo.erase(std::remove_if(todo.begin(), todo.end(), [&](int32_t g) { return expert_to_slot_[static_cast<size_t>(g)] >= 0; }), todo.end());
    if (todo.empty()) {
        refresh_all_lm_resident();
        return true;
    }
    if (!displaced_all_resident_) {
        // A lease of less than a tenth of the pool (a prompt of some thousands of tokens) is not put back: the few empty slots of the small classes
        // cost the replies nothing, while copying the experts back would hold up the first token.
        if (static_cast<int>(n_displaced) < num_active_.load() / 10) {
            refresh_all_lm_resident();
            return true;
        }
        // The cache never held every expert (a card that keeps only part of the model in VRAM): the lease emptied its tail slots, which are the
        // smallest size classes. Left empty they refill only by decode misses of those small classes (a 256-token decode does not even fill
        // one class), so the pool runs with a third of its slots idle. Put the evicted experts back into free slots of a class that holds
        // them, largest class first; a resident expert is never evicted for this (the prompt warm-up's admissions stay).
        const int na2 = num_active_.load();
        std::vector<int> freeq[kMaxSlotClasses];
        for (int sl = na2 - 1; sl >= 0; --sl)
            if (slot_to_expert_[static_cast<size_t>(sl)] < 0) freeq[geom_.n > 1 ? slot_class(sl) : 0].push_back(sl);
        std::stable_sort(todo.begin(), todo.end(), [&](int32_t a, int32_t b) {
            const int ca = geom_.n > 1 ? expert_cls_[static_cast<size_t>(a)] : 0, cb = geom_.n > 1 ? expert_cls_[static_cast<size_t>(b)] : 0;
            return ca != cb ? ca < cb : a < b;
        });
        bool ok2 = true;
        size_t skipped = 0;
        {   // free slots left after the evicted ones (the prompt warm-up re-admitted some of them elsewhere): the best-scoring missing experts
            size_t nfree = 0;
            for (int c = 0; c < kMaxSlotClasses; ++c) nfree += freeq[c].size();
            if (nfree > todo.size()) {   // (the candidate list is only built when there are more free slots than evicted experts)
                std::vector<char> in_todo(expert_to_slot_.size(), 0);
                for (const int32_t g : todo) in_todo[static_cast<size_t>(g)] = 1;
                std::vector<std::pair<float, int32_t>> extra;
                const size_t lm_n = static_cast<size_t>(kNumLayers) * kNumExperts;
                for (size_t g = 0; g < lm_n && g < expert_to_slot_.size(); ++g)
                    if (expert_to_slot_[g] < 0 && !in_todo[g]) extra.emplace_back(-host_score(static_cast<int>(g)), static_cast<int32_t>(g));
                std::stable_sort(extra.begin(), extra.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < extra.size(); ++i) todo.push_back(extra[i].second);   // (most of them are of a class too large for the free slots and are skipped)
            }
        }
        for (const int gid : todo) {
            if (ramix_[static_cast<size_t>(gid)] < 0 && !file_tier_) { ++skipped; continue; }   // no host copy (the second card owns it)
            const int ec = geom_.n > 1 ? expert_cls_[static_cast<size_t>(gid)] : 0;
            int slot = -1;
            for (int c = ec; c >= 0 && slot < 0; --c)   // its own class first, then the next larger one
                if (!freeq[c].empty()) { slot = freeq[c].back(); freeq[c].pop_back(); }
            if (slot < 0) { ++skipped; continue; }
            const auto& ent = model_->expert_table[gid];
            int bounce = -1;
            const uint8_t* src = nullptr;
            if (ramix_[gid] >= 0) {
                slot_to_expert_[static_cast<size_t>(slot)] = gid;
                expert_to_slot_[static_cast<size_t>(gid)] = slot;
                src = exclusive_swap_host(gid, slot, -1, s);
            } else {
                src = file_stage(gid, bounce, err);
                if (!src) { ok2 = false; break; }
                slot_to_expert_[static_cast<size_t>(slot)] = gid;
                expert_to_slot_[static_cast<size_t>(gid)] = slot;
                exclusive_swap_host(gid, slot, -1, s);
            }
            const size_t bytes = static_cast<size_t>(ent.dn_offset) + static_cast<size_t>(ent.dn_bytes);
            if (cudaMemcpyAsync(slot_base(slot), src, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
                err = "expert cache: refilling a displaced expert failed";
                ok2 = false;
                break;
            }
            if (bounce >= 0) file_release(bounce, s);
            ++restored;
        }
        if (cudaStreamSynchronize(s) != cudaSuccess && ok2) {
            err = "expert cache: refilling the displaced experts failed";
            ok2 = false;
        }
        used_slots_ = na2;   // the free slots below are served by the planner's candidate list, not by the host fill pointer
        stats_.occupied_slots = na2;
        refresh_all_lm_resident();
        return ok2;
    }
    {   // every layer expert that is not resident now is part of the pre-lease state too (an admission during the lease may have replaced one)
        std::vector<char> in_todo(expert_to_slot_.size(), 0);
        for (const int32_t g : todo) in_todo[static_cast<size_t>(g)] = 1;
        const size_t lm_n = static_cast<size_t>(kNumLayers) * kNumExperts;
        for (size_t g = 0; g < lm_n && g < expert_to_slot_.size(); ++g)
            if (expert_to_slot_[g] < 0 && !in_todo[g]) todo.push_back(static_cast<int32_t>(g));
    }
    const int na = num_active_.load();
    size_t free_n = 0;
    for (int sl = 0; sl < na; ++sl) free_n += (slot_to_expert_[static_cast<size_t>(sl)] < 0);
    if (free_n < todo.size()) {   // the leave-out slots are not all back (the KV took some): no partial restore here, the prompt-driven warm-up decides
        refresh_all_lm_resident();
        return true;
    }
    // largest class first: an expert may take any slot of its class or a larger one, so the big ones must pick before the small ones
    std::stable_sort(todo.begin(), todo.end(), [&](int32_t a, int32_t b) {
        const int ca = geom_.n > 1 ? expert_cls_[static_cast<size_t>(a)] : 0, cb = geom_.n > 1 ? expert_cls_[static_cast<size_t>(b)] : 0;
        return ca != cb ? ca < cb : a < b;
    });
    ++cur_epoch_;   // no slot is protected as "in use by the current pass"
    bool ok = true;
    for (const int gid : todo) {
        const int slot = acquire_freq_slot(gid);
        if (slot < 0) {
            err = "expert cache: no slot to bring a displaced expert back";
            ok = false;
            break;
        }
        const int old_gid = victim_old_;   // (-1 in the normal case: a free slot; a resident victim leaves the usual way)
        const auto& ent = model_->expert_table[gid];
        slot_to_expert_[slot] = gid;
        expert_to_slot_[gid] = slot;
        int bounce = -1;
        const uint8_t* src = nullptr;
        if (ramix_[gid] >= 0) {
            src = exclusive_swap_host(gid, slot, old_gid, s);
        } else {
            src = file_stage(gid, bounce, err);
            if (!src) { ok = false; break; }
            exclusive_swap_host(gid, slot, old_gid, s);
        }
        const size_t bytes = static_cast<size_t>(ent.dn_offset) + static_cast<size_t>(ent.dn_bytes);
        if (cudaMemcpyAsync(slot_base(slot), src, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "expert cache: refilling a displaced expert failed";
            ok = false;
            break;
        }
        if (bounce >= 0) file_release(bounce, s);
        ++restored;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess && ok) {
        err = "expert cache: refilling the displaced experts failed";
        ok = false;
    }
    refresh_all_lm_resident();
    return ok;
}

bool ExpertCache::refill_free_slots(cudaStream_t s, int& restored, std::string& err) {
    settle();
    restored = 0;
    if (ws_borrowed_) return true;
    LayoutWrite lw(*this);
    if (dev_active_) leave_device_mode();
    const int na = num_active_.load();
    std::vector<int> freeq[kMaxSlotClasses];
    size_t nfree = 0;
    for (int sl = na - 1; sl >= 0; --sl)
        if (slot_to_expert_[static_cast<size_t>(sl)] < 0) {
            freeq[geom_.n > 1 ? slot_class(sl) : 0].push_back(sl);
            ++nfree;
        }
    if (nfree == 0) return true;
    // the layer experts that are not on the card and have a RAM copy, the best-scoring first (the decayed use counts of the running requests)
    std::vector<std::pair<float, int32_t>> cand;
    const size_t lm_n = static_cast<size_t>(kNumLayers) * kNumExperts;
    for (size_t g = 0; g < lm_n && g < expert_to_slot_.size(); ++g)
        if (expert_to_slot_[g] < 0 && ramix_[g] >= 0) cand.emplace_back(-host_score(static_cast<int>(g)), static_cast<int32_t>(g));
    std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    bool ok = true;
    for (size_t i = 0; i < cand.size() && nfree > 0; ++i) {
        const int gid = cand[i].second;
        const int ec = geom_.n > 1 ? expert_cls_[static_cast<size_t>(gid)] : 0;
        int slot = -1;
        for (int c = ec; c >= 0 && slot < 0; --c)   // its own class first, then the next larger one
            if (!freeq[c].empty()) { slot = freeq[c].back(); freeq[c].pop_back(); }
        if (slot < 0) continue;
        --nfree;
        const auto& ent = model_->expert_table[gid];
        slot_to_expert_[static_cast<size_t>(slot)] = gid;
        expert_to_slot_[static_cast<size_t>(gid)] = slot;
        const uint8_t* src = exclusive_swap_host(gid, slot, -1, s);
        const size_t bytes = static_cast<size_t>(ent.dn_offset) + static_cast<size_t>(ent.dn_bytes);
        if (!src || cudaMemcpyAsync(slot_base(slot), src, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            err = "expert cache: bringing an expert back into a free slot failed";
            ok = false;
            break;
        }
        ++restored;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess && ok) {
        err = "expert cache: bringing the experts back into the free slots failed";
        ok = false;
    }
    used_slots_ = na;   // the free slots left are served by the planner's candidate list, not by the host fill pointer
    stats_.occupied_slots = na;
    refresh_all_lm_resident();
    return ok;
}

bool ExpertCache::ensure_expert(int layer,
                                int expert_id,
                                cudaStream_t stream_dma,
                                const uint8_t*& gu_ptr_out,
                                const uint8_t*& dn_ptr_out,
                                bool& was_miss,
                                std::string& err) {
    settle();
    if (dev_active_) leave_device_mode();
    stats_.total_lookups++;
    if (layer != last_layer_) {   // new layer of a prefill chunk: new protection epoch; layer 0 = new chunk = one count window
        ++cur_epoch_;
        if (layer == 0) ++window_;
        last_layer_ = layer;
    }
    const int gid = layer * kNumExperts + expert_id;
    const auto& ent = model_->expert_table[gid];
    int slot = expert_to_slot_[gid];
    host_touch(gid);
    if (slot >= 0) {
        stats_.vram_hits++;
        slot_epoch_[slot] = cur_epoch_;
        was_miss = false;
        uint8_t* base = slot_base(slot);
        gu_ptr_out = base + ent.gu_offset;
        dn_ptr_out = base + ent.dn_offset;
        return true;
    }

    was_miss = true;
    slot = acquire_freq_slot(gid);
    if (slot < 0) {
        err = "ExpertCache::ensure_expert: failed to acquire a victim slot";
        return false;
    }
    slot_epoch_[slot] = cur_epoch_;
    const int old_gid = victim_old_;
    slot_to_expert_[slot] = gid;
    expert_to_slot_[gid] = slot;

    uint8_t* dst = slot_base(slot);
    int bounce = -1;
    const uint8_t* src_host = nullptr;
    if (ramix_[gid] >= 0) {
        stats_.ram_misses++;
        src_host = exclusive_swap_host(gid, slot, old_gid, stream_dma);
    } else {   // only in the model file: read it into a bounce slot, then it takes the victim's place like any other
        src_host = file_stage(gid, bounce, err);
        if (!src_host) return false;
        exclusive_swap_host(gid, slot, old_gid, stream_dma);
    }

    const size_t copy_bytes = static_cast<size_t>(ent.dn_offset) + static_cast<size_t>(ent.dn_bytes);
    cudaError_t ce = cudaMemcpyAsync(dst, src_host, copy_bytes, cudaMemcpyHostToDevice, stream_dma);
    if (ce != cudaSuccess) {
        err = std::string("ExpertCache::ensure_expert cudaMemcpyAsync failed: ") + cudaGetErrorString(ce);
        return false;
    }
    if (bounce >= 0) file_release(bounce, stream_dma);
    stats_.pcie_bytes_transferred += copy_bytes;
    gu_ptr_out = dst + ent.gu_offset;
    dn_ptr_out = dst + ent.dn_offset;
    return true;
}

const uint8_t* ExpertCache::location(int gid) {
    if (dev_active_) leave_device_mode();
    return loc_host_[gid];
}

// ======================= Device-resident cache state =======================

void ExpertCache::free_device() {
    if (dev_blob_) {
        cudaFree(dev_blob_);
        dev_blob_ = nullptr;
    }
    dview_ = {};
    d_file_live_ = nullptr;
    d_sac_ = nullptr;
    dev_ready_ = false;
    dev_active_ = false;
    for (auto& v : dev_stats_reset_) v = 0;
}

bool ExpertCache::init_device(std::string& err) {
    free_device();
    if (!vram_pool_ || !model_) {
        err = "ExpertCache::init_device: cache not initialised";
        return false;
    }
    if (num_slots_ > 256 * 48) {
        err = "ExpertCache::init_device: more cache slots than the frequency victim scan supports";
        return false;
    }
    const size_t n_exp = expert_to_slot_.size();
    const size_t n_ram = ram_dev_.size();
    const size_t n_spare = spare_q_.size();
    auto al = [](size_t v) { return (v + 255) & ~size_t(255); };
    const size_t off_e2s = 0;
    const size_t off_sg = off_e2s + al(n_exp * 4);
    const size_t off_ref = off_sg + al(static_cast<size_t>(num_slots_) * 4);
    const size_t off_hand = off_ref + al(static_cast<size_t>(num_slots_));
    const size_t off_info = off_hand + 256;
    const size_t off_sel = off_info + al(n_exp * sizeof(MoeExpertInfo));
    const size_t off_cur = off_sel + al(kTopK * sizeof(MoeSel));
    const size_t off_stats = off_cur + 256;
    const size_t off_loc = off_stats + kStatWords * sizeof(unsigned long long);
    const size_t off_ramix = off_loc + al(n_exp * sizeof(void*));
    const size_t off_ramptr = off_ramix + al(n_exp * 4);
    const size_t off_spare = off_ramptr + al(n_ram * sizeof(void*));
    const size_t off_shead = off_spare + al(n_spare * 4);
    const size_t off_fast = off_shead + 256;
    const size_t off_slow = off_fast + al(n_exp * 4);
    const size_t off_last = off_slow + al(n_exp * 4);
    const size_t off_win = off_last + al(n_exp * 4);
    const size_t off_rhead = off_win + 256;
    const size_t off_pend = off_rhead + 256;                       // pend_gid[16] + pend_ring[16]
    const size_t off_wbsel = off_pend + 256;
    const size_t off_holder = off_wbsel + al(16 * sizeof(MoeSel));
    const size_t off_home = off_holder + al(n_ram * 4);
    const size_t off_qpos = off_home + al(n_exp * 4);
    const size_t off_v3c = off_qpos + al(n_ram * 4);
    const size_t off_v3s = off_v3c + 256;
    const size_t off_v3n = off_v3s + 256;
    static_assert(kPoolLayers == kNumExpertLayers, "planner state covers every expert layer");
    const size_t off_pool = off_v3n + 256;                                    // planner state (cache/pool_state.hpp)
    const size_t off_fpub = off_pool + al(kPoolStateBytes);
    const size_t off_ecls = off_fpub + 256;
    const size_t off_sac = off_ecls + al(n_exp);
    const size_t off_flive = off_sac + al((static_cast<size_t>(kMaxSlotClasses) * kSacStride + 4) * 4);   // DeviceCacheView::file_live: 1 + kMaxSlotClasses words
    const size_t total = off_flive + 256;
    cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&dev_blob_), total);
    if (ce != cudaSuccess) {
        err = std::string("ExpertCache::init_device cudaMalloc failed: ") + cudaGetErrorString(ce);
        dev_blob_ = nullptr;
        return false;
    }
    cudaMemset(dev_blob_, 0, total);

    std::vector<MoeExpertInfo> info(n_exp);
    for (size_t g = 0; g < n_exp; ++g) {
        const auto& ent = model_->expert_table[g];
        MoeExpertInfo mi{};
        mi.gu_off = ent.gu_offset;
        mi.dn_off = ent.dn_offset;
        mi.copy_bytes = ent.dn_offset + ent.dn_bytes;
        info[g] = mi;
    }
    cudaMemcpy(dev_blob_ + off_info, info.data(), n_exp * sizeof(MoeExpertInfo), cudaMemcpyHostToDevice);
    if (n_ram) cudaMemcpy(dev_blob_ + off_ramptr, ram_dev_.data(), n_ram * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_blob_ + off_loc, loc_host_.data(), n_exp * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_blob_ + off_ecls, expert_cls_.data(), n_exp, cudaMemcpyHostToDevice);

    dview_.pool = vram_pool_;
    dview_.pool_bytes = pool_bytes_;
    dview_.stride = slot_stride_;
    dview_.cls = geom_;
    dview_.ecls = dev_blob_ + off_ecls;
    dview_.ramcls = ramgeom_;
    dview_.num_slots = num_slots_;
    dview_.e2s = reinterpret_cast<int32_t*>(dev_blob_ + off_e2s);
    dview_.slot_gid = reinterpret_cast<int32_t*>(dev_blob_ + off_sg);
    dview_.slot_ref = dev_blob_ + off_ref;
    dview_.hand = reinterpret_cast<int32_t*>(dev_blob_ + off_hand);
    dview_.info = reinterpret_cast<const MoeExpertInfo*>(dev_blob_ + off_info);
    dview_.sel = reinterpret_cast<MoeSel*>(dev_blob_ + off_sel);
    dview_.stats = reinterpret_cast<unsigned long long*>(dev_blob_ + off_stats);
    dview_.cur_slot = reinterpret_cast<int32_t*>(dev_blob_ + off_cur);
    dview_.num_active = num_active_;
    dview_.n_spare = static_cast<int>(n_spare);
    for (int k = 0; k < kMaxSlotClasses; ++k) {
        dview_.spare_off[k] = k < static_cast<int>(rings_.size()) ? rings_[static_cast<size_t>(k)].off : 0;
        dview_.spare_cap[k] = k < static_cast<int>(rings_.size()) ? rings_[static_cast<size_t>(k)].cap : 1;
    }
    dview_.loc = reinterpret_cast<const uint8_t**>(dev_blob_ + off_loc);
    dview_.ramix = reinterpret_cast<int32_t*>(dev_blob_ + off_ramix);
    dview_.ram_ptr = reinterpret_cast<uint8_t* const*>(dev_blob_ + off_ramptr);
    dview_.spare_q = reinterpret_cast<int32_t*>(dev_blob_ + off_spare);
    dview_.spare_head = reinterpret_cast<int32_t*>(dev_blob_ + off_shead);
    dview_.spare_len = dview_.spare_head + kMaxSlotClasses;
    dview_.fast = reinterpret_cast<float*>(dev_blob_ + off_fast);
    dview_.slow = reinterpret_cast<float*>(dev_blob_ + off_slow);
    dview_.last = reinterpret_cast<int32_t*>(dev_blob_ + off_last);
    dview_.window = reinterpret_cast<int32_t*>(dev_blob_ + off_win);
    dview_.scratch = scratch_;
    dview_.n_scratch = n_scratch_;
    dview_.ring_head = reinterpret_cast<int32_t*>(dev_blob_ + off_rhead);
    dview_.pend_gid = reinterpret_cast<int32_t*>(dev_blob_ + off_pend);
    dview_.pend_ring = dview_.pend_gid + 16;
    dview_.pend_slot = dview_.pend_gid + 32;
    dview_.busy_mask = 3;
    dview_.wbsel = reinterpret_cast<MoeSel*>(dev_blob_ + off_wbsel);
    dview_.holder = reinterpret_cast<int32_t*>(dev_blob_ + off_holder);
    dview_.home = reinterpret_cast<int32_t*>(dev_blob_ + off_home);
    dview_.qpos = reinterpret_cast<int32_t*>(dev_blob_ + off_qpos);
    dview_.admit = opt_.admit ? 1 : 0;
    xchg_on_ = geom_.n > 1;
    dview_.xchg = xchg_on_ ? 1 : 0;
    for (int k = 0; k < kMaxSlotClasses; ++k) {   // protected per class: at most 16 places, never more than the class started with
        xchg_floor_[k] = (xchg_on_ && k < static_cast<int>(spare_cap_c_.size())) ? std::min(16, spare_cap_c_[static_cast<size_t>(k)]) : 0;
        dview_.xchg_floor[k] = xchg_floor_[k];
    }
    dview_.v3 = 0;
    dview_.n_miss = reinterpret_cast<int32_t*>(dev_blob_ + off_v3n);
    dview_.cand = reinterpret_cast<int32_t*>(dev_blob_ + off_v3c);
    dview_.cand_sc = reinterpret_cast<float*>(dev_blob_ + off_v3s);
    dview_.pool_state = dev_blob_ + off_pool;
    dview_.fill_busy = dview_.ring_head + 16;   // 3 ints inside the 256 B of ring_head (zeroed with the blob)
    dview_.act_seq = dview_.ring_head + 19;     // the scrub's activity seqlock: the next int of the same 256 B
    {
        const int32_t gate_on = 1;
        cudaMemcpy(dview_.fill_busy + 2, &gate_on, 4, cudaMemcpyHostToDevice);
    }
    dview_.f_wf = opt_.fast_weight / opt_.fast_half_life;
    dview_.f_ws = (1.0f - opt_.fast_weight) / opt_.slow_half_life;
    dview_.f_ifh = 1.0f / opt_.fast_half_life;
    dview_.f_ish = 1.0f / opt_.slow_half_life;
    {   // victim preference: a victim that needs a write-back is charged a fraction of a freshly touched expert's score
        constexpr float kWritebackPenalty = 0.1f;
        dview_.v3_pen = kWritebackPenalty * (dview_.f_wf + dview_.f_ws);
        dview_.retain_homes = 1;
    }
    // The SSD tier: with experts in the model file from the load, or armed and empty when a RAM give-back may leave some there later (the planner's
    // switch is the word file_live: while it is 0 every kernel takes the paths without a tier).
    file_armed_ = file_tier_ || opt_.file_armed;
    if (file_armed_) {
        std::string ferr;
        if (!file_open(ferr)) { err = ferr; return false; }
        if (file_tier_ && !file_stage_open(ferr)) { err = ferr; return false; }   // the host reads of the prefill (opened when the tier is entered otherwise)
        dview_.file_tier = 1;
        d_file_live_ = reinterpret_cast<int32_t*>(dev_blob_ + off_flive);
        dview_.file_live = d_file_live_;
        file_live_upload();
        dview_.req_ring = d_req_ring_;
        dview_.req_wr = d_req_wr_;
        dview_.req_done = d_req_done_;
        dview_.req_pub = reinterpret_cast<uint32_t*>(dev_blob_ + off_fpub);
        dview_.req_posted = reinterpret_cast<uint32_t*>(dev_blob_ + off_fpub + 128);
        const uint32_t cur = *reinterpret_cast<volatile uint32_t*>(h_req_wr_);   // the device blob starts at zero; the host counters go on from where they were
        cudaMemcpy(dev_blob_ + off_fpub, &cur, sizeof(cur), cudaMemcpyHostToDevice);
        cudaMemcpy(dev_blob_ + off_fpub + 128, &cur, sizeof(cur), cudaMemcpyHostToDevice);
        dview_.file_status = d_file_status_;
        dview_.sac = reinterpret_cast<int32_t*>(dev_blob_ + off_sac);
        d_sac_ = dview_.sac;
    }
    dev_ready_ = true;
    return true;
}

bool ExpertCache::enter_device_mode() {
    if (!dev_ready_) return false;
    if (dev_active_) return true;
    LayoutWrite lw(*this);   // the scrub must not read a slot while the host tables are being re-uploaded
    cudaDeviceSynchronize();
    std::vector<uint8_t> ref(num_slots_, 0);
    if (ram_ptr_dirty_ && !ram_dev_.empty()) {
        cudaMemcpy(const_cast<uint8_t**>(dview_.ram_ptr), ram_dev_.data(), ram_dev_.size() * sizeof(void*), cudaMemcpyHostToDevice);
        ram_ptr_dirty_ = false;
    }
    cudaMemcpy(dview_.e2s, expert_to_slot_.data(), expert_to_slot_.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dview_.slot_gid, slot_to_expert_.data(), static_cast<size_t>(num_slots_) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dview_.slot_ref, ref.data(), static_cast<size_t>(num_slots_), cudaMemcpyHostToDevice);
    const int32_t hand0 = (used_slots_ < num_slots_) ? used_slots_ : 0;  // start sweeping at the first free slot
    cudaMemcpy(dview_.hand, &hand0, 4, cudaMemcpyHostToDevice);
    {
        cudaMemcpy(const_cast<const uint8_t**>(dview_.loc), loc_host_.data(), loc_host_.size() * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(dview_.ramix, ramix_.data(), ramix_.size() * 4, cudaMemcpyHostToDevice);
        if (!spare_q_.empty()) cudaMemcpy(dview_.spare_q, spare_q_.data(), spare_q_.size() * 4, cudaMemcpyHostToDevice);
        int32_t sh[kMaxSlotClasses] = {}, sl[kMaxSlotClasses] = {};
        for (size_t k = 0; k < rings_.size(); ++k) { sh[k] = rings_[k].head; sl[k] = rings_[k].len; }
        cudaMemcpy(dview_.spare_head, sh, sizeof(sh), cudaMemcpyHostToDevice);
        cudaMemcpy(dview_.spare_len, sl, sizeof(sl), cudaMemcpyHostToDevice);
        {   // no victim write-back in flight (everything is synchronised here); synchronous copies, the graph streams are non-blocking
            int32_t pend[48];
            for (int i = 0; i < 16; ++i) { pend[i] = -1; pend[16 + i] = 0; pend[32 + i] = -1; }
            const int32_t zero = 0;
            std::vector<uint8_t> wbz(16 * sizeof(MoeSel), 0);
            cudaMemcpy(dview_.ring_head, &zero, 4, cudaMemcpyHostToDevice);
            if (dview_.act_seq != nullptr) {   // nothing in flight: the activity seqlock must be even (the value only ever grows)
                int32_t a = 0;
                cudaMemcpy(&a, dview_.act_seq, 4, cudaMemcpyDeviceToHost);
                if (a & 1) { ++a; cudaMemcpy(dview_.act_seq, &a, 4, cudaMemcpyHostToDevice); }
            }
            cudaMemcpy(dview_.pend_gid, pend, sizeof(pend), cudaMemcpyHostToDevice);
            cudaMemcpy(dview_.wbsel, wbz.data(), wbz.size(), cudaMemcpyHostToDevice);
            if (!holder_.empty()) {
                cudaMemcpy(dview_.holder, holder_.data(), holder_.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dview_.qpos, qpos_.data(), qpos_.size() * 4, cudaMemcpyHostToDevice);
            }
            cudaMemcpy(dview_.home, home_.data(), home_.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    {
        cudaMemcpy(dview_.fast, fast_.data(), fast_.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dview_.slow, slow_.data(), slow_.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dview_.last, last_.data(), last_.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dview_.window, &window_, 4, cudaMemcpyHostToDevice);
    }
    dev_active_ = true;
    if (file_tier_) upload_sacrificial();
    if (pool_supported(dview_)) {   // planner: no uncommitted window, fresh candidate list
        pool_state_reset(dview_, num_active_, 0);
        cudaDeviceSynchronize();
    }
    return true;
}

// The planner's last resort when a read finds no reclaimable RAM slot: the coldest RAM-tier experts of every slot class, which give their slot up
// (they stay in the model file). Built from the host tables, uploaded whenever the device tables are; the planner consumes it, the next quiescent point
// builds it again.
void ExpertCache::upload_sacrificial() {
    if (!file_tier_ || d_sac_ == nullptr) return;
    trim_begin();
    const int K = std::max(1, static_cast<int>(rings_.size()));
    const int N = n_layers_ * kNumExperts;
    std::vector<SacCandidate> live;
    live.reserve(static_cast<size_t>(N / 2));
    for (int g = 0; g < N; ++g) {
        const int sp = ramix_[static_cast<size_t>(g)];
        if (sp < 0 || holder_[static_cast<size_t>(sp)] != g) continue;
        live.push_back(SacCandidate{g, sp, host_score(g), ram_class_of(sp), window_ - last_[static_cast<size_t>(g)] < trim_cfg_.recent_steps});
    }
    const auto pick = ssd_pick_sacrificial(live, K, kSacPerClass);
    std::vector<int32_t> img(static_cast<size_t>(kMaxSlotClasses) * kSacStride + 4, 0);   // (the last word counts the slots taken)
    std::vector<int> listed(static_cast<size_t>(K), 0);
    for (size_t k = 0; k < pick.size() && k < static_cast<size_t>(kMaxSlotClasses); ++k) {
        int32_t* rec = img.data() + k * kSacStride;
        rec[0] = static_cast<int32_t>(pick[k].size());
        rec[1] = 0;
        for (size_t i = 0; i < pick[k].size(); ++i) {
            rec[2 + 2 * i] = pick[k][i].gid;
            rec[3 + 2 * i] = pick[k][i].slot;
        }
        if (k < listed.size()) listed[k] = static_cast<int>(pick[k].size());
    }
    cudaMemcpy(d_sac_, img.data(), img.size() * 4, cudaMemcpyHostToDevice);
    sac_img_.swap(img);
    trim_note_refill(listed);
}

void ExpertCache::recount_file_only() {
    int n = 0;
    for (size_t g = 0; g < expert_to_slot_.size(); ++g)
        if (expert_to_slot_[g] < 0 && ramix_[g] < 0 && !peer_owned(static_cast<int>(g))) ++n;
    n_file_only_ = n;
}

void ExpertCache::leave_device_mode() {
    if (!dev_active_) return;
    LayoutWrite lw(*this);
    cudaDeviceSynchronize();
    std::vector<uint8_t> ref(num_slots_, 0);
    cudaMemcpy(expert_to_slot_.data(), dview_.e2s, expert_to_slot_.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(slot_to_expert_.data(), dview_.slot_gid, static_cast<size_t>(num_slots_) * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ref.data(), dview_.slot_ref, static_cast<size_t>(num_slots_), cudaMemcpyDeviceToHost);
    {
        cudaMemcpy(loc_host_.data(), dview_.loc, loc_host_.size() * sizeof(void*), cudaMemcpyDeviceToHost);
        cudaMemcpy(ramix_.data(), dview_.ramix, ramix_.size() * 4, cudaMemcpyDeviceToHost);
        if (!spare_q_.empty()) cudaMemcpy(spare_q_.data(), dview_.spare_q, spare_q_.size() * 4, cudaMemcpyDeviceToHost);
        int32_t sh[kMaxSlotClasses] = {}, sl[kMaxSlotClasses] = {};
        cudaMemcpy(sh, dview_.spare_head, sizeof(sh), cudaMemcpyDeviceToHost);
        cudaMemcpy(sl, dview_.spare_len, sizeof(sl), cudaMemcpyDeviceToHost);
        for (size_t k = 0; k < rings_.size(); ++k) { rings_[k].head = sh[k]; rings_[k].len = sl[k]; }
        if (!holder_.empty()) {
            cudaMemcpy(holder_.data(), dview_.holder, holder_.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(qpos_.data(), dview_.qpos, qpos_.size() * 4, cudaMemcpyDeviceToHost);
        }
        cudaMemcpy(home_.data(), dview_.home, home_.size() * 4, cudaMemcpyDeviceToHost);
    }
    {
        cudaMemcpy(fast_.data(), dview_.fast, fast_.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(slow_.data(), dview_.slow, slow_.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(last_.data(), dview_.last, last_.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&window_, dview_.window, 4, cudaMemcpyDeviceToHost);
    }
    used_slots_ = num_active_;   // KV pages (the tail beyond num_active_) are never handed out
    stats_.occupied_slots = num_active_;
    refresh_all_lm_resident();
    dev_active_ = false;
    if (file_tier_) {
        recount_file_only();
        int32_t tail[3] = {};   // experts that gave their slot up to a read since the tables went to the device (ExpertCache::upload_sacrificial), the scan's cursor, those not listed
        if (d_sac_) cudaMemcpy(tail, d_sac_ + static_cast<size_t>(kMaxSlotClasses) * kSacStride, sizeof(tail), cudaMemcpyDeviceToHost);
        const int32_t taken = tail[0];
        if (taken > 0) {
            n_stolen_total_ += taken;
            trim_book_taken();   // the trim counts them as what their FIFO gave out
            if (!stolen_logged_) {
                stolen_logged_ = true;
                console::detail("  [SSD tier] no reclaimable RAM slot was left for a read: %d cold experts gave their slot up (they stay in the model file; the request goes on)\n", taken);
            }
            if (tail[2] > 0 && !scan_logged_) {
                scan_logged_ = true;
                console::detail("  [SSD tier] the lists of cold experts ran dry before the next trim: %d other RAM-tier experts gave their slot up (they stay in the model file; the request goes on)\n", tail[2]);
            }
        }
        file_tier_follow();   // the reads brought every file-only expert back to RAM: the tier is armed and empty again
    }
}

void ExpertCache::fetch_device_stats(unsigned long long (&out)[16]) const {
    cudaDeviceSynchronize();
    cudaMemcpy(out, dview_.stats, sizeof(out), cudaMemcpyDeviceToHost);
}

ExpertCacheStats ExpertCache::stats() const {
    ExpertCacheStats s = stats_;
    s.evictions += host_evictions_;
    s.evictions_written += host_evictions_written_;
    if (dev_ready_) {
        unsigned long long d[16];
        fetch_device_stats(d);
        s.total_lookups += d[0] - dev_stats_reset_[0];
        s.vram_hits += d[1] - dev_stats_reset_[1];
        s.ram_misses += d[2] - dev_stats_reset_[2];
        s.pcie_bytes_transferred += d[3] - dev_stats_reset_[3];
        s.misses_scored += d[7] - dev_stats_reset_[7];
        s.evictions += d[8] - dev_stats_reset_[8];
        s.evictions_written += d[9] - dev_stats_reset_[9];
        s.bypassed += d[10] - dev_stats_reset_[10];
        s.misses_committed += d[11] - dev_stats_reset_[11];
        s.misses_rejected += d[12] - dev_stats_reset_[12];
        s.evict_failures += d[13] - dev_stats_reset_[13];
    }
    return s;
}

}  // namespace bfuzed
