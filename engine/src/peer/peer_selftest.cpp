// Bit-compare of the peer card against the main card (peer_selftest.hpp).
#include "peer/peer_selftest.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>

#include "cache/pool_state.hpp"   // alloc_expert_groups
#include "peer/peer_window.hpp"

namespace bfuzed::peer {
namespace {
constexpr int kMaxT = kPeerMaxRows;
constexpr int kSlots = kPeerSlotsPerRow;
constexpr int kRowF = kPeerRowFloats;
constexpr int kHc = 8192;   // R row stride (four streams of 2048)

template <class... A>
std::string sf(const char* f, A... a) {
    char buf[512];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

// The main card's side of the comparison: arena with the experts under test, input / output buffers, scratch.
class Rig {
public:
    ~Rig() { release(); }

    // Reads the experts from the source, stores each in main-arena slot i AND in the peer's slot i (slot = expert index under test).
    bool setup(PeerTier& peer, ExpertBlobSource& src, int n, int main_device, std::string& why) {
        n_ = n;
        stride_ = peer.stride();
        codec_ = peer.codec();
        OnDevice on(main_device);
        cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (e != cudaSuccess) return fail(why, "main card allocation failed");
        const bool ok = cudaMalloc(reinterpret_cast<void**>(&arena_), static_cast<size_t>(n) * stride_) == cudaSuccess &&
                        alloc(&mixed_, kMaxT * kRowF) && alloc(&parts_ref_, kMaxT * kSlots * kRowF) && alloc(&parts_mix_, kMaxT * kSlots * kRowF) &&
                        alloc(&r0_, kMaxT * kHc) && alloc(&r_ref_, kMaxT * kHc) && alloc(&r_mix_, kMaxT * kHc) && alloc(&top_w_, kMaxT * kSlots) &&
                        alloc(&sh_out_, kMaxT * kRowF) && alloc(&sh_router_, kMaxT) && alloc(&inject_, kMaxT * kSlots) &&
                        cudaMalloc(reinterpret_cast<void**>(&ctl_), sizeof(PeerCtl)) == cudaSuccess;
        if (!ok) return fail(why, "main card allocation failed");
        cudaMemset(ctl_, 0, sizeof(PeerCtl));
        if (!window_scratch_create(scratch_)) return fail(why, "main card scratch failed");
        scratch_made_ = true;
        if (!alloc_expert_groups(groups_, why)) {
            cudaGetLastError();
            return false;
        }
        groups_made_ = true;
        groups_.codec = codec_;
        gu_.assign(static_cast<size_t>(n), 0);
        dn_.assign(static_cast<size_t>(n), 0);
        std::vector<uint8_t> blob;
        for (int i = 0; i < n; ++i) {
            uint32_t gu = 0, dn = 0;
            std::string err;
            if (!src.read(i, blob, gu, dn, err)) return fail(why, err.c_str());
            if (blob.size() > stride_) return fail(why, "expert blob larger than a slot");
            if (cudaMemcpy(arena_ + static_cast<size_t>(i) * stride_, blob.data(), blob.size(), cudaMemcpyHostToDevice) != cudaSuccess)
                return fail(why, "upload to the main card failed");
            if (!peer.put_expert(i, blob.data(), blob.size(), gu, dn, err)) return fail(why, err.c_str());
            gu_[static_cast<size_t>(i)] = gu;
            dn_[static_cast<size_t>(i)] = dn;
            if (i == 1) blob1_ = blob, gu1_ = gu, dn1_ = dn;   // kept for the negative control
        }
        return true;
    }

    // one expert as a main-card group
    ExpertGroup group_of(int expert, uint32_t row_mask, const uint8_t* slot_k) const {
        ExpertGroup g{};
        g.gu = arena_ + static_cast<size_t>(expert) * stride_ + gu_[static_cast<size_t>(expert)];
        g.dn = arena_ + static_cast<size_t>(expert) * stride_ + dn_[static_cast<size_t>(expert)];
        g.row_mask = static_cast<uint8_t>(row_mask);
        g.phase = 0;
        g.codec = codec_;
        for (int t = 0; t < kMaxT; ++t) g.slot_k[t] = slot_k[t];
        return g;
    }

    void upload_local(const std::vector<ExpertGroup>& g) {
        const int32_t n[2] = {static_cast<int32_t>(g.size()), 0};
        if (!g.empty()) cudaMemcpy(groups_.groups, g.data(), g.size() * sizeof(ExpertGroup), cudaMemcpyHostToDevice);
        cudaMemcpy(groups_.n_groups, n, sizeof n, cudaMemcpyHostToDevice);
    }
    void upload_peer(const std::vector<PeerGroupDesc>& d, const uint8_t* mask) {
        const int32_t n = static_cast<int32_t>(d.size());
        if (!d.empty()) cudaMemcpy(groups_.peer_groups, d.data(), d.size() * sizeof(PeerGroupDesc), cudaMemcpyHostToDevice);
        cudaMemcpy(groups_.n_peer, &n, sizeof n, cudaMemcpyHostToDevice);
        cudaMemcpy(groups_.peer_mask, mask, 8, cudaMemcpyHostToDevice);
    }

    int n_ = 0;
    uint64_t stride_ = 0;
    uint8_t codec_ = 0;
    cudaStream_t stream_ = nullptr;
    uint8_t* arena_ = nullptr;
    float *mixed_ = nullptr, *parts_ref_ = nullptr, *parts_mix_ = nullptr, *r0_ = nullptr, *r_ref_ = nullptr, *r_mix_ = nullptr, *top_w_ = nullptr,
          *sh_out_ = nullptr, *sh_router_ = nullptr, *inject_ = nullptr;
    PeerCtl* ctl_ = nullptr;
    WindowScratch scratch_{};
    ExpertGroups groups_{};
    std::vector<uint32_t> gu_, dn_;
    std::vector<uint8_t> blob1_;
    uint32_t gu1_ = 0, dn1_ = 0;

private:
    static bool alloc(float** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(float)) == cudaSuccess; }
    bool fail(std::string& why, const char* text) {
        why = text;
        cudaGetLastError();
        return false;
    }
    void release() {
        if (stream_) cudaStreamSynchronize(stream_);
        if (groups_made_) free_expert_groups(groups_);
        if (scratch_made_) window_scratch_destroy(scratch_);
        for (void* p : {static_cast<void*>(arena_), static_cast<void*>(mixed_), static_cast<void*>(parts_ref_), static_cast<void*>(parts_mix_),
                        static_cast<void*>(r0_), static_cast<void*>(r_ref_), static_cast<void*>(r_mix_), static_cast<void*>(top_w_),
                        static_cast<void*>(sh_out_), static_cast<void*>(sh_router_), static_cast<void*>(inject_), static_cast<void*>(ctl_)})
            cudaFree(p);
        if (stream_) cudaStreamDestroy(stream_);
        cudaGetLastError();
    }
    bool scratch_made_ = false, groups_made_ = false;
};

// Inputs of a window: mostly normal values, with zeros, tiny values, huge values and a subnormal mixed in.
void fill_inputs(std::mt19937_64& rng, std::vector<float>& mixed, std::vector<float>& sh_out, std::vector<float>& r0, std::vector<float>& top_w,
                 std::vector<float>& sh_router, std::vector<float>& inject) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (float& v : mixed) {
        v = normal(rng);
        const float u = unit(rng);
        if (u < 1.0f / 64) v = 0.0f;
        else if (u < 2.0f / 64) v *= 1e-30f;
        else if (u < 3.0f / 64) v *= 1e4f;
        else if (u < 4.0f / 64) v = 1.0e-40f;
    }
    for (float& v : sh_out) v = normal(rng);
    for (float& v : r0) v = normal(rng);
    for (float& v : top_w) v = 0.05f + 0.95f * unit(rng);
    for (float& v : sh_router) v = normal(rng);
    for (float& v : inject) v = normal(rng);
}

}  // namespace

bool peer_check(PeerTier& peer, ExpertBlobSource& src, const PeerCheckOptions& opt, std::string& report) {
    report.clear();
    if (!peer.is_open()) {
        report = "peer not open\n";
        return false;
    }
    const int n = opt.n_experts;
    if (n < 8 || n > 64 || n > peer.n_slots() || n > src.count()) {
        report = "bad number of experts under test\n";
        return false;
    }
    OnDevice on(opt.main_device);
    Rig rig;
    std::string why;
    if (!rig.setup(peer, src, n, opt.main_device, why)) {
        report = "setup: " + why + "\n";
        return false;
    }
    peer.stop();
    peer.reset_ring(opt.ring_base);
    {
        PeerCtl c{};
        c.ring = opt.ring_base;
        cudaMemcpy(rig.ctl_, &c, sizeof c, cudaMemcpyHostToDevice);
    }
    std::string err;
    if (!peer.start(err)) {
        report = err + "\n";
        return false;
    }
    peer.set_active(true);

    std::mt19937_64 rng(opt.seed);
    const double share[6] = {1.0, 0.5, 1.0, 0.0, 0.3, 0.7};
    int rings = 0, peer_groups_total = 0, bad_windows = 0;
    std::vector<float> h_mixed(kMaxT * kRowF), h_sh_out(kMaxT * kRowF), h_r0(kMaxT * kHc), h_top_w(kMaxT * kSlots), h_sh_router(kMaxT),
        h_inject(kMaxT * kSlots);
    std::vector<float> h_ref(kMaxT * kHc), h_mix(kMaxT * kHc), h_parts_ref(kMaxT * kSlots * kRowF), h_rows(kPeerMaxEntries * kRowF);
    std::vector<int> perm(static_cast<size_t>(n));

    for (int wi = 0; wi < opt.windows; ++wi) {
        // ---- shape ----
        const int T = wi == 0 ? 1 : wi == 1 ? kMaxT : 1 + static_cast<int>(rng() % kMaxT);
        const double p = share[wi % 6];
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::vector<char> in_peer(static_cast<size_t>(n), 0);
        for (int e = 0; e < n; ++e) in_peer[static_cast<size_t>(e)] = unit(rng) < p ? 1 : 0;
        int row_expert[kMaxT][kSlots] = {};   // expert of router slot k of row t: 8 distinct per row
        for (int t = 0; t < T; ++t) {
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < kSlots; ++k) row_expert[t][k] = perm[static_cast<size_t>(k)];
        }
        // ---- inputs ----
        fill_inputs(rng, h_mixed, h_sh_out, h_r0, h_top_w, h_sh_router, h_inject);
        cudaMemcpy(rig.mixed_, h_mixed.data(), h_mixed.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rig.sh_out_, h_sh_out.data(), h_sh_out.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rig.r0_, h_r0.data(), h_r0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rig.top_w_, h_top_w.data(), h_top_w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rig.sh_router_, h_sh_router.data(), h_sh_router.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rig.inject_, h_inject.data(), h_inject.size() * 4, cudaMemcpyHostToDevice);

        // ---- groups: one per expert that appears, in expert order ----
        struct Appearance {
            uint32_t mask = 0;
            uint8_t slot_k[kMaxT] = {};
        };
        std::vector<Appearance> app(static_cast<size_t>(n));
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kSlots; ++k) {
                Appearance& a = app[static_cast<size_t>(row_expert[t][k])];
                a.mask |= 1u << t;
                a.slot_k[t] = static_cast<uint8_t>(k);
            }
        std::vector<ExpertGroup> all, local;
        std::vector<PeerGroupDesc> remote;
        uint8_t peer_mask[8] = {};
        for (int e = 0; e < n; ++e) {
            const Appearance& a = app[static_cast<size_t>(e)];
            if (a.mask == 0) continue;
            all.push_back(rig.group_of(e, a.mask, a.slot_k));
            if (in_peer[static_cast<size_t>(e)]) {
                PeerGroupDesc d{};
                d.slot = e;
                d.row_mask = a.mask;
                for (int t = 0; t < kMaxT; ++t) d.slot_k[t] = a.slot_k[t];
                remote.push_back(d);
                for (int t = 0; t < T; ++t)
                    if ((a.mask >> t) & 1u) peer_mask[t] |= static_cast<uint8_t>(1u << a.slot_k[t]);
            } else {
                local.push_back(all.back());
            }
        }
        const int n_peer = static_cast<int>(remote.size());

        // ---- reference: every expert on the main card ----
        rig.upload_local(all);
        cudaMemset(rig.parts_ref_, 0xFF, kMaxT * kSlots * kRowF * sizeof(float));   // NaN pattern: shows a slot nobody wrote
        cudaDeviceSynchronize();   // copies on the legacy stream do not order against the non-blocking stream
        {
            const WindowScratchScope scope(&rig.scratch_);
            win_experts(rig.groups_, 0, rig.mixed_, rig.parts_ref_, T, rig.stream_);
        }
        cudaMemcpyAsync(rig.r_ref_, rig.r0_, kMaxT * kHc * sizeof(float), cudaMemcpyDeviceToDevice, rig.stream_);
        win_combine(rig.parts_ref_, rig.top_w_, rig.sh_out_, rig.sh_router_, rig.inject_, rig.r_ref_, T, rig.stream_);
        cudaStreamSynchronize(rig.stream_);

        // ---- mixed: the peer's share through the ring ----
        rig.upload_local(local);
        rig.upload_peer(remote, peer_mask);
        cudaMemset(rig.parts_mix_, 0xFF, kMaxT * kSlots * kRowF * sizeof(float));
        cudaDeviceSynchronize();
        launch_peer_publish(peer.main_link(), rig.ctl_, 0, rig.mixed_, T, rig.groups_.peer_groups, rig.groups_.n_peer, rig.groups_.peer_mask,
                            rig.stream_);
        {
            const WindowScratchScope scope(&rig.scratch_);
            win_experts(rig.groups_, 0, rig.mixed_, rig.parts_mix_, T, rig.stream_);
        }
        cudaMemcpyAsync(rig.r_mix_, rig.r0_, kMaxT * kHc * sizeof(float), cudaMemcpyDeviceToDevice, rig.stream_);
        win_combine_peer(rig.parts_mix_, rig.top_w_, rig.sh_out_, rig.sh_router_, rig.inject_, rig.r_mix_, T, peer.main_link(), rig.ctl_, 0,
                         rig.groups_.peer_mask, 2000000000ull, rig.stream_);
        cudaError_t ce = cudaStreamSynchronize(rig.stream_);
        if (ce == cudaSuccess) ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            report += sf("CUDA error in window %d: %s\n", wi, cudaGetErrorString(ce));
            cudaGetLastError();
            return false;   // the driver is left running (the next check stops it first)
        }
        peer_groups_total += n_peer;
        if (n_peer > 0) ++rings;

        // ---- compare ----
        bool bad = false;
        cudaMemcpy(h_ref.data(), rig.r_ref_, h_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mix.data(), rig.r_mix_, h_mix.size() * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < T * kHc && !bad; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &h_ref[static_cast<size_t>(i)], 4);
            std::memcpy(&b, &h_mix[static_cast<size_t>(i)], 4);
            if (a != b) {
                report += sf("window %d (T=%d, %d peer groups): R differs at row %d element %d: %08x vs %08x\n", wi, T, n_peer, i / kHc, i % kHc, a, b);
                bad = true;
            }
        }
        if (!bad) {   // R is equal: the peer's own rows must equal the reference parts as well
            cudaMemcpy(h_parts_ref.data(), rig.parts_ref_, h_parts_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_rows.data(), peer.main_link().rows, h_rows.size() * 4, cudaMemcpyDefault);
            for (int t = 0; t < T && !bad; ++t)
                for (int k = 0; k < kSlots && !bad; ++k) {
                    if (!((peer_mask[t] >> k) & 1u)) continue;
                    const size_t at = static_cast<size_t>(t * kSlots + k) * kRowF;
                    if (std::memcmp(&h_rows[at], &h_parts_ref[at], kRowF * 4) != 0) {
                        report += sf("window %d: the peer's row (t=%d, k=%d) differs from the main card's\n", wi, t, k);
                        bad = true;
                    }
                }
        }
        if (bad) ++bad_windows;
        if (peer.lost()) {
            report += "peer lost: " + peer.lost_reason() + "\n";
            ++bad_windows;
            break;
        }
    }

    PeerCtl c{};
    cudaMemcpy(&c, rig.ctl_, sizeof c, cudaMemcpyDeviceToHost);
    peer.stop();
    peer.set_active(false);
    const uint32_t bad_slots = peer.bad_slots();
    report += sf("%d windows, %d rings, %d peer groups, %u timeouts, %u bad slots, %d windows differ\n", opt.windows, rings, peer_groups_total, c.timeouts,
                 bad_slots, bad_windows);
    return bad_windows == 0 && c.timeouts == 0 && bad_slots == 0;
}

}  // namespace bfuzed::peer
