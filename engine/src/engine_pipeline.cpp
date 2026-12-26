// Window engine glue of BFuzedEngine (runtime/window_engine.hpp): graph set-up and the single-token step used by short prefills.
// Decoding itself runs through runtime/gen_loop (plain and speculative alike).
#include "memory/card_free.hpp"
#include "memory/memory_probe.hpp"
#include "engine.hpp"
#include <fstream>
#include "cache/direct_file.hpp"
#include "cache/pool_state.hpp"
#include "cache/tensor_walk.hpp"
#include "util/raw_vector.hpp"
#include "peer/peer_plan.hpp"
#include "peer/peer_selftest.hpp"
#include "per_device.hpp"
#include "util/console.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------
// second-GPU expert tier
// ---------------------------------------------------------------------------------------------------------------------
namespace {
// Expert blobs read from the model file and checked against the checksum sidecar (the second card's experts have no RAM copy).
class FileBlobs : public peer::ExpertBlobSource {
public:
    FileBlobs(const LoadedModel& m, const std::vector<int>& gids) : m_(m), g_(gids), f_(m.model_path, std::ios::binary) {}
    int count() const override { return static_cast<int>(g_.size()); }
    bool read(int i, std::vector<uint8_t>& blob, uint32_t& gu, uint32_t& dn, std::string& err) override {
        const int gid = g_[static_cast<size_t>(i)];
        const auto& ent = m_.expert_table[static_cast<size_t>(gid)];
        blob.assign(ent.total_bytes, 0);
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(ent.file_offset));
        f_.read(reinterpret_cast<char*>(blob.data()), ent.total_bytes);
        if (!f_) { err = "cannot read expert " + std::to_string(gid) + " from the model file"; return false; }
        if (!m_.check_or_heal_expert_blob(gid, blob.data(), err)) return false;
        gu = ent.gu_offset;
        dn = ent.dn_offset;
        return true;
    }

private:
    const LoadedModel& m_;
    const std::vector<int>& g_;
    std::ifstream f_;
};
}  // namespace

// Experts the second card takes: what fits in its free memory, or in --peer-vram.
int BFuzedEngine::peer_slots_for(const EngineConfig& cfg, std::string& err) {
    int peer_dev = 1;
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (peer_dev >= ndev) { err = "the second card is not visible to the process"; return 0; }
    peer::PeerPlanInput in;
    if (const uint64_t largest = largest_expert_bytes(cfg.model_path, cfg.draft_mode == SpecMode::MTP)) in.slot_bytes = largest;   // a slot of the arena holds any expert
    {   // the prefill rows share keeps buffers on the second card (peer/peer_rows.hpp): they come out of the arena's room
        int want = std::min(cfg.prefill_chunk, cfg.max_seq_len);
        if (cfg.prompt_hint > 0) want = std::min(want, (cfg.prompt_hint + 255) / 256 * 256);
        in.buffers_bytes += peer::PeerRows::device_bytes_for(std::max(kPrefillMaxChunk, want));
    }
    int room = 0;
    {
        peer::OnDevice on(peer_dev);
        CardFree free;
        card_free(free);
        const uint64_t f = free_by_both(free, 768ull << 20), t = free.total;
        in.peer.vram_free = f;
        if (cfg.peer_vram_spec.given) {
            const uint64_t cap = mem_spec_bytes(cfg.peer_vram_spec, t);
            in.peer.vram_free = std::min<uint64_t>(f, cap + in.reserve_bytes);   // the ceiling is what the tier may take: the reserve comes on top
        }
        room = peer::peer_room_slots(in);
    }
    int n = room;
    n = std::min(n, 40 * kNumExperts);
    if (n < 16) err = "the second card has room for fewer than 16 experts";
    return n;
}

// --gpu auto with a second supported card: the main card's plan (the same estimate the RAM contract uses) says whether every expert fits;
// if not, the per-step time of one and of two cards is predicted (peer/peer_plan.hpp). Sets cfg_.gpu_peer and peer_planned_ and prints the line.
void BFuzedEngine::gpu_auto_decide(const EngineConfig& cfg, int main_exp_slots, uint64_t stride, uint64_t avg_bytes, int total_experts) {
    const EngineConfig::GpuAuto& a = cfg.gpu_auto;
    const double avg = avg_bytes ? static_cast<double>(avg_bytes) : static_cast<double>(stride);
    peer::CardsInput in;
    in.total_experts = total_experts;
    in.avg_expert_bytes = avg;
    in.main_experts = static_cast<double>(std::max(0, main_exp_slots - 16)) * static_cast<double>(stride) / avg;   // 16 scratch slots
    in.main_gbps = a.main_gbps;
    in.peer_gbps = a.peer_gbps;
    in.link_gbps = a.link_gbps;
    in.rows = cfg.draft_mode == SpecMode::DFLASH2 ? 8 : cfg.draft_mode == SpecMode::MTP ? 2 : 1;
    peer::PeerPlanInput pin;
    pin.slot_bytes = stride;   // as peer_slots_for sizes the second card's arena
    pin.peer.vram_free = a.peer_free;
    {
        int want = std::min(cfg.prefill_chunk, cfg.max_seq_len);
        if (cfg.prompt_hint > 0) want = std::min(want, (cfg.prompt_hint + 255) / 256 * 256);
        pin.buffers_bytes += peer::PeerRows::device_bytes_for(std::max(kPrefillMaxChunk, want));
    }
    const int room = a.peer_free ? peer::peer_room_slots(pin) : 0;
    in.peer_experts = std::min(room, 40 * kNumExperts);
    const peer::CardsPrediction pr = peer::predict_cards(in);
    char buf[320];
    if (pr.fits_one) {
        console::detail("  [cards] %s only (the model fits)\n", console::ours(a.main_label));
        return;
    }
    if (in.peer_experts >= 16 && pr.use_two) {
        std::string err;
        const int n = peer_slots_for(cfg, err);
        if (n >= 16) {
            peer_planned_ = n;
            cfg_.gpu_peer = true;
            std::snprintf(buf, sizeof buf, "%s + %s expert tier (predicted 2 cards faster: %.2f vs %.2f ms per step; RAM misses %.1f -> %.1f, %.0f ring layers of %.0f us; main %.0f + second %.0f of %d experts)",
                          a.main_label.c_str(), a.peer_label.c_str(), pr.ms_two, pr.ms_one, pr.misses_one, pr.misses_two, pr.rings, pr.per_ring_us, in.main_experts, in.peer_experts, total_experts);
            console::detail("  [cards] %s\n", console::ours(buf));
            return;
        }
    }
    std::snprintf(buf, sizeof buf, "%s only (predicted 2 cards not faster: %.2f vs %.2f ms per step; RAM misses %.1f -> %.1f, %.0f ring layers of %.0f us; main %.0f + second %.0f of %d experts)",
                  a.main_label.c_str(), pr.ms_two, pr.ms_one, pr.misses_one, pr.misses_two, pr.rings, pr.per_ring_us, in.main_experts, in.peer_experts, total_experts);
    console::detail("  [cards] %s\n", console::ours(buf));
}

bool BFuzedEngine::peer_open(std::string& err) {
    int peer_dev = 1;
    peer::PeerTier::Config pc;
    pc.device = peer_dev;
    pc.main_device = kMainDevice;
    pc.n_slots = peer_planned_;
    pc.stride = model_.max_expert_slot_bytes;
    pc.codec = static_cast<uint8_t>(model_.expert_codec());
    pc.activity = &activity_;
    if (!peer_.open(pc, err)) return false;
    peer_on_ = true;
    return true;
}

uint64_t BFuzedEngine::peer_ram_open(const std::vector<int>& owned) {
    peer_ram_.assign(kPoolGids, nullptr);
    uint64_t room = 0;
    {   // what the plan leaves: the cap less what the engine has and will take, and what the PC can hand out now less the reserve; a quarter of it stays free
        const uint64_t cold = static_cast<uint64_t>(vram_plan_.cold_kv_ram_max_gib * 1073741824.0), pool = cache_.stats().ram_pool_bytes;
        const uint64_t avail = host_available_now(), keep = ram_reserve_bytes() + ram_later_bytes_ + cold;
        room = avail > keep ? avail - keep : 0;
        if (ram_budget_.cap != UINT64_MAX) room = std::min(room, ram_budget_.cap > pool + cold + ram_other_bytes_ ? ram_budget_.cap - pool - cold - ram_other_bytes_ : 0);
        if (ram_budget_.pinned_cap != UINT64_MAX) room = std::min(room, ram_budget_.pinned_cap > pool + cold ? ram_budget_.pinned_cap - pool - cold : 0);
        room = room / 4 * 3;
    }
    constexpr uint64_t kBlock = 256ull << 20;
    uint64_t total = 0, left = 0;
    uint8_t* at = nullptr;
    for (const int gid : owned) {
        const uint64_t bytes = (static_cast<uint64_t>(model_.expert_table[static_cast<size_t>(gid)].total_bytes) + 4095) / 4096 * 4096;
        if (left < bytes) {
            void* block = nullptr;
            if (total + kBlock > room || cudaHostAlloc(&block, kBlock, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); break; }
            peer_ram_blocks_.push_back(block);
            total += kBlock;
            at = static_cast<uint8_t*>(block);
            left = kBlock;
        }
        peer_ram_[static_cast<size_t>(gid)] = at;
        at += bytes;
        left -= bytes;
    }
    return total;
}

uint64_t BFuzedEngine::peer_ram_give_back() {
    std::unique_lock<std::mutex> lk(peer_ram_mu_, std::try_to_lock);
    if (!lk.owns_lock() || peer_ram_blocks_.empty()) return 0;
    peer_ram_.clear();
    const uint64_t bytes = static_cast<uint64_t>(peer_ram_blocks_.size()) * (256ull << 20);
    for (void* b : peer_ram_blocks_) cudaFreeHost(b);
    peer_ram_blocks_.clear();
    return bytes;
}

// The slots of the second card from `first_slot` on, which its own experts leave empty, take copies of the experts in the main card's last slots: their
// slots are the first that a longer context or a prompt's workspace takes. The planner asks the main card first, so a copy computes only while the main
// card has lost its expert, which would be a miss in RAM without it. Where an expert lives (main card or RAM) does not change. Returns the number of
// copies, or -1 with `err`.
int BFuzedEngine::peer_copies(int first_slot, std::vector<int32_t>& table, std::vector<int>& gid_of_slot, std::vector<uint8_t>& hold, std::string& err) {
    const std::vector<int> tail = cache_.tail_residents(peer_.n_slots() - first_slot);
    void* blob = nullptr;
    if (tail.empty() || cudaHostAlloc(&blob, model_.max_expert_slot_bytes, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); return 0; }
    int slot = first_slot;
    for (const int gid : tail) {
        const auto& ent = model_.expert_table[static_cast<size_t>(gid)];
        const uint8_t* const at = cache_.peek_slot_base(gid);
        if (!at) continue;
        if (cudaMemcpy(blob, at, ent.total_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); err = "cannot read an expert of the main card"; break; }
        if (!model_.check_or_heal_expert_blob(gid, blob, err) || !peer_.put_expert(slot, blob, ent.total_bytes, ent.gu_offset, ent.dn_offset, err)) break;
        table[static_cast<size_t>(gid)] = slot;
        gid_of_slot[static_cast<size_t>(slot)] = gid;
        hold[static_cast<size_t>(gid)] = 1;
        ++slot;
    }
    cudaFreeHost(blob);
    return err.empty() ? slot - first_slot : -1;
}

bool BFuzedEngine::peer_fill(std::string& err) {
    if (!peer_on_) return true;
    const std::vector<int> owned = cache_.peer_gids();   // chosen by the cache: the hottest experts outside VRAM, no RAM copy
    const int n = static_cast<int>(owned.size());
    auto fail = [&](const std::string& why) { err = "the second card: " + why; return false; };   // the experts have no other home: no fallback
    if (n == 0) {   // every expert has a home on the main card: the second card has nothing to hold, the engine runs on one card
        peer_release();
        console::detail("  [peer] second GPU not used: all experts fit on the main GPU\n");
        return true;
    }
    if (n < 16 || n > peer_.n_slots()) return fail("the cache gave it " + std::to_string(n) + " experts");
    // the start-up check: the same windows on both cards, bit for bit (peer slots [0, 12) are used and refilled below)
    {
        std::vector<int> test(owned.begin(), owned.begin() + 12);
        FileBlobs src(model_, test);
        peer::PeerCheckOptions o;
        o.n_experts = 12;
        o.windows = 8;
        o.main_device = kMainDevice;
        std::string report;
        if (!peer::peer_check(peer_, src, o, report)) return fail("the bit-compare against the main card failed: " + report);
    }
    std::vector<int32_t> table(kPoolGids, -1);
    const uint64_t ram_copies = peer_ram_open(owned);
    {   // They come from the file as the main card's do (cache/tensor_walk.hpp), a part at a time in RAM, and go to their slots from there.
        const size_t stride = (static_cast<size_t>(model_.max_expert_slot_bytes) + 4095) / 4096 * 4096;
        const int kPart = static_cast<int>(std::max<size_t>(16, (256u << 20) / stride));
        RawVector<uint8_t> part;
        try {
            part.resize(stride * static_cast<size_t>(std::min(n, kPart)));
        } catch (const std::bad_alloc&) {
            return fail("not enough RAM to read its experts");
        }
        const auto name = [](int g) { return "expert " + std::to_string(g % kNumExperts) + " of layer " + std::to_string(g / kNumExperts); };
        const auto entry = [&](int i) -> const BFuzedExpertEntry& { return model_.expert_table[static_cast<size_t>(owned[static_cast<size_t>(i)])]; };
        for (int from = 0; from < n; from += kPart) {
            const int to = std::min(n, from + kPart);
            std::vector<TensorPlace> place;
            for (int i = from; i < to; ++i) place.push_back({owned[static_cast<size_t>(i)], entry(i).file_offset, entry(i).total_bytes, nullptr, part.data() + static_cast<size_t>(i - from) * stride});
            if (!TensorWalk{model_.model_path, model_.verify_integrity ? model_.sums.experts.data() : nullptr, name, cached_reads_for(model_.model_path)}.run(place, err)) return false;
            for (int i = from; i < to; ++i) {
                const BFuzedExpertEntry& e = entry(i);
                const uint8_t* const blob = part.data() + static_cast<size_t>(i - from) * stride;
                if (!peer_.put_expert(i, blob, e.total_bytes, e.gu_offset, e.dn_offset, err)) return false;
                table[static_cast<size_t>(owned[static_cast<size_t>(i)])] = i;
                if (ram_copies > 0)
                    if (uint8_t* const copy = peer_ram_[static_cast<size_t>(owned[static_cast<size_t>(i)])]) std::memcpy(copy, blob, e.total_bytes);
            }
        }
    }
    std::vector<int> gid_of_slot(static_cast<size_t>(peer_.n_slots()), -1);
    for (int i = 0; i < n; ++i) gid_of_slot[static_cast<size_t>(i)] = owned[static_cast<size_t>(i)];
    std::vector<uint8_t> hold(kPoolGids, 0);
    const int copies = peer_copies(n, table, gid_of_slot, hold, err);
    if (copies < 0) return fail(err);
    if (cudaMalloc(reinterpret_cast<void**>(&d_peer_slot_), table.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_peer_slot_, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "peer slot table allocation failed";
        return false;
    }
    cache_.set_peer_slot_table(d_peer_slot_);
    {
        peer_scrub_.init(peer_, model_, std::move(gid_of_slot), cfg_.scrub.gpu_slices_per_s, &activity_, [this] { wake(); });
        if (cfg_.scrub.enabled) peer_scrub_.start();
        peer::PeerPlacement pl;
        pl.init(kPoolGids, peer_.n_slots());
        pl.fill(owned);
        peer::PeerAdaptOptions ao;
        ao.every = cfg_.peer_adapt_every;
        peer_adapt_.init(peer_, cache_, model_, std::move(pl), d_peer_slot_, &peer_scrub_, ao);
        peer_adapt_.set_hold(std::move(hold));
    }
    peer_.reset_ring(0);
    {
        if (!peer_.start(err)) return false;
        peer_.set_active(true);
    }
    console::detail("  [peer] second GPU (device %d) owns %d experts and has a copy of %d of the main card's; RAM copies for prompts %.1f GiB\n", peer_.device(), n, copies,
                 static_cast<double>(ram_copies) / 1073741824.0);
    peer_rows_open();   // the prefill rows share; when it cannot start, the prompt path stages those experts on the main card
    return true;
}

void BFuzedEngine::peer_release() {
    peer_rows_close();
    peer_scrub_.stop();
    if (peer_.is_open()) peer_.close();
    peer_on_ = false;
    if (d_peer_slot_) { cudaFree(d_peer_slot_); d_peer_slot_ = nullptr; }
    cache_.set_peer_slot_table(nullptr);
    peer_ram_give_back();
}

bool BFuzedEngine::window_init(std::string& err) {
    WindowEngineInit wi;
    wi.model = &model_;
    wi.cache = &cache_;
    wi.ple = &ple_;
    wi.gdn_rec = d_gdn_states_;
    wi.gdn_conv = d_gdn_conv_states_;
    wi.idx_tail = d_idx_k_tail_;
    wi.ple_hist = d_ple_hist_;
    wi.kv = kv_view_;
    wi.kv_pool = &kv_pool_;
    wi.rope_cos = d_rope_cos_;
    wi.rope_sin = d_rope_sin_;
    wi.rope_map = rope_prim_.device();
    wi.max_seq = cfg_.max_seq_len;
    wi.admit = cache_opt_.admit;
    wi.d_logits = d_logits_;
    wi.batch_rows = batch_rows_;   // the logits hold that many rows (engine.cpp)
    wi.d_aux = d_win_aux_;
    wi.scrub = cfg_.scrub;
    wi.scrub.activity = &activity_;
    wi.scrub.wake = [this] { wake(); };
    if (cache_.file_armed()) wi.external_error = [this] { return cache_.file_error(); };   // (armed and empty: "" until a give-back leaves experts in the file)
    if (cache_opt_.segmented || cache_.file_tier() || cfg_.dynamic_ram || cache_.ram_chunks_total() > 0) {
        wi.memory_pending = [this] { return memory_resize_pending(); };
        wi.memory_resize = [this](cudaStream_t s) { memory_resize(s); };
    }
    wi.dead_from_lambda = cfg_.dead_from_lambda;   // --dead-from-lambda; 0 = off
    wi.peer = peer_on_ ? &peer_ : nullptr;
    wi.peer_scrub = peer_on_ ? &peer_scrub_ : nullptr;
    wi.peer_adapt = peer_on_ ? &peer_adapt_ : nullptr;
    wi.stream = stream_compute_;   // prefill, state reset and decode are ordered on one stream
    if (!we_.init(wi, err)) return false;
    const WindowEngineStats& st = we_.stats();
    return true;
}

// Host wait for the next cycle's record (the only wait of the decode loop: a poll of mapped memory).
bool BFuzedEngine::window_wait(AcceptOut& out, std::string& err) {
    using Clk = std::chrono::steady_clock;
    const auto t0 = Clk::now();
    uint32_t spins = 0;
    while (!we_.poll(out)) {
        _mm_pause();
        if ((++spins & 0xFFFFFu) == 0u) {
            if (!we_.check(err)) return false;
            if (std::chrono::duration<double>(Clk::now() - t0).count() > 60.0) { err = "window engine: timed out waiting for a token"; return false; }
        }
    }
    return true;
}

bool BFuzedEngine::window_step(int32_t token_id, int pos, int32_t prev0, int32_t prev1, int32_t& next_token_out, std::string& err) {
    AcceptOut out{};
    if (!we_.begin(token_id, pos, prev0, prev1, err) || !we_.enqueue_cycle(1, nullptr, err) || !window_wait(out, err) || !we_.check(err))
        return false;
    next_token_out = out.tokens[0];
    return true;
}

}  // namespace bfuzed
