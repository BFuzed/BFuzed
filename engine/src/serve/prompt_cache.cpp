#include "serve/prompt_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "config/engine_config.hpp"
#include "memory/memory_now.hpp"
#include "platform/file_facts.hpp"
#include "product.hpp"
#include "serve/api.hpp"
#include "serve/prefix_ram.hpp"
#include "serve/prefix_store.hpp"
#include "serve/prefix_tiered.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr uint64_t kMinFree = 4ull << 30;                             // the disk tier never takes the drive below this much free space
constexpr std::chrono::seconds kStopBudget{25};                       // at a stop: capturing the conversations and writing the RAM tier to disk must take no longer (the server waits longer)
}  // namespace

PromptCache::~PromptCache() = default;
PrefixBacking* PromptCache::backing() const { return tiers_.get(); }

bool prompt_cache_folder(const std::string& named, std::string& err) {
    if (named.empty()) return true;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(named, ec);
    if (!ec) {
        const std::string trial = named + "/trial-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        if (fs::create_directory(trial, ec) && !ec) fs::remove(trial, ec);
    }
    if (ec) err = "--prompt-cache-dir: the folder '" + named + "' cannot be used (" + files::system_error(ec) + ")\nOptions: another folder | --prompt-cache-disk 0";
    return !ec;
}

std::unique_ptr<PromptCache> PromptCache::open(const ServerOptions& o, const PromptCacheUse& u, std::string& err) {
    std::unique_ptr<PromptCache> made(new PromptCache);
    PromptCache& p = *made;
    if (o.prompt_cache_ram_off) {
        p.line_ = "RAM off (--prompt-cache-ram 0)";
    } else {
        // auto: the smaller of 8 GiB, a tenth of the machine's RAM and the free RAM above the margin the engine keeps for the PC; an asked size is taken as asked
        const uint64_t total = host_total_now(), avail = host_available_now(), reserve = u.reserve() + u.later;   // the room the engine keeps for its own growth is not the cache's
        uint64_t budget = 0;
        if (o.prompt_cache_ram.given) {
            budget = mem_spec_bytes(o.prompt_cache_ram, total);
        } else {
            budget = std::min<uint64_t>({8ull << 30, total / 10, avail > reserve ? avail - reserve : 0});
            if (budget < (512ull << 20)) budget = 0;
        }
        if (budget == 0 || u.page_bytes == 0) {
            p.line_ = o.prompt_cache_ram.given ? "RAM off (the size is zero)" : "RAM off (not enough free RAM above the engine's margin)";
        } else {
            PrefixRamOptions ro;
            ro.budget_bytes = budget;
            ro.min_tokens = o.prompt_cache_ram_min_tokens;
            ro.page_image_bytes = u.page_bytes;
            ro.boundary = u.boundary;
            // never grow while the machine is short of RAM: the same reserve the engine defends, plus what the new point takes
            ro.may_grow = [keep = u.reserve](uint64_t extra) {
                const uint64_t a = host_available_now();
                return a == 0 || a >= keep() + extra;
            };
            p.ram_ = std::make_unique<PrefixRamStore>(ro);
            if (!u.watched) p.pressure_ = std::make_unique<PrefixRamPressure>(*p.ram_, [] { return host_available_now(); }, reserve, u.activity);
            char b[96];
            std::snprintf(b, sizeof(b), "RAM %.1f GB (from %d tokens)", static_cast<double>(budget) / 1073741824.0, o.prompt_cache_ram_min_tokens);
            p.line_ = b;
        }
    }
    // the disk tier: on by default (it takes what RAM gives up and what RAM has no room for, and keeps the conversations across a restart). It is written
    // only when a point leaves RAM, does not fit in it, and when the server stops. Its size: the smaller of 5 GB and 5 % of the drive's free space, or what
    // --prompt-cache-disk says (GB, or a share of the free space); it never takes the drive below 4 GB free.
    uint64_t disk_budget = 0;
    std::string disk_dir, no_room;                                         // why nothing can be kept on the drive, though nobody turned it off
    if (o.prompt_cache_disk_off) {
        p.line_ += ", disk off (--prompt-cache-disk 0)";
    } else {
        namespace fs = std::filesystem;
        const bool asked_dir = !o.prompt_cache_dir.empty();
        disk_dir = asked_dir ? o.prompt_cache_dir : config::default_path("prompt_cache");
        std::error_code ec;
        fs::create_directories(disk_dir, ec);
        const fs::space_info sp = fs::space(disk_dir, ec);
        if (ec) {
            if (asked_dir) { err = "prompt cache: cannot use '" + disk_dir + "' (" + files::system_error(ec) + ")"; return nullptr; }
            no_room = "the folder '" + disk_dir + "' cannot be used (" + files::system_error(ec) + ")";
        } else if (sp.available <= kMinFree) {
            no_room = "the drive of '" + disk_dir + "' has less than 4 GB free";
        } else {
            disk_budget = o.prompt_cache_disk.given ? mem_spec_bytes(o.prompt_cache_disk, sp.available) : std::min<uint64_t>(5ull << 30, sp.available / 20);
            if (disk_budget == 0 || (!o.prompt_cache_disk.given && disk_budget < (512ull << 20))) {
                no_room = "the drive of '" + disk_dir + "' has too little free space";
            }
        }
    }
    if (!no_room.empty()) {
        p.line_ += ", disk off";
        disk_dir.clear();
        console::warn("No conversations are kept after a restart: %s; --prompt-cache-dir names another folder\n", console::reason(no_room));
    }
    if (!disk_dir.empty()) {
        std::vector<uint8_t> id = u.identity;
        auto put = [&id](const void* at, size_t n) { id.insert(id.end(), static_cast<const uint8_t*>(at), static_cast<const uint8_t*>(at) + n); };
        put(&u.boundary, sizeof(u.boundary));
        put(&u.page_bytes, sizeof(u.page_bytes));
        put(&kStateRevision, sizeof(kStateRevision));                                        // not the version of the program: an update does not cost the user what is kept
        PrefixStoreOptions po;
        po.dir = disk_dir;
        po.budget_bytes = disk_budget;
        po.min_free_bytes = kMinFree;
        po.min_tokens = o.prompt_cache_min_tokens;
        po.page_image_bytes = u.page_bytes;
        po.boundary = u.boundary;
        po.tag = make_prefix_tag(id.data(), id.size());
        p.disk_ = std::make_unique<PrefixStore>(po);
        if (!p.disk_->open(err)) return nullptr;
        char b[64];
        std::snprintf(b, sizeof(b), " (%.1f GB, from ", static_cast<double>(disk_budget) / 1073741824.0);
        p.line_ += ", disk '" + disk_dir + "'" + b + std::to_string(o.prompt_cache_min_tokens) + " tokens), " + std::to_string(p.disk_->stored_points()) + " stored points";
    }
    if (p.ram_ || p.disk_) p.tiers_ = std::make_unique<PrefixTiered>(p.ram_.get(), p.disk_.get());
    return made;
}

void PromptCache::forget(bool in_ram, bool on_drive, uint64_t& ram_bytes, uint64_t& drive_bytes) {
    ram_bytes = in_ram && ram_ ? ram_->forget() : 0;
    drive_bytes = on_drive && disk_ ? disk_->forget() : 0;
}

uint64_t PromptCache::give_back() { return ram_ ? ram_->shrink_to(std::min(ram_->budget() / 2, ram_->bytes() / 2)) : 0; }

void PromptCache::stop(const std::function<void()>& capture) {
    if (!tiers_) return;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now(), deadline = t0 + kStopBudget;
    tiers_->stopping(deadline);
    capture();
    const PrefixBackingStats before = tiers_->stats();
    const bool complete = tiers_->flush(std::max(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()), std::chrono::milliseconds(1)));
    const PrefixBackingStats after = tiers_->stats();
    console::detail("  prompt cache at the stop: %llu points moved to disk (%.1f MB written at the stop, %.1f MB since the start), %llu points on disk, %.1f s%s\n",
                static_cast<unsigned long long>(after.points_flushed - before.points_flushed), static_cast<double>(after.disk_written_bytes - before.disk_written_bytes) / 1048576.0,
                static_cast<double>(after.disk_written_bytes) / 1048576.0, static_cast<unsigned long long>(after.disk_entries), std::chrono::duration<double>(Clock::now() - t0).count(),
                complete ? "" : " (out of time: what is not on disk is lost)");
    std::fflush(stdout);
}

}  // namespace bfuzed
