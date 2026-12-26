#include "memory/card_free.hpp"
#include "serve/server_run.hpp"

#include <cstdio>

#include <cuda_runtime.h>

#include <filesystem>
#include <memory>

#include "lora/lora_setup.hpp"
#include "runtime/batch_port.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/serve_port.hpp"
#include "serve/shutdown_signal.hpp"
#include "serve/vision_service.hpp"
#include "util/console.hpp"

namespace bfuzed {
bool run_server(BFuzedEngine& engine, const BpeTokenizer& tok, SpecStack& decode, ServerOptions opt, int parallel, const std::function<bool(std::string&)>& finish, std::string& err) {
    opt.max_seq = engine.config().max_seq_len;
    // --parallel auto: every slot; every ready request runs in the batch while the admission books let it fit, the others wait in the queue, first
    // come first served (runtime/par_control.hpp parallel_slots). An explicit --parallel N is the same rule with N slots.
    parallel = parallel_slots(parallel, kBatchMaxSlots);
    // the prompt cache: what its bytes depend on is the model file and the KV format (the page layout and the product version are added there)
    PromptCacheUse use;
    use.page_bytes = engine.page_image_bytes();
    use.boundary = BFuzedEngine::kPrefixBoundary;
    use.reserve = [&engine] { return engine.ram_reserve_bytes(); };
    use.later = engine.ram_later_bytes();
    use.watched = engine.ram_watch_active();
    use.activity = &engine.activity();
    auto put = [&id = use.identity](const void* p, size_t n) { id.insert(id.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    const F16Sums& sums = engine.model().sums;
    put(sums.manifest, sizeof(sums.manifest));
    if (engine.config().lora) put(engine.config().lora->identity.data(), engine.config().lora->identity.size());   // merged adapters change the weights
    put(&sums.hdr.model_bytes, sizeof(sums.hdr.model_bytes));
    if (sums.empty()) {   // started without checksums: the file's own header, size and time say which model this is
        std::error_code ec;
        const uint64_t bytes = std::filesystem::file_size(engine.model().model_path, ec);
        const auto mtime = static_cast<int64_t>(std::filesystem::last_write_time(engine.model().model_path, ec).time_since_epoch().count());
        put(&engine.model().header, sizeof(engine.model().header));
        put(&bytes, sizeof(bytes));
        put(&mtime, sizeof(mtime));
    }
    const int kv_dtype = static_cast<int>(engine.config().kv_dtype);
    put(&kv_dtype, sizeof(kv_dtype));
    const std::unique_ptr<PromptCache> cache = PromptCache::open(opt, use, err);
    if (!cache) return false;
    struct BackingGuard {   // whatever way this function ends, the engine's threads must not reach the cache any more
        BFuzedEngine& e;
        ~BackingGuard() {
            e.set_ram_pressure_hook(nullptr);
            e.set_prefix_backing(nullptr);
        }
    } backing_guard{engine};
    if (cache->in_ram() && use.watched)   // when the PC needs RAM the cache goes first, before the RAM watcher retires expert chunks
        engine.set_ram_pressure_hook([c = cache.get()] {
            const uint64_t freed = c->give_back();
            if (freed > 0) console::detail("  [prompt cache] RAM is short: gave back %.0f MiB of the RAM tier before any expert\n", static_cast<double>(freed) / 1048576.0);
            return freed;
        });
    engine.set_prefix_backing(cache->backing());
    console::detail("  prompt cache: %s\n", console::reason(cache->line()));
    opt.forget = [c = cache.get()](bool ram, bool drive, uint64_t& ram_bytes, uint64_t& drive_bytes) { c->forget(ram, drive, ram_bytes, drive_bytes); };
    if (engine.dynamic_vram_active()) {   // POST /v1/vram: reserve_mib > 0 gives pool memory back until that much of the card is free, 0 takes it all back
        opt.vram_request = [&engine](int64_t reserve_mib, std::string& msg) {
            constexpr double kMiB = 1048576.0;
            if (reserve_mib > 0) {
                CardFree on_card;
                if (!card_free(on_card)) { msg = "cannot read the card's free memory"; return false; }
                const uint64_t free_b = std::min(on_card.own, on_card.card);
                const int64_t want = reserve_mib << 20, give = want - static_cast<int64_t>(free_b);
                if (give <= 0) {
                    msg = "the card already has " + std::to_string(static_cast<int64_t>(static_cast<double>(free_b) / kMiB)) + " MiB free; nothing to give back";
                    return true;
                }
                engine.request_vram_resize(give);
                msg = "giving back about " + std::to_string(give >> 20) + " MiB at the next quiet point";
                return true;
            }
            const int64_t lent = engine.vram_lent_bytes();
            if (lent <= 0) {
                msg = "nothing was given back";
                return true;
            }
            engine.request_vram_resize(-lent);
            msg = "taking back " + std::to_string(lent >> 20) + " MiB at the next quiet point";
            return true;
        };
    }
    if (opt.behind_server) opt.shutdown_request = [] { request_shutdown(); };   // POST /v1/shutdown: the server ends this engine in an orderly way
    BatchPort port(engine, decode, parallel);
    if (!port.init(err) || !finish(err)) return false;
    // the encoder was started before the engine (main.cpp); in dynamic mode its device memory is now the expert cache's slots
    if (auto* v = dynamic_cast<VisionService*>(opt.vision.get()); v && v->dynamic()) {
        v->set_lender([&engine](uint64_t bytes, std::string& e) { return engine.lend_region(bytes, e); }, [&engine] { engine.return_region(); });
        v->set_capacity([&engine] { return engine.lendable_region_bytes(); });
    }
    opt.slots = port.slots();
    const bool served = serve_port(port, tok, opt, err, [&](JobQueue& queue, Metrics& metrics) {
        // A running generation pauses (and a batch burst ends early) to let a waiting request in. That helps when the request at the head of the queue can be
        // admitted, or when a request arrived after the last look at the queue (it may fit past a blocked head). A queue whose head waits for memory or for a slot
        // and has not changed cannot be helped by a pause, and pausing every few cycles only costs the drain of the decode pipeline.
        port.set_arrival_probe([&queue, &metrics] {
            const int n = static_cast<int>(queue.size());
            return n > 0 && (metrics.queue_blocked.load() == 0 || n > metrics.queue_depth.load());
        });
    });
    port.set_arrival_probe(nullptr);   // it looked at the queue, which is gone
    if (!served) return false;
    cache->stop([&port] { port.capture_all(); });
    engine.set_prefix_backing(nullptr);
    shutdown_finished();
    return true;
}

}  // namespace bfuzed
