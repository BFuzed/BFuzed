#pragma once
// The prompt cache as the server's options ask for it (prefix_backing.hpp): a conversation that has left its request slot stays in RAM, then on disk, and comes back from there. One object a
// server: it sizes and opens the two tiers, gives RAM back while the PC is short of it, and at the stop writes to disk what only RAM holds. What depends on the model and its engine comes in
// PromptCacheUse.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "prefix_backing.hpp"
#include "util/activity.hpp"

namespace bfuzed {
struct ServerOptions;
class PrefixRamPressure;
class PrefixRamStore;
class PrefixStore;
class PrefixTiered;

// Whether the folder that somebody has named for the conversations on the drive can be used (it is made when it is not there): asked before a model is loaded. Empty: nobody has named one.
bool prompt_cache_folder(const std::string& named, std::string& err);

struct PromptCacheUse {
    size_t page_bytes = 0;                    // of 64 positions as the engine hands them over; 0: no RAM tier
    int boundary = 512;                       // stored points end at multiples of it
    std::vector<uint8_t> identity;            // what the stored bytes depend on beside these two and the product's version: the model file, the format of the cells
    std::function<uint64_t()> reserve;        // RAM the engine keeps for the PC
    uint64_t later = 0;                       // and what it will still take itself
    bool watched = false;                     // the engine watches the PC's RAM and calls give_back(); else a thread here does it
    Activity* activity = nullptr;             // whether requests run: that thread looks less often while none does. Null: they always do
};

class PromptCache {
public:
    // Null with `err` when something that was asked for cannot be had.
    static std::unique_ptr<PromptCache> open(const ServerOptions& o, const PromptCacheUse& u, std::string& err);
    ~PromptCache();
    PromptCache(const PromptCache&) = delete;
    PromptCache& operator=(const PromptCache&) = delete;

    PrefixBacking* backing() const;                                       // null: neither tier is on
    bool in_ram() const { return ram_ != nullptr; }
    const std::string& line() const { return line_; }                     // its tiers, for the log
    uint64_t give_back();                                                 // the PC is short of RAM: half of the RAM tier goes; the bytes freed
    // Somebody wants the conversations that are kept for later forgotten: those in RAM, those on the drive (of every model). The bytes freed; any thread.
    void forget(bool in_ram, bool on_drive, uint64_t& ram_bytes, uint64_t& drive_bytes);
    // The server stops. `capture` hands over the conversations that still hold a slot, then the RAM tier is written to disk, all within a bounded time: what is not on disk by then is lost,
    // nothing hangs the stop. One line for the log.
    void stop(const std::function<void()>& capture);

private:
    PromptCache() = default;
    std::unique_ptr<PrefixStore> disk_;
    std::unique_ptr<PrefixRamStore> ram_;
    std::unique_ptr<PrefixRamPressure> pressure_;
    std::unique_ptr<PrefixTiered> tiers_;
    std::string line_;
};

}  // namespace bfuzed
