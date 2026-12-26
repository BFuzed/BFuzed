#include "memory/plan_facts.hpp"

#include "memory/memory_now.hpp"
#include "memory/memory_probe.hpp"
#include "platform/cards.hpp"
#include "platform/computer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#else
#include <dlfcn.h>
#endif

namespace bfuzed {
namespace {
// What the first call of the runtime takes of a card, by both counts.
constexpr uint64_t kContext = 430ull << 20;

#ifdef _WIN32
// The adapter at an address of the PCI bus: Windows names adapters by a number of its own.
bool adapter_at(const std::string& bus, char luid[8]) {
    struct OpenFrom { LUID luid; UINT adapter; };
    struct Query { UINT adapter, type; void* data; UINT size; };
    struct Address { UINT bus, device, function; };
    struct Close { UINT adapter; };
    const HMODULE gdi = LoadLibraryW(L"gdi32.dll"), dxgi = LoadLibraryW(L"dxgi.dll");
    if (!gdi || !dxgi) return false;
    const auto open = reinterpret_cast<LONG(WINAPI*)(OpenFrom*)>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid")));
    const auto query = reinterpret_cast<LONG(WINAPI*)(const Query*)>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo")));
    const auto close = reinterpret_cast<LONG(WINAPI*)(const Close*)>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTCloseAdapter")));
    const auto create = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (!open || !query || !close || !create || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return false;
    bool found = false;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; !found && factory->EnumAdapters1(i, &a) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x10de) {
            OpenFrom o{d.AdapterLuid, 0};
            Address at{};
            if (open(&o) == 0) {
                constexpr UINT kAddress = 6;                  // KMTQAITYPE_ADAPTERADDRESS
                const Query q{o.adapter, kAddress, &at, sizeof at};
                char text[32];
                if (query(&q) == 0 && std::snprintf(text, sizeof text, "0000:%02x:%02x.%x", at.bus, at.device, at.function) > 0 && same_bus(text, bus)) std::memcpy(luid, &d.AdapterLuid, 8), found = true;
                const Close c{o.adapter};
                close(&c);
            }
        }
        a->Release();
    }
    factory->Release();
    return found;
}
#endif

// What a process holds of a card.
uint64_t held_by(uint32_t process, const CardNow& card) {
#ifdef _WIN32
    static SystemCards system;
    static const bool once = (system.now(), true);
    static_cast<void>(once);
    return system.held(process, bus_address(card.bus)).value_or(0);
#else
    struct Process { unsigned pid; unsigned long long bytes; unsigned instance, part; };
    static void* const lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!lib) return 0;
    static const auto by = reinterpret_cast<int (*)(unsigned, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    static const auto list = reinterpret_cast<int (*)(void*, unsigned*, Process*)>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
    std::vector<Process> p(128);
    unsigned n = static_cast<unsigned>(p.size());
    void* h = nullptr;
    if (!by || !list || by(static_cast<unsigned>(card.index), &h) != 0 || list(h, &n, p.data()) != 0) return 0;
    for (unsigned i = 0; i < n && i < p.size(); ++i)
        if (p[i].pid == process && p[i].bytes != ~0ull) return p[i].bytes;
    return 0;
#endif
}

}  // namespace

std::string bus_address(const std::string& any) {
    std::string s = any.size() > 7 ? "0000:" + any.substr(any.size() - 7) : any;
    for (char& c : s) c = static_cast<char>(c >= 'A' && c <= 'F' ? c - 'A' + 'a' : c);
    return s;
}

PlanFacts plan_facts(int main_card, uint32_t instead_of) {
    PlanFacts f;
    Computer computer;
    std::string note;
    bool host = false;
    for (const CardNow& c : computer.cards(false)) {
        if (!c.total) continue;
        PlanCard p{c.index, c.name, {}};
        const uint64_t given = instead_of ? held_by(instead_of, c) : 0;
        p.free.total = c.total;
        p.free.card = std::min(c.free + given, c.total);
        p.free.own = p.free.card;
#ifdef _WIN32
        // A process that has just started gets the whole budget, whatever others hold.
        p.free.pages = true;
        char luid[8];
        AdapterBudget b;
        const bool known = adapter_at(c.bus, luid);
        if (known && adapter_budget(luid, b) && b.card) p.free.own = b.card;
        if (c.index == main_card || (main_card < 0 && !host)) host = probe_host_of(known ? luid : nullptr, f.host, note);
#else
        constexpr uint64_t kKept = 1188ull << 20;             // what that budget is less than the card
        p.free.pages = driver_pages();
        if (p.free.pages) p.free.own = p.free.total - std::min(p.free.total, kKept);
#endif
        for (uint64_t* const x : {&p.free.own, &p.free.card}) *x -= std::min(*x, kContext);
        f.card.push_back(p);
    }
    if (!host && !probe_host_of(nullptr, f.host, note)) f.host = {};
    if (instead_of && f.host.total) {
        const ProcessMemory m = process_memory(instead_of);
        const uint64_t ram = m.ws_valid ? m.private_ws : m.commit;
        f.host.avail_phys = std::min(f.host.avail_phys + ram, f.host.total);
        f.host.avail_commit += m.commit;
#ifndef _WIN32
        f.host.pin_room += ram;
#endif
    }
    return f;
}

}  // namespace bfuzed
