// --gpu parsing, the card table and the choice (gpu_select.hpp).
#include "config/gpu_select.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace bfuzed::gpu {
namespace {
std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_card_number(const std::string& s) {
    if (s.empty() || s.size() > 3) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

std::string label(const GpuCard& c, int index) {
    std::string s = "GPU " + std::to_string(index);
    if (!c.name.empty()) s += " (" + c.name + ")";
    return s;
}

}  // namespace

bool parse_gpu_spec(const std::string& text, GpuSpec& out, std::string& err) {
    out = GpuSpec{};
    const std::string t = trim(text);
    if (t.empty()) return true;
    if (t == "auto") {
        out.kind = GpuSpec::Kind::Auto;
        return true;
    }
    out.kind = GpuSpec::Kind::List;
    size_t start = 0;
    for (;;) {
        const size_t comma = t.find(',', start);
        const std::string piece = trim(t.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (!is_card_number(piece)) {
            err = "--gpu expects GPU numbers such as 0 or 0,1, or auto, got '" + piece + "'";
            return false;
        }
        out.list.push_back(std::atoi(piece.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    for (size_t i = 0; i < out.list.size(); ++i)
        for (size_t j = i + 1; j < out.list.size(); ++j)
            if (out.list[i] == out.list[j]) {
                err = "--gpu: card " + std::to_string(out.list[i]) + " is listed twice";
                return false;
            }
    return true;
}

bool gpu_supported(const GpuCard& c) {
    if (c.cc_major == 0) return true;   // unknown card: nothing to check against
    const int cc = 10 * c.cc_major + c.cc_minor;
    return cc == 86 || cc == 89 || cc == 120;
}

GpuChoice choose_gpus(const GpuSpec& spec, const std::vector<GpuCard>& visible, bool known) {
    GpuChoice r;
    const int n = static_cast<int>(visible.size());
    switch (spec.kind) {
    case GpuSpec::Kind::Unset:
        if (!known) {   // no card table at all: card 0 alone
            r.cards = {0};
            return r;
        }
        [[fallthrough]];
    case GpuSpec::Kind::Auto: {
        if (!known) {
            r.error = "the NVIDIA driver does not tell which cards there are. Name one with --gpu 0.";
            return r;
        }
        std::vector<int> cand;
        for (int i = 0; i < n; ++i)
            if (gpu_supported(visible[static_cast<size_t>(i)])) cand.push_back(i);   // an unsupported card is skipped silently
        if (cand.empty()) {
            r.error = n == 0 ? "no NVIDIA card was found, or its driver is too old for this program (R580 or newer is needed)." : "none of the cards is of the RTX 30, 40 or 50 series, and this program needs one.";
            return r;
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
            const GpuCard& x = visible[static_cast<size_t>(a)];
            const GpuCard& y = visible[static_cast<size_t>(b)];
            if (x.mem_gbps != y.mem_gbps) return x.mem_gbps > y.mem_gbps;
            const int new_x = 10 * x.cc_major + x.cc_minor, new_y = 10 * y.cc_major + y.cc_minor;   // an RTX 3090 Ti and a 4090 have the same memory
            return new_x != new_y ? new_x > new_y : x.vram > y.vram;
        });
        r.cards.push_back(cand[0]);
        if (cand.size() >= 2) {
            r.cards.push_back(cand[1]);
            r.auto_decide = true;
        }
        return r;
    }

    case GpuSpec::Kind::List: {
        if (spec.list.empty()) {
            r.error = "--gpu names no card";
            return r;
        }
        if (known) {
            for (const int v : spec.list) {
                if (v < 0 || v >= n) {
                    r.error = "--gpu: there is no card " + std::to_string(v) + (n == 1 ? std::string(". This computer has one card, number 0.") : ". The cards of this computer are numbered 0 to " + std::to_string(n - 1) + " (nvidia-smi lists them).");
                    return r;
                }
                if (!gpu_supported(visible[static_cast<size_t>(v)])) {
                    r.error = "--gpu: " + label(visible[static_cast<size_t>(v)], v) + " is not of the RTX 30, 40 or 50 series";
                    return r;
                }
            }
        }
        r.cards.push_back(spec.list[0]);
        if (spec.list.size() >= 2) r.cards.push_back(spec.list[1]);
        for (size_t i = 2; i < spec.list.size(); ++i)
            r.notes.push_back("--gpu: card " + std::to_string(spec.list[i]) + " stays idle, two are the most the engine uses.");
        return r;
    }
    }
    return r;
}

bool share_alike(const GpuCard& main, const GpuCard& second, double speed_main, double speed_second) {
    return main.cc_major > 0 && main.cc_major == second.cc_major && main.cc_minor == second.cc_minor && speed_main > 0 && speed_second >= 0.9 * speed_main && speed_main >= 0.9 * speed_second &&
           second.vram > 0 && second.vram_free >= second.vram - second.vram / 8;
}

std::string visible_devices_for(const GpuChoice& c, const std::vector<GpuCard>& visible) {
    std::string s;
    std::vector<int> seen;
    for (const int i : c.cards) {
        if (i < 0 || static_cast<size_t>(i) >= visible.size()) return std::string();
        if (std::find(seen.begin(), seen.end(), i) != seen.end()) continue;
        seen.push_back(i);
        if (!s.empty()) s += ",";
        s += visible[static_cast<size_t>(i)].token;
    }
    return s;
}

std::string card_label(const GpuCard& c, int index) {
    std::string n = c.name.empty() ? "GPU" : c.name;
    return n + " (" + std::to_string(c.smi >= 0 ? c.smi : index) + ")";
}

double pcie_effective_gbps(int gen, int width) {
    if (gen <= 0 || width <= 0) return 0;
    static const double per_lane[] = {0.25, 0.5, 0.985, 1.969, 3.938, 7.877};   // GB/s of one lane, gen 1..6
    if (gen > 6) gen = 6;
    return per_lane[gen - 1] * width * 0.8;
}

std::string gpus_line(const GpuChoice& c, const std::vector<GpuCard>& visible) {
    std::string s = "gpus: ";
    for (size_t k = 0; k < c.cards.size(); ++k) {
        const int i = c.cards[k];
        const bool in_table = i >= 0 && static_cast<size_t>(i) < visible.size();
        if (k > 0) s += ", ";
        const GpuCard* card = in_table ? &visible[static_cast<size_t>(i)] : nullptr;
        s += card && !card->name.empty() ? card->name : "GPU " + std::to_string(i);
        if (card && card->smi >= 0) s += " (nvidia-smi " + std::to_string(card->smi) + ")";
        if (k == 0) s += " main";
        else if (k == 1) s += " second";
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// the card table
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct NvmlCard {
    GpuCard card;
    std::string uuid;
};

struct NvmlMemory {
    unsigned long long total, free, used;
};

#ifdef _WIN32
#define NVML_CALL __cdecl
using Library = HMODULE;
Library open_library() { return LoadLibraryW(L"nvml.dll"); }   // never unloaded
void* find_symbol(Library lib, const char* name) { return reinterpret_cast<void*>(GetProcAddress(lib, name)); }
#else
#define NVML_CALL
using Library = void*;
Library open_library() { return dlopen("libnvidia-ml.so.1", RTLD_LAZY); }
void* find_symbol(Library lib, const char* name) { return dlsym(lib, name); }
#endif

using NvmlHandle = void*;
using FnInit = int(NVML_CALL*)();
using FnShutdown = int(NVML_CALL*)();
using FnCount = int(NVML_CALL*)(unsigned int*);
using FnHandle = int(NVML_CALL*)(unsigned int, NvmlHandle*);
using FnText = int(NVML_CALL*)(NvmlHandle, char*, unsigned int);
using FnCc = int(NVML_CALL*)(NvmlHandle, int*, int*);
using FnMemory = int(NVML_CALL*)(NvmlHandle, NvmlMemory*);
using FnBusWidth = int(NVML_CALL*)(NvmlHandle, unsigned int*);
using FnMaxClock = int(NVML_CALL*)(NvmlHandle, int, unsigned int*);
using FnUInt = int(NVML_CALL*)(NvmlHandle, unsigned int*);

constexpr int kClockSm = 1, kClockMemory = 2;
constexpr double kKept = 0.85;   // of its highest clock a card keeps about so much under load

std::vector<NvmlCard> nvml_snapshot() {
    std::vector<NvmlCard> cards;
    static Library lib = open_library();
    if (!lib) return cards;
    const auto init = reinterpret_cast<FnInit>(find_symbol(lib, "nvmlInit_v2"));
    const auto count_fn = reinterpret_cast<FnCount>(find_symbol(lib, "nvmlDeviceGetCount_v2"));
    const auto handle_fn = reinterpret_cast<FnHandle>(find_symbol(lib, "nvmlDeviceGetHandleByIndex_v2"));
    if (!init || !count_fn || !handle_fn) return cards;
    const auto shutdown = reinterpret_cast<FnShutdown>(find_symbol(lib, "nvmlShutdown"));
    const auto name_fn = reinterpret_cast<FnText>(find_symbol(lib, "nvmlDeviceGetName"));
    const auto uuid_fn = reinterpret_cast<FnText>(find_symbol(lib, "nvmlDeviceGetUUID"));
    const auto cc_fn = reinterpret_cast<FnCc>(find_symbol(lib, "nvmlDeviceGetCudaComputeCapability"));
    const auto mem_fn = reinterpret_cast<FnMemory>(find_symbol(lib, "nvmlDeviceGetMemoryInfo"));
    const auto bus_fn = reinterpret_cast<FnBusWidth>(find_symbol(lib, "nvmlDeviceGetMemoryBusWidth"));
    const auto clock_fn = reinterpret_cast<FnMaxClock>(find_symbol(lib, "nvmlDeviceGetMaxClockInfo"));
    const auto cores_fn = reinterpret_cast<FnUInt>(find_symbol(lib, "nvmlDeviceGetNumGpuCores"));
    const auto gen_fn = reinterpret_cast<FnUInt>(find_symbol(lib, "nvmlDeviceGetMaxPcieLinkGeneration"));
    const auto width_fn = reinterpret_cast<FnUInt>(find_symbol(lib, "nvmlDeviceGetMaxPcieLinkWidth"));
    if (init() != 0) return cards;
    unsigned int count = 0;
    if (count_fn(&count) == 0) {
        for (unsigned int i = 0; i < count; ++i) {
            NvmlHandle h = nullptr;
            if (handle_fn(i, &h) != 0) continue;   // the index is still used up: smi stays the nvidia-smi number
            NvmlCard c;
            c.card.smi = static_cast<int>(i);
            c.card.token = std::to_string(i);
            char buf[96] = {};
            if (name_fn && name_fn(h, buf, sizeof buf) == 0) {
                std::string n = buf;
                if (n.rfind("NVIDIA ", 0) == 0) n.erase(0, 7);
                if (n.rfind("GeForce ", 0) == 0) n.erase(0, 8);
                c.card.name = n;
            }
            char ubuf[96] = {};
            if (uuid_fn && uuid_fn(h, ubuf, sizeof ubuf) == 0) c.uuid = ubuf;
            int maj = 0, min = 0;
            if (cc_fn && cc_fn(h, &maj, &min) == 0) {
                c.card.cc_major = maj;
                c.card.cc_minor = min;
            }
            NvmlMemory mem{};
            if (mem_fn && mem_fn(h, &mem) == 0) {
                c.card.vram = mem.total;
                c.card.vram_free = mem.free;
            }
            unsigned int gen = 0, width = 0;
            if (gen_fn && gen_fn(h, &gen) == 0) c.card.pcie_gen = static_cast<int>(gen);
            if (width_fn && width_fn(h, &width) == 0) c.card.pcie_width = static_cast<int>(width);
            unsigned int bits = 0, mhz = 0;
            if (bus_fn && clock_fn && bus_fn(h, &bits) == 0 && clock_fn(h, kClockMemory, &mhz) == 0 && bits > 0 && mhz > 0)
                c.card.mem_gbps = static_cast<double>(bits) / 8.0 * static_cast<double>(mhz) * 2.0 / 1000.0;   // double data rate
            unsigned int cores = 0;
            if (cores_fn && clock_fn && cores_fn(h, &cores) == 0 && clock_fn(h, kClockSm, &mhz) == 0) c.card.sm_ghz = cores / 128.0 * mhz * kKept / 1000.0;   // 128 cores an SM, on every supported card
            cards.push_back(std::move(c));
        }
    }
    if (shutdown) shutdown();
    return cards;
}

}  // namespace

std::vector<GpuCard> read_visible_cards(bool& known) {
    const std::vector<NvmlCard> snap = nvml_snapshot();
    const char* env = std::getenv("CUDA_VISIBLE_DEVICES");
    std::vector<GpuCard> out;
    if (env != nullptr && *env != '\0') {
        const std::string text = env;
        size_t start = 0;
        for (;;) {
            const size_t comma = text.find(',', start);
            const std::string tok = trim(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            GpuCard card;
            card.token = tok;
            for (const NvmlCard& s : snap) {
                const bool by_number = is_card_number(tok) && std::atoi(tok.c_str()) == s.card.smi;
                const bool by_uuid = !tok.empty() && tok == s.uuid;
                if (by_number || by_uuid) {
                    card = s.card;
                    card.token = tok;   // stays as written
                    break;
                }
            }
            out.push_back(card);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        known = true;
        return out;
    }
    known = !snap.empty();
    for (const NvmlCard& s : snap) out.push_back(s.card);
    return out;
}

void apply_gpu_choice(const GpuChoice& c, const std::vector<GpuCard>& visible) {
    const std::string list = visible_devices_for(c, visible);
    if (list.empty()) return;
#ifdef _WIN32
    _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    _putenv_s("CUDA_VISIBLE_DEVICES", list.c_str());
#else
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
    setenv("CUDA_VISIBLE_DEVICES", list.c_str(), 1);
#endif
}

}  // namespace bfuzed::gpu
