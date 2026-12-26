#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <winternl.h>
#include <d3dkmthk.h>
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "version.lib")

#include "platform/cards.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>

namespace bfuzed {
namespace {
using Clock = std::chrono::steady_clock;

constexpr UINT kNvidia = 0x10de;

bool good(NTSTATUS s) { return s >= 0; }

std::string narrow(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(std::max(n, 1)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    return s;
}

template <class T>
bool ask(D3DKMT_HANDLE card, KMTQUERYADAPTERINFOTYPE what, T& answer) {
    D3DKMT_QUERYADAPTERINFO q{};
    q.hAdapter = card;
    q.Type = what;
    q.pPrivateDriverData = &answer;
    q.PrivateDriverDataSize = sizeof(answer);
    return good(D3DKMTQueryAdapterInfo(&q));
}

D3DKMT_QUERYSTATISTICS question(LUID card, D3DKMT_QUERYSTATISTICS_TYPE what, unsigned number = 0, HANDLE process = nullptr) {
    D3DKMT_QUERYSTATISTICS s{};
    s.Type = what;
    s.AdapterLuid = card;
    s.hProcess = process;
    s.QuerySegment.SegmentId = number;                        // engines are numbered in the same place
    return s;
}

// The name a program gives itself in its file.
std::string name_in(const std::wstring& file) {
    DWORD unused = 0;
    const DWORD size = GetFileVersionInfoSizeW(file.c_str(), &unused);
    std::vector<char> all(size);
    struct Language { WORD language, page; }* spoken = nullptr;
    UINT n = 0;
    if (size && GetFileVersionInfoW(file.c_str(), 0, size, all.data()) && VerQueryValueW(all.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&spoken), &n) && n >= sizeof(Language)) {
        wchar_t key[80], *text = nullptr;
        swprintf_s(key, L"\\StringFileInfo\\%04x%04x\\FileDescription", spoken->language, spoken->page);
        if (VerQueryValueW(all.data(), key, reinterpret_cast<void**>(&text), &n) && n > 1)
            if (const std::string name = narrow(text); name.find_first_not_of(' ') != std::string::npos) return name;
    }
    const std::string whole = narrow(file.c_str()), name = whole.substr(whole.find_last_of('\\') + 1);
    return name.substr(0, name.rfind('.'));
}

}  // namespace

struct SystemCards::Impl {
    struct Card {
        D3DKMT_HANDLE handle = 0;
        LUID id{};
        SystemCard fixed;
        std::vector<unsigned> own;                            // the segments that lie on the card (the others are RAM that it can reach)
        std::vector<long long> worked;                        // each engine of it so far, in 100 ns
        double warm = 0;                                      // from here on it slows down; 0: not told
        Clock::time_point at{};
    };
    std::vector<Card> cards;
    std::vector<std::string> others;                          // names
    std::map<std::wstring, std::string> names;                // of programs, by their file

    Impl() { find(); }
    ~Impl() { let_go(); }

    void let_go() {
        for (const Card& c : cards) {
            D3DKMT_CLOSEADAPTER q{};
            q.hAdapter = c.handle;
            D3DKMTCloseAdapter(&q);
        }
        cards.clear();
        others.clear();
    }

    void find() {
        let_go();
        D3DKMT_ENUMADAPTERS2 e{};
        if (!good(D3DKMTEnumAdapters2(&e))) return;
        std::vector<D3DKMT_ADAPTERINFO> all(e.NumAdapters);
        e.pAdapters = all.data();
        if (!good(D3DKMTEnumAdapters2(&e))) return;
        for (UINT i = 0; i < e.NumAdapters; ++i) {
            Card c;
            c.handle = all[i].hAdapter;
            c.id = all[i].AdapterLuid;
            D3DKMT_ADAPTERTYPE type{};
            D3DKMT_ADAPTERADDRESS place{};
            D3DKMT_ADAPTERREGISTRYINFO words{};
            D3DKMT_QUERY_DEVICE_IDS maker{};
            D3DKMT_ADAPTER_PERFDATACAPS most{};
            D3DKMT_QUERYSTATISTICS s = question(c.id, D3DKMT_QUERYSTATISTICS_ADAPTER);
            const bool real = ask(c.handle, KMTQAITYPE_ADAPTERTYPE, type) && !type.SoftwareDevice && ask(c.handle, KMTQAITYPE_ADAPTERADDRESS, place) && good(D3DKMTQueryStatistics(&s));
            if (ask(c.handle, KMTQAITYPE_ADAPTERREGISTRYINFO, words)) c.fixed.name = narrow(words.AdapterString);
            const bool ours = ask(c.handle, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, maker) && maker.DeviceIds.VendorID == kNvidia;
            if (real && !ours && !c.fixed.name.empty()) others.push_back(c.fixed.name);
            if (!real || !ours) {
                D3DKMT_CLOSEADAPTER q{};
                q.hAdapter = c.handle;
                D3DKMTCloseAdapter(&q);
                continue;
            }
            char bus[24];
            std::snprintf(bus, sizeof(bus), "0000:%02x:%02x.%x", place.BusNumber, place.DeviceNumber, place.FunctionNumber);
            c.fixed.bus = bus;
            for (const char* first : {"NVIDIA ", "GeForce "})
                if (c.fixed.name.rfind(first, 0) == 0) c.fixed.name.erase(0, std::string(first).size());
            if (ask(c.handle, KMTQAITYPE_ADAPTERPERFDATA_CAPS, most)) c.warm = most.TemperatureWarning / 10.0;
            if (D3DKMT_SEGMENTSIZEINFO sizes{}; ask(c.handle, KMTQAITYPE_GETSEGMENTSIZE, sizes)) c.fixed.ram = sizes.SharedSystemMemorySize;
            const unsigned segments = s.QueryResult.AdapterInformation.NbSegments;
            c.worked.assign(s.QueryResult.AdapterInformation.NodeCount, 0);
            for (unsigned k = 0; k < segments; ++k) {
                s = question(c.id, D3DKMT_QUERYSTATISTICS_SEGMENT, k);
                if (good(D3DKMTQueryStatistics(&s)) && !s.QueryResult.SegmentInformation.Aperture) c.own.push_back(k);
            }
            cards.push_back(std::move(c));
        }
        std::sort(cards.begin(), cards.end(), [](const Card& a, const Card& b) { return a.fixed.bus < b.fixed.bus; });
    }

    // False: the card is gone (its driver was started anew, somebody pulled it out).
    static bool look(Card& c, SystemCard& now) {
        now = c.fixed;
        for (const unsigned k : c.own) {
            D3DKMT_QUERYSTATISTICS s = question(c.id, D3DKMT_QUERYSTATISTICS_SEGMENT, k);
            if (!good(D3DKMTQueryStatistics(&s))) return false;
            now.total += s.QueryResult.SegmentInformation.CommitLimit;
            now.used += s.QueryResult.SegmentInformation.BytesResident;
        }
        const Clock::time_point t = Clock::now();
        const double passed = std::chrono::duration<double>(t - c.at).count() * 1e7;
        const bool known = c.at != Clock::time_point{};
        double busiest = 0;
        for (size_t k = 0; k < c.worked.size(); ++k) {
            D3DKMT_QUERYSTATISTICS s = question(c.id, D3DKMT_QUERYSTATISTICS_NODE, static_cast<unsigned>(k));
            if (!good(D3DKMTQueryStatistics(&s))) continue;
            const long long worked = s.QueryResult.NodeInformation.GlobalInformation.RunningTime.QuadPart;
            busiest = std::max(busiest, static_cast<double>(worked - c.worked[k]) / passed);
            c.worked[k] = worked;
        }
        if (known) now.load = std::clamp(100.0 * busiest, 0.0, 100.0);
        c.at = t;
        D3DKMT_ADAPTER_PERFDATA p{};
        if (ask(c.handle, KMTQAITYPE_ADAPTERPERFDATA, p)) {
            if (p.Temperature) now.temperature = p.Temperature / 10.0;
            if (p.Power) now.power_share = p.Power / 10.0;
            now.hot = c.warm > 0 && p.Temperature / 10.0 >= c.warm;
        }
        D3DKMT_NODE_PERFDATA n{};
        if (ask(c.handle, KMTQAITYPE_NODEPERFDATA, n) && n.Frequency) now.clock = static_cast<double>(n.Frequency) / 1e6;
        return true;
    }

    static std::optional<uint64_t> held(HANDLE process, const Card& c) {
        uint64_t sum = 0;
        for (const unsigned k : c.own) {
            D3DKMT_QUERYSTATISTICS s = question(c.id, D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT, k, process);
            if (!good(D3DKMTQueryStatistics(&s))) return std::nullopt;
            sum += s.QueryResult.ProcessSegmentInformation.BytesCommitted;
        }
        return sum;
    }
};

SystemCards::SystemCards() : d_(std::make_unique<Impl>()) {}
SystemCards::~SystemCards() = default;

std::vector<SystemCard> SystemCards::now() {
    std::vector<SystemCard> all;
    for (int attempt = 0; attempt < 2; ++attempt) {
        all.clear();
        bool whole = true;
        for (Impl::Card& c : d_->cards) whole = Impl::look(c, all.emplace_back()) && whole;
        if (whole && !all.empty()) break;
        d_->find();
    }
    return all;
}

std::vector<std::string> SystemCards::others() const { return d_->others; }

std::vector<CardUser> SystemCards::users(const std::string& bus, uint64_t least) {
    std::vector<CardUser> all;
    const auto card = std::find_if(d_->cards.begin(), d_->cards.end(), [&](const Impl::Card& c) { return c.fixed.bus == bus; });
    if (card == d_->cards.end()) return all;
    std::vector<DWORD> ids(4096);
    DWORD bytes = 0;
    while (EnumProcesses(ids.data(), static_cast<DWORD>(ids.size() * sizeof(DWORD)), &bytes) && bytes == ids.size() * sizeof(DWORD)) ids.resize(ids.size() * 2);
    ids.resize(bytes / sizeof(DWORD));
    std::map<std::wstring, CardUser> found;
    for (const DWORD id : ids) {
        const HANDLE p = OpenProcess(PROCESS_QUERY_INFORMATION, FALSE, id);                    // the smaller right (..._LIMITED_...) is not enough for the card's memory
        if (!p) continue;
        wchar_t file[1024];
        DWORD n = static_cast<DWORD>(std::size(file));
        if (const std::optional<uint64_t> held = Impl::held(p, *card); held.value_or(0) > 0 && QueryFullProcessImageNameW(p, 0, file, &n)) {
            CardUser& u = found[file];
            u.bytes += *held;
            u.processes.push_back(id);
        }
        CloseHandle(p);
    }
    for (auto& [file, u] : found) {
        if (u.bytes < least) continue;
        auto& name = d_->names[file];
        if (name.empty()) name = name_in(file);
        u.program = narrow(file.c_str());
        u.name = name;
        all.push_back(std::move(u));
    }
    std::sort(all.begin(), all.end(), [](const CardUser& a, const CardUser& b) { return a.bytes > b.bytes; });
    return all;
}

std::optional<uint64_t> SystemCards::held(uint32_t process, const std::string& bus) {
    const HANDLE p = OpenProcess(PROCESS_QUERY_INFORMATION, FALSE, process);
    if (!p) return std::nullopt;
    std::optional<uint64_t> sum;
    for (const Impl::Card& c : d_->cards)
        if (bus.empty() || c.fixed.bus == bus)
            if (const std::optional<uint64_t> n = Impl::held(p, c)) sum = sum.value_or(0) + *n;
    CloseHandle(p);
    return sum;
}

}  // namespace bfuzed
#endif
