#include "stores.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#include "win.hpp"

namespace bfuzed::studio {
namespace {
std::wstring lower(std::wstring s) {
    CharLowerBuffW(s.data(), static_cast<DWORD>(s.size()));
    return s;
}
bool there(const std::wstring& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }

std::string read(const std::wstring& path, size_t most = 256 * 1024) {
    std::ifstream f(path.c_str(), std::ios::binary);
    std::string s(f ? most : 0, '\0');
    if (f) f.read(s.data(), static_cast<std::streamsize>(most)), s.resize(static_cast<size_t>(f.gcount()));
    return s;
}

std::wstring first_file(const std::wstring& pattern) {
    WIN32_FIND_DATAW d;
    const HANDLE h = FindFirstFileW(pattern.c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) return L"";
    FindClose(h);
    return d.cFileName;
}

// The text behind a name in Steam's files ("key"   "value") and in JSON ("key": "value").
std::string value_of(const std::string& text, const std::string& key) {
    size_t at = text.find('"' + key + '"');
    if (at == std::string::npos) return "";
    at = text.find('"', at + key.size() + 2);
    std::string v;
    for (++at; at && at < text.size() && text[at] != '"'; ++at) {
        if (text[at] == '\\' && at + 1 < text.size()) ++at;
        v += text[at];
    }
    return v;
}

// Steam's own word for one of its applications ("game", "demo", "tool", "application" ...), from the cache that it keeps on the drive. Empty: not told, or in a form that is not known here.
std::string steam_word(unsigned wanted) {
    wchar_t steam[1024] = L"";
    DWORD size = sizeof(steam);
    if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamPath", RRF_RT_REG_SZ, nullptr, steam, &size) != ERROR_SUCCESS) return "";
    const Handle file(CreateFileW((std::wstring(steam) + L"\\appcache\\appinfo.vdf").c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr));
    LARGE_INTEGER length{};
    if (!file || !GetFileSizeEx(file.get(), &length) || length.QuadPart < 64) return "";
    const Handle map(CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr));
    const auto* const b = map ? static_cast<const unsigned char*>(MapViewOfFile(map.get(), FILE_MAP_READ, 0, 0, 0)) : nullptr;
    if (!b) return "";
    const size_t n = static_cast<size_t>(length.QuadPart);
    const auto number = [&](size_t at) {
        unsigned v = 0;
        if (at + 4 <= n) std::memcpy(&v, b + at, 4);
        return v;
    };
    std::string word;
    unsigned long long names = 0;                             // where the table of the names begins
    std::memcpy(&names, b + 8, 8);
    if (number(0) == 0x07564429 && names > 16 && names + 4 < n) {
        unsigned type = ~0u, common = ~0u;
        size_t at = static_cast<size_t>(names) + 4;
        for (unsigned i = 0, all = number(static_cast<size_t>(names)); i < all && at < n && (type == ~0u || common == ~0u); ++i) {
            const char* const s = reinterpret_cast<const char*>(b + at);
            const size_t l = strnlen(s, n - at);
            if (l == 4 && !std::memcmp(s, "type", 4)) type = i;
            if (l == 6 && !std::memcmp(s, "common", 6)) common = i;
            at += l + 1;
        }
        for (at = 16; at + 68 < n && number(at); at += 8 + static_cast<size_t>(number(at + 4))) {
            if (number(at) != wanted) continue;
            const size_t end = std::min(n, at + 8 + number(at + 4));
            std::vector<unsigned> path;
            for (size_t i = at + 68; i + 5 < end && word.empty();) {
                const unsigned char kind = b[i++];
                if (kind == 8) {                              // the end of a group
                    if (path.empty()) break;
                    path.pop_back();
                    continue;
                }
                const unsigned key = number(i);
                i += 4;
                if (kind == 0) {
                    path.push_back(key);
                } else if (kind == 1) {
                    const char* const s = reinterpret_cast<const char*>(b + i);
                    const size_t l = strnlen(s, end - i);
                    if (key == type && !path.empty() && path.back() == common) word.assign(s, l);
                    i += l + 1;
                } else if (kind == 7 || kind == 10) {
                    i += 8;
                } else {
                    i += 4;
                }
            }
            break;
        }
    }
    UnmapViewOfFile(b);
    for (char& c : word) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    return word;
}

Verdict by_steam(const std::wstring& program, size_t at) {
    const std::wstring apps = program.substr(0, at + 10), rest = program.substr(at + 18), folder = rest.substr(0, rest.find(L'\\'));
    Verdict v{Verdict::Is::Nothing, narrow(apps + L"\\common\\" + folder), ""};
    WIN32_FIND_DATAW d;
    const HANDLE h = FindFirstFileW((apps + L"\\appmanifest_*.acf").c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) return v;
    do {
        const std::string manifest = read(apps + L"\\" + d.cFileName, 65536);
        if (lower(widen(value_of(manifest, "installdir"))) != lower(folder)) continue;
        v.name = value_of(manifest, "name");
        const std::string word = steam_word(static_cast<unsigned>(std::strtoul(value_of(manifest, "appid").c_str(), nullptr, 10)));
        v.is = word == "game" || word == "demo" || word == "beta" ? Verdict::Is::Game : word.empty() ? Verdict::Is::Perhaps : Verdict::Is::Nothing;
        break;
    } while (FindNextFileW(h, &d));
    FindClose(h);
    return v;
}

}  // namespace

std::string own_name(const std::wstring& program) {
    DWORD unused = 0;
    const DWORD size = GetFileVersionInfoSizeW(program.c_str(), &unused);
    std::vector<char> all(size);
    struct Language { WORD language, page; }* spoken = nullptr;
    UINT n = 0;
    if (size && GetFileVersionInfoW(program.c_str(), 0, size, all.data()) && VerQueryValueW(all.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&spoken), &n) && n >= sizeof(Language))
        for (const wchar_t* what : {L"FileDescription", L"ProductName"}) {
            wchar_t key[80], *text = nullptr;
            swprintf_s(key, L"\\StringFileInfo\\%04x%04x\\%s", spoken->language, spoken->page, what);
            if (VerQueryValueW(all.data(), key, reinterpret_cast<void**>(&text), &n) && n > 1)
                if (const std::string name = narrow(text); name.find_first_not_of(' ') != std::string::npos) return name;
        }
    const std::wstring name = program.substr(program.find_last_of(L'\\') + 1);
    return narrow(name.substr(0, name.rfind(L'.')));
}

Verdict judge(const std::wstring& program) {
    const std::wstring low = lower(program);
    Verdict v;
    if (const size_t at = low.find(L"\\steamapps\\common\\"); at != std::wstring::npos) {
        v = by_steam(program, at);
    } else if (const size_t riot = low.find(L"\\riot games\\"); riot != std::wstring::npos) {
        const size_t from = riot + 12, end = program.find(L'\\', from);
        if (end != std::wstring::npos && low.compare(from, 11, L"riot client") != 0) v = {Verdict::Is::Game, narrow(program.substr(0, end)), narrow(program.substr(from, end - from))};
    } else {
        std::wstring dir = program;
        while (dir.find_last_of(L'\\') != std::wstring::npos) {                                      // from the folder of the program up to the drive
            dir.resize(dir.find_last_of(L'\\'));
            if (dir.find(L'\\') == std::wstring::npos) break;
            std::string name;
            bool game = true;
            if (there(dir + L"\\MicrosoftGame.config")) {
                const std::string t = read(dir + L"\\MicrosoftGame.config");
                const size_t a = t.find("DefaultDisplayName=\"");
                if (a != std::string::npos) name = t.substr(a + 20, t.find('"', a + 20) - a - 20);
                if (name.rfind("ms-resource", 0) == 0) name.clear();
            } else if (const std::wstring info = first_file(dir + L"\\goggame-*.info"); !info.empty()) {
                name = value_of(read(dir + L"\\" + info), "name");
            } else {
                game = there(dir + L"\\.egstore") || there(dir + L"\\__Installer\\installerdata.xml") || there(dir + L"\\uplay_install.manifest") || there(dir + L"\\uplay_install.state") ||
                       (there(dir + L"\\.build.info") && (there(dir + L"\\.product.db") || there(dir + L"\\.patch.result")));
            }
            if (!game) continue;
            v = {Verdict::Is::Game, narrow(dir), name};
            break;
        }
    }
    if (v.id.empty()) v.id = narrow(program);
    if (v.name.empty()) v.name = own_name(program);
    return v;
}

}  // namespace bfuzed::studio
