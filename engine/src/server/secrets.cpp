#include "server/secrets.hpp"

#include <algorithm>
#include <stdexcept>

#include "platform/sha256.hpp"
#include "server/timers.hpp"

#ifdef _WIN32
#include "platform/os.hpp"
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <cerrno>
#include <sys/random.h>
#endif

namespace bfuzed::secrets {
namespace {
constexpr std::string_view kKeySigns = "23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
// Without vowels, so that no words come out, and of each pair that is mistaken for one another (8 B, 5 S, 2 Z, 6 G, V U, Q O 0, 1 I L) at most one: what somebody types for it is read as the one that is there.
constexpr std::string_view kTokenSigns = "2345679BCDFHJKMNPQRTVWXY";
constexpr size_t kTokenLength = 12, kShortest = 8, kLongest = 200;

constexpr int kFree = 5, kFreeOfAll = 50;                     // different wrong ones before the first pause; after it each one brings the next
constexpr int kRemembered = 10;                               // times as many wrong ones are known again
constexpr double kPause = 60.0, kLongestPause = 900.0, kForgotten = 3600.0;
constexpr size_t kMostAddresses = 1000;

void random_bytes(uint8_t* to, size_t n) {
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, to, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) throw std::runtime_error("the system gives no random numbers");
#else
    for (size_t at = 0; at < n;) {
        const ssize_t got = getrandom(to + at, n - at, 0);
        if (got > 0) at += static_cast<size_t>(got);
        else if (errno != EINTR) throw std::runtime_error("the system gives no random numbers");
    }
#endif
}

std::string draw(std::string_view signs, size_t n) {
    const unsigned fair = 256 - 256 % static_cast<unsigned>(signs.size());                              // above it some signs would come more often than others
    std::string s;
    while (s.size() < n) {
        uint8_t b[32];
        random_bytes(b, sizeof(b));
        for (const uint8_t x : b)
            if (x < fair && s.size() < n) s += signs[x % signs.size()];
    }
    return s;
}

std::string in_groups(const std::string& signs) { return signs.substr(0, 4) + "-" + signs.substr(4, 4) + "-" + signs.substr(8); }

// The signs of a token that somebody has typed: any case, any dashes and blanks, look-alikes for one another. Empty: it is none.
std::string token_signs(std::string_view s) {
    std::string t;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '-' || c == ' ' || c == '\t' || c == '_' || c == '.') continue;
        if (static_cast<unsigned char>(c) == 0xE2 && i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x80) { i += 2; continue; }        // the long dashes that phones make
        c = c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
        switch (c) {
            case '8': c = 'B'; break;
            case 'S': c = '5'; break;
            case 'Z': c = '2'; break;
            case 'G': c = '6'; break;
            case 'U': c = 'V'; break;
            case 'O': case '0': c = 'Q'; break;
            default: break;
        }
        if (kTokenSigns.find(c) == std::string_view::npos) return {};
        t += c;
    }
    return t.size() == kTokenLength ? t : std::string();
}

}  // namespace

std::string random_hex(size_t bytes) {
    std::vector<uint8_t> b(bytes);
    random_bytes(b.data(), b.size());
    std::string s;
    for (const uint8_t x : b) s += "0123456789abcdef"[x >> 4], s += "0123456789abcdef"[x & 15];
    return s;
}

std::string new_key() { return "sk-bf-" + draw(kKeySigns, 24); }
std::string new_token() { return in_groups(draw(kTokenSigns, kTokenLength)); }

bool made_here(std::string_view secret) {
    if (const std::string token = token_signs(secret); !token.empty() && in_groups(token) == secret) return true;
    return secret.size() == 30 && secret.substr(0, 6) == "sk-bf-" && secret.find_first_not_of(kKeySigns, 6) == std::string_view::npos;
}

bool usable(std::string_view own, std::string& err) {
    if (!std::all_of(own.begin(), own.end(), [](char c) { return c > ' ' && c < 0x7F; })) return err = "Only letters, digits and signs, without spaces and accents: programs cannot send others.", false;
    if (own.size() < kShortest) return err = "At least " + std::to_string(kShortest) + " letters, digits or signs.", false;
    if (own.size() > kLongest) return err = "At most " + std::to_string(kLongest) + " letters, digits or signs.", false;
    return true;
}

Digest digest(std::string_view text) {
    Digest d;
    platform::sha256_portable(text.data(), text.size(), d.data());
    return d;
}

std::string to_hex(const Digest& d) {
    std::string s;
    for (const uint8_t x : d) s += "0123456789abcdef"[x >> 4], s += "0123456789abcdef"[x & 15];
    return s;
}

bool same(const Digest& a, const Digest& b) {
    unsigned different = 0;
    for (size_t i = 0; i < a.size(); ++i) different |= static_cast<unsigned>(a[i] ^ b[i]);
    return different == 0;
}

std::string as_written(std::string_view given, std::string_view real) {
    if (const std::string mine = token_signs(real); !mine.empty() && in_groups(mine) == real)
        if (const std::string theirs = token_signs(given); !theirs.empty()) return in_groups(theirs);
    const size_t from = given.find_first_not_of(" \t\r\n"), to = given.find_last_not_of(" \t\r\n");        // what copying brings along
    return from == std::string_view::npos ? std::string() : std::string(given.substr(from, to - from + 1));
}

double Tries::wait(const std::string& who, const std::string& crowd, double now) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto left = [&](const std::string& name) {
        const auto at = all_.find(name);
        return at == all_.end() ? 0.0 : std::max(0.0, at->second.until - now);
    };
    const double his = left(who);
    return his > 0.0 || crowd.empty() || known_.count(who) ? his : left(crowd);
}

bool Tries::wrong(const std::string& who, const std::string& crowd, const Digest& given, double now) {
    const std::lock_guard<std::mutex> lock(mu_);
    const bool his = count(who, given, now, kFree);
    return (!crowd.empty() && !known_.count(who) && count(crowd, given, now, kFreeOfAll)) || his;
}

bool Tries::count(const std::string& who, const Digest& given, double now, int free) {
    if (all_.size() >= kMostAddresses && !all_.count(who)) {
        std::erase_if(all_, [&](const auto& a) { return now - a.second.last > rule_time(kForgotten); });
        if (all_.size() >= kMostAddresses) all_.erase(std::min_element(all_.begin(), all_.end(), [](const auto& a, const auto& b) { return a.second.last < b.second.last; }));
    }
    One& one = all_[who];
    if (now - one.last > rule_time(kForgotten)) one = One();
    one.last = now;
    if (std::find(one.given.begin(), one.given.end(), given) != one.given.end()) return false;
    if (one.given.size() >= static_cast<size_t>(free * kRemembered)) one.given.erase(one.given.begin());
    one.given.push_back(given);
    if (++one.count < free) return false;
    one.until = now + rule_time(std::min(kPause * static_cast<double>(1 << std::min(one.pauses, 10)), kLongestPause));
    ++one.pauses;
    return true;
}

void Tries::right(const std::string& who, double now) {
    known(who, now);
    const std::lock_guard<std::mutex> lock(mu_);
    all_.erase(who);
}

void Tries::known(const std::string& who, double now) {
    const std::lock_guard<std::mutex> lock(mu_);
    known_[who] = now;
    if (known_.size() > kMostAddresses) known_.erase(std::min_element(known_.begin(), known_.end(), [](const auto& a, const auto& b) { return a.second < b.second; }));
}

}  // namespace bfuzed::secrets
