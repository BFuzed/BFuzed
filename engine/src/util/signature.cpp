#include "util/signature.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>

#include "third_party/monocypher/monocypher-ed25519.h"

namespace bfuzed {
namespace {
using Key = std::array<uint8_t, 32>;

constexpr std::string_view kHead = "{\"signed\":\n", kBeforeKey = "\n,\"key\":\"", kBeforeSignature = "\",\"signature\":\"", kTail = "\"}";
constexpr size_t kKeyDigits = 16, kSignatureDigits = 128;

// The public halves of the project's keys, the one in daily use first, then the spare one.
constexpr std::string_view kKeys[] = {
    "466920becd683614a0fae3369cf1ec452951dd4aa9f3f569385a81272921c982",
    "ec48686b0dd6a9b5318a516a0bc02600554ca376d3e0da70105513a8b6c91704",
};

int digit(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; }

template <size_t N>
bool from_digits(std::string_view s, std::array<uint8_t, N>& out) {
    if (s.size() != 2 * N) return false;
    for (size_t i = 0; i < N; ++i) {
        const int a = digit(s[2 * i]), b = digit(s[2 * i + 1]);
        if (a < 0 || b < 0) return false;
        out[i] = static_cast<uint8_t>(a * 16 + b);
    }
    return true;
}

std::vector<std::string> keys() {
    std::vector<std::string> all(std::begin(kKeys), std::end(kKeys));
    return all;
}

std::optional<size_t> rank(const std::vector<std::string>& all, std::string_view id) {
    for (size_t i = 0; i < all.size(); ++i)
        if (id.size() == kKeyDigits && all[i].compare(0, kKeyDigits, id) == 0) return i;
    return std::nullopt;
}

}  // namespace

Signature read_signed(std::string_view file, std::string_view what, const std::vector<std::string>& withdrawn, SignedText& out) {
    out = {};
    if (!file.empty() && file.back() == '\n') file.remove_suffix(1);
    constexpr size_t kEnd = kBeforeKey.size() + kKeyDigits + kBeforeSignature.size() + kSignatureDigits + kTail.size();
    if (file.size() < kHead.size() + kEnd || file.substr(0, kHead.size()) != kHead) return Signature::None;
    const std::string_view text = file.substr(kHead.size(), file.size() - kHead.size() - kEnd);
    std::string_view end = file.substr(file.size() - kEnd);
    const auto take = [&end](size_t n) { const std::string_view s = end.substr(0, n); end.remove_prefix(n); return s; };
    if (take(kBeforeKey.size()) != kBeforeKey) return Signature::None;
    const std::string id(take(kKeyDigits));
    if (take(kBeforeSignature.size()) != kBeforeSignature) return Signature::None;
    std::array<uint8_t, 64> signature;
    if (!from_digits(take(kSignatureDigits), signature) || end != kTail) return Signature::None;

    const std::vector<std::string> all = keys();
    const std::optional<size_t> r = rank(all, id);
    Key key;
    if (!r || !from_digits(all[*r], key)) return Signature::UnknownKey;
    if (std::find(withdrawn.begin(), withdrawn.end(), id) != withdrawn.end()) return Signature::Withdrawn;
    std::string message = "BFuzed ";
    message.append(what).append("\n").append(text);
    if (crypto_ed25519_check(signature.data(), key.data(), reinterpret_cast<const uint8_t*>(message.data()), message.size()) != 0) return Signature::Wrong;
    out.text = text;
    out.key = id;
    return Signature::Good;
}

const char* words(Signature s) {
    switch (s) {
        case Signature::Good: return "";
        case Signature::None: return "what came back is not signed by BFuzed. A network that asks for a login first can be the reason.";
        case Signature::UnknownKey: return "it is signed with a newer key than this version knows. Get the new version from the project's page.";
        case Signature::Withdrawn: return "it is signed with a key that is no longer valid.";
        case Signature::Wrong: return "its signature is wrong: it was changed or damaged on the way.";
    }
    return "";
}

bool may_withdraw(std::string_view by, std::string_view key) {
    const std::vector<std::string> all = keys();
    const std::optional<size_t> a = rank(all, by), b = rank(all, key);
    return a && b && *a > *b;
}

}  // namespace bfuzed
