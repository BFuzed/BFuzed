#pragma once
// The product identity: the one place that names the program and gives its version.
//
// The version comes from CMake (project(... VERSION ...) defines BFUZED_VERSION); a build without one reports "dev".
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>

#include "bfuzed_format.hpp"

namespace bfuzed {
inline constexpr const char* kProductName = "BFuzed";
inline constexpr const char* kModelAlias = "Qwen 4 35B";   // a model as the API names it unless --alias or a configuration says otherwise
inline constexpr const char* kMuseModelAlias = "Muse Glimmer 1.5 30B";

#ifdef BFUZED_VERSION
inline constexpr const char* kProductVersion = BFUZED_VERSION;
#else
inline constexpr const char* kProductVersion = "dev";
#endif

// What the engine keeps on the drive for later (the prompt cache) carries this number, and an engine with another one leaves it alone. Raised when the form of what is kept changes, or when the engine computes a
// conversation differently (other bits); not with every version, so that an update does not cost the user the conversations that are kept.
inline constexpr uint32_t kStateRevision = 1;

// The product name in lower case: file names, the executable name, the API "owned_by" and the id prefixes.
inline std::string product_slug() {
    std::string s = kProductName;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// The product name with the level of a model file (BFuzedHeader::level): "BFuzed16" for the lossless level, "BFuzed8.88" for a level of
// 8.88 average bits per weight.
inline std::string level_name(uint32_t level) {
    std::string s = kProductName;
    if (level == kLevelLossless) return s + "16";
    char b[24];
    std::snprintf(b, sizeof(b), "%u.%02u", static_cast<unsigned>(level / 100u), static_cast<unsigned>(level % 100u));
    return s + b;
}

// The model id the server reports in /v1/models and in every completion, by the architecture the model file names.
inline std::string api_model_id(uint32_t arch = kArchQwen4Moe35b) { return arch == kArchMuseGlimmer30b ? kMuseModelAlias : kModelAlias; }

}  // namespace bfuzed
