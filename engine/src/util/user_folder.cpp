#include "util/user_folder.hpp"

#include <cstdlib>
#include <filesystem>

#include "product.hpp"

namespace bfuzed {
namespace fs = std::filesystem;

std::string user_folder(UserFolder f) {
    const auto env = [](const char* name) {
#ifdef _MSC_VER
        char* v = nullptr;
        size_t n = 0;
        const std::string s = _dupenv_s(&v, &n, name) == 0 && v ? v : "";
        std::free(v);
        return s;
#else
        const char* v = std::getenv(name);
        return std::string(v ? v : "");
#endif
    };
#ifdef _WIN32
    const std::string base = env(f == UserFolder::Settings ? "APPDATA" : "LOCALAPPDATA");
    return (fs::path(base.empty() ? "." : base) / kProductName).string();
#else
    const std::string base = env(f == UserFolder::Settings ? "XDG_CONFIG_HOME" : "XDG_STATE_HOME");
    if (!base.empty()) return (fs::path(base) / product_slug()).string();
    const std::string home = env("HOME");
    return (fs::path(home.empty() ? "." : home) / (f == UserFolder::Settings ? ".config" : ".local/state") / product_slug()).string();
#endif
}

}  // namespace bfuzed
