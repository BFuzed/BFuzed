#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "config/option_table.hpp"
#include "server/access.hpp"
#include "server/secrets.hpp"

namespace bfuzed {
namespace {
bool first_line(const std::string& flag, const std::string& path, std::string& line, std::string& err) {
    std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())));
    if (!f || !std::getline(f, line)) return err = flag + ": cannot read '" + path + "'", false;
    line.erase(line.find_last_not_of(" \t\r\n") + 1);
    if (line.empty()) return err = flag + ": the first line of '" + path + "' is empty", false;
    return true;
}

}  // namespace

bool access_from_words(const std::vector<std::string>& words, AccessOptions& out, std::string& err) {
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& flag = words[i];
        if (flag == "--image-remote-only") out.behind_proxy = true;
        const config::Option* const o = config::option_named(flag);
        if (!o || !o->arg || i + 1 == words.size() || (o->arg[0] == '[' && config::option_named(words[i + 1]))) continue;
        const std::string& value = words[++i];                // it is no option, whatever it looks like
        if (flag == "--host") {
            out.host = value;
        } else if (flag == "--admin-token" || flag == "--admin-token-file") {                              // the one that comes later counts
            out.token = value;
            if (flag == "--admin-token-file" && !first_line(flag, value, out.token, err)) return false;
            if (std::string why; !secrets::usable(out.token, why)) return err = flag + ": " + why, false;  // (the token itself is not repeated on the screen)
        } else if (flag == "--api-key-local") {
            out.ask_local = value == "on";
        } else if (flag == "--manage") {
            out.manage = value == "open" ? ManageOthers::Open : value == "token" ? ManageOthers::Token : ManageOthers::Off;
        } else if (std::string_view(o->key) == "cors-origin") {                                           // one, or several with commas
            for (size_t at = 0; at < value.size();) {
                const size_t end = std::min(value.find(',', at), value.size()), from = std::min(value.find_first_not_of(" \t", at), end), to = value.find_last_not_of(" \t", end - (end > from));
                if (from < end) out.websites.push_back(value.substr(from, to + 1 - from));
                at = end + 1;
            }
        }
    }
    return true;
}

}  // namespace bfuzed
