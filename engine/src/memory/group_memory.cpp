// Memory limit of the process's control group (group_memory.hpp).
#include "memory/group_memory.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace bfuzed {
namespace {
// The number in a file of one value; UINT64_MAX when the file is missing or says "max".
uint64_t file_number(const std::string& path) {
    std::ifstream f(path);
    std::string word;
    if (!(f >> word) || word.empty() || word.find_first_not_of("0123456789") != std::string::npos) return UINT64_MAX;
    try {
        return std::stoull(word);
    } catch (...) {
        return UINT64_MAX;
    }
}

// The sum of the named lines of a memory.stat file ("name value").
uint64_t stat_sum(const std::string& path, const std::vector<std::string>& names) {
    std::ifstream f(path);
    std::string name;
    uint64_t v = 0, sum = 0;
    while (f >> name >> v)
        if (std::find(names.begin(), names.end(), name) != names.end()) sum += v;
    return sum;
}

// The first version writes "no limit" as the largest multiple of a page: nothing a machine has.
bool is_limit(uint64_t v) { return v < (1ull << 60); }

uint64_t limit_of(const GroupLevel& g) { return file_number(g.dir + (g.v2 ? "/memory.max" : "/memory.limit_in_bytes")); }

}  // namespace

std::vector<GroupLevel> limited_groups(const std::string& fs_root, const std::string& self) {
    std::vector<GroupLevel> out;
    auto add = [&](const std::string& root, std::string path, bool v2) {   // the group at `path` and every group around it, up to the mount's root
        for (;;) {
            while (!path.empty() && path.back() == '/') path.pop_back();
            const GroupLevel g{root + path, v2};
            if (is_limit(limit_of(g))) out.push_back(g);
            if (path.empty()) return;
            const size_t cut = path.rfind('/');
            path.resize(cut == std::string::npos ? 0 : cut);
        }
    };
    bool any = false;
    std::istringstream lines(self);
    for (std::string line; std::getline(lines, line);) {   // "0::<path>" (version 2), "<n>:<controllers>:<path>" (version 1)
        const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string controllers = "," + line.substr(a + 1, b - a - 1) + ",", path = line.substr(b + 1);
        if (controllers == ",,") add(fs_root, path, true);
        else if (controllers.find(",memory,") != std::string::npos) add(fs_root + "/memory", path, false);
        else continue;
        any = true;
    }
    if (!any) {
        add(fs_root, "", true);
        add(fs_root + "/memory", "", false);
    }
    return out;
}

GroupMemory group_memory(const std::vector<GroupLevel>& levels) {
    GroupMemory m;
    for (const GroupLevel& g : levels) {
        const uint64_t limit = limit_of(g);
        const uint64_t use = file_number(g.dir + (g.v2 ? "/memory.current" : "/memory.usage_in_bytes"));
        if (!is_limit(limit) || use == UINT64_MAX) continue;
        const uint64_t files = g.v2 ? stat_sum(g.dir + "/memory.stat", {"active_file", "inactive_file", "slab_reclaimable"})
                                    : stat_sum(g.dir + "/memory.stat", {"total_active_file", "total_inactive_file"});
        const uint64_t held = use > files ? use - files : 0;
        m.limit = std::min(m.limit, limit);
        m.room = std::min(m.room, limit > held ? limit - held : 0);
    }
    return m;
}

}  // namespace bfuzed
