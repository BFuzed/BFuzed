#pragma once
// The memory limit of the control group (container, systemd slice) a Linux process runs in. /proc/meminfo shows the whole machine also inside a
// container, but the kernel ends the process when its group reaches the group's limit. Plain file reading, so that it is tested with a made-up tree.
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
// One group with a limit: its folder and which version of control groups it is.
struct GroupLevel {
    std::string dir;
    bool v2 = true;
};

struct GroupMemory {
    uint64_t limit = UINT64_MAX;   // the smallest limit of the process's group and the groups around it; UINT64_MAX: none
    uint64_t room = UINT64_MAX;    // what may still be taken: the smallest of (limit - use), files the kernel can drop from its cache not counted as use
};

// The groups with a memory limit that hold this process: `fs_root` is where control groups are mounted (/sys/fs/cgroup), `self` the text of
// /proc/self/cgroup. Inside a container the mount shows the container's own group at its root, whatever the path in `self` says.
std::vector<GroupLevel> limited_groups(const std::string& fs_root, const std::string& self);

GroupMemory group_memory(const std::vector<GroupLevel>& levels);

}  // namespace bfuzed
