#pragma once
// The program at the other end of a connection within this computer.
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
struct OtherEnd {
    uint32_t pid = 0;                                         // 0: not found
    std::string program;                                      // the name of its file: "chrome.exe"
    std::vector<std::string> one_of;                          // Linux: it belongs to an account of the system (root, www-data), and only root may see which program it is: all that run there now
};
// `address`, `port`: of the other end, as this side sees them; `our_port`: the one it was made to, 0: any of this process. Windows half a millisecond, Linux some.
OtherEnd other_end(const std::string& address, int port, int our_port);

}  // namespace bfuzed
