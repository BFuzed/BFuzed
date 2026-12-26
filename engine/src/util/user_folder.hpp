#pragma once
// Where the program puts files of its own when it may not write beside itself.
#include <string>

namespace bfuzed {
enum class UserFolder { Settings, State };
// %APPDATA%\BFuzed and %LOCALAPPDATA%\BFuzed; elsewhere $XDG_CONFIG_HOME/bfuzed (~/.config/bfuzed) and $XDG_STATE_HOME/bfuzed (~/.local/state/bfuzed). It need not exist.
std::string user_folder(UserFolder f);

}  // namespace bfuzed
