#pragma once
// Where everything lies. The program has one folder, and in it there are two kinds of things:
//   BFuzed/
//     bfuzed, README.txt, LICENSE.txt
//     Models/                      the user's: a folder for each model
//     UserData/                    the user's: settings, presets, statistics, logs, what is kept for later
//     Program/<version>/           the program's own, replaced as a whole by an update: web/ data/ docs/ engine/
// An update touches neither Models nor UserData, and no path in there names the folder itself: so it can be moved, copied and renamed.
//
// All paths are UTF-8 with the separators of the system. Everything is found out once, when it is first asked for, and stays: main() asks before an update can move a file.
#include <string>
#include <string_view>
#include <vector>

namespace bfuzed::folders {
inline constexpr const char *kProgram = "Program", *kModels = "Models", *kUserData = "UserData";

// ---- the program ----

std::string root();                                           // BFuzed/, for the engine, too, which lies deeper
std::string top_program();                                    // the file that is started when the server is to begin anew: BFuzed/bfuzed, whichever version lies there now; or this program when it was built from the source
// "web", "data/generation_config.json", "docs": in Program/<version>/. A program that was built from the source finds them in the source tree. A part that is missing: where it should be.
std::string part(std::string_view name);
std::string engine_program();                                 // Program/<version>/engine/bfuzed-engine, or beside this program when it was built from the source
std::string missing_part(const std::string& path);            // the sentence for the user

// ---- the user ----

// The folder that holds Models/ and UserData/. It is the first of these that is possible:
//   1. what was asked for: --home, or the environment variable BFUZED_HOME
//   2. root(), unless it belongs to the system (C:\Program Files, /usr, /opt ...: there it would depend on who starts the program whether it may write) or can not be written
//   3. a folder of the user's own: %LOCALAPPDATA%\BFuzed, $XDG_DATA_HOME/bfuzed (~/.local/share/bfuzed)
std::string home();
enum class HomeIs { Beside, Asked, OwnSystem, OwnNoRight };   // beside the program; as asked for; in the user's own folder, because the program lies in one of the system's, or in one that can not be written
HomeIs home_is();
// main() chooses it, before anything else asks. `asked`: --home, or empty. False with `err`: the folder that was asked for can not be made or written.
bool choose_home(const std::string& asked, std::string& err);

std::string user_data(std::string_view name);                 // "settings.json", "logs", "cache/prompts": home()/UserData/<name>. UserData/ is there, folders in it are made by whoever writes there
std::vector<std::string> model_folders();                     // where models are looked for without being told: home()/Models, and root()/Models when that is another one and there

// A path as it is saved, and back. What lies below home() is saved without it ("Models/x/y.bfuzed", always with '/'), so that it is found again when the folder has moved.
std::string to_saved(const std::string& path);
std::string from_saved(const std::string& saved);

}  // namespace bfuzed::folders
