#pragma once
// --config FILE: options of the command line without their dashes, in one JSON file (// starts a comment), for a server that is set up by files:
//   { "port": 8816, "unload-after": "30m", "models": { "Qwen 4 35B": { "max-seq": 131072, "temp": 0.6 } } }
// What stands outside of "models" holds for the server and for every model that knows the option; what stands at a model holds for all of its levels. The command line wins over the file, the file over what was set
// in the interface. Relative paths begin at the folder of the file.
#include <map>
#include <string>
#include <vector>

#include "config/option_table.hpp"

namespace bfuzed::config {
struct ConfigFile {
    std::vector<std::string> shared;                          // as words of a command line
    std::map<Family, std::vector<std::string>> models;
};

// False with a sentence that names the file and the line that is wrong.
bool read_config_file(const std::string& path, ConfigFile& out, std::string& err);
// The same from the text of the file; `name` is what the sentence calls it, `base_dir` the folder of its relative paths.
bool parse_config_text(const std::string& text, const std::string& base_dir, const std::string& name, ConfigFile& out, std::string& err);

}  // namespace bfuzed::config
