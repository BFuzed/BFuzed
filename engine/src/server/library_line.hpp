#pragma once
// The command line and the library. What the command line says about files is taken out of it before its other words go on to an engine; and a reply or a chat in the terminal, which has no server, gets the files
// of its model from here: what the user chose in the interface holds in the terminal, too.
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "server/library.hpp"

namespace bfuzed {
struct NamedFiles {                                           // what a command line says about files
    std::string models_folder;                                // --models-dir
    std::string model;                                        // --model: the whole path of a file, or a name ("6.59", "Qwen 4 35B BFuzed6.59")
    std::map<std::string, std::string> given;                 // the files among them: LibraryOptions::given
};

std::shared_ptr<const Catalog> packaged_catalog();            // the one that came with the program: with it every model is known although nobody has asked the internet yet
LibraryOptions own_library(const NamedFiles& named, std::shared_ptr<const Catalog> catalog);         // of this installation: its folders, the user's places

// Takes --models-dir, --model, --ple, --tokenizer and --model-draft with their paths out of `words`. Relative ones count from the folder in which the program was started. False: a file is not there, or it is something
// else than the option says. A drive that is not connected is no reason: the file is used as soon as it is there.
bool take_files(std::vector<std::string>& words, const std::shared_ptr<const Catalog>& catalog, NamedFiles& out, std::string& err);

// Puts the paths of all files of the level that `words` name into them, in front. No level named: the only one there is. False: it cannot be started, or nobody knows which one is meant.
bool put_files(std::vector<std::string>& words, std::string& err, int* code = nullptr);

}  // namespace bfuzed
