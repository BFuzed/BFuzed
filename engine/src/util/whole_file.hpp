#pragma once
// Small files that hold what the user has set up. Each is written beside the old one, brought to the drive, and takes its place in one step: whatever happens meanwhile, a power cut included, there is the old
// one or the new one, never half of one. The one before stays as <name>.old.
#include <string>
#include <string_view>

#include "chat_format.hpp"

namespace bfuzed {
// `secret`: nobody else on this computer may read it. The folder is made when it is not there. False with `err`, a sentence for the user; the old file is as it was.
bool write_whole(const std::string& path, std::string_view text, std::string& err, bool secret = false);

enum class FileRead { Yes, NotThere, Failed };
FileRead read_whole(const std::string& path, std::string& text, std::string& err);

// The JSON object in such a file. When it cannot be read it is put aside as <name>.bad and the one before is taken; `note` then says it to the user. Null: there is neither.
Json read_own_json(const std::string& path, std::string& note);

}  // namespace bfuzed
