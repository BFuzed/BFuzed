#pragma once
// Files with something secret in them.
#include <string>

namespace bfuzed {
// Only who has signed in at this computer may read the file: nobody by the network, although the folder may be shared, and no service. Not "this one user": a folder on a drive that is carried from one computer
// to another would be locked there, because nobody has the same number twice. Linux: the user alone (0600). False: the drive knows no such rights.
bool keep_private(const std::string& path);

}  // namespace bfuzed
