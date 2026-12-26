#pragma once
// Packs a text that is kept or sent somewhere (gzip, RFC 1952; DEFLATE, RFC 1951): a window of 32 KB, and for every stretch the shortest of the three ways that the format knows. Written from the public
// standards.
#include <string>
#include <string_view>

namespace bfuzed {
// One complete member, as every unpacker takes it. The same text always gives the same bytes: no time, no name and no system stand in its head.
std::string gzip(std::string_view text);

}  // namespace bfuzed
