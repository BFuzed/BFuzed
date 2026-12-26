#pragma once
// The header lines of an HTTP/1.1 request (RFC 9110 / 9112), as the server reads them.
#include <map>
#include <string>

namespace bfuzed {
// `block` = the header lines after the request line, separated by CRLF, without the final empty line. Fills `out` (lower-case names).
//   - a repeated header is combined into one list value "a, b" (RFC 9110 5.3), except:
//   - Host and Origin may appear once: a repeat is refused (a request that names two hosts or origins means different things to different parties);
//   - Content-Length may repeat only with the same value (kept once), otherwise it is refused.
// A line without a colon, a line that starts with white space (an obsolete line fold) and a name with white space or a control character in it
// are refused. Returns 0, or 400 with `why`.
int parse_header_block(const std::string& block, std::map<std::string, std::string>& out, std::string& why);

// Percent-decodes one URL path segment (RFC 3986 2.1: "%20" -> ' '), as clients send a model id with spaces in GET /v1/models/{id}. A '+'
// stays a '+' (it is a space only in a form-encoded query); a '%' not followed by two hex digits is kept as it is.
std::string percent_decode_path(const std::string& s);

}  // namespace bfuzed
