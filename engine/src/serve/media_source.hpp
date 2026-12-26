#pragma once
// Where a chat request's images and videos may come from, and the bounded read of each one.
//
// A request from this machine may name any local path or URL. Any other request gets `data:` URLs plus the hosts and directories the
// operator allowed with --image-url-host / --image-dir; with nothing allowed it reads no file and fetches no URL. Which requests count
// as local is decided by media_origin() from the socket peer and the request headers.
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bfuzed {
enum class MediaKind { Image, Video };

// The operator's settings.
struct MediaPolicy {
    std::vector<std::pair<std::string, int>> url_hosts;   // (canonical lower-case host, port or 0 = the scheme's default)
    std::vector<std::string> dirs;                        // real (resolved) directories
    bool remote_only = false;                             // no request counts as local (--image-remote-only)
};

// --image-url-host HOST[:PORT] ([v6] in brackets, no wildcards). False with `err` for a bad entry.
bool policy_add_url_host(MediaPolicy& policy, const std::string& text, std::string& err);
// --image-dir DIR: must exist and be a directory; stored resolved (symlinks followed). False with `err` otherwise.
bool policy_add_dir(MediaPolicy& policy, const std::string& text, std::string& err);

// Where one request came from. `why` is "" when local, else peer | no-peer | forwarded | host | origin | remote-only.
struct MediaOrigin {
    bool local = false;
    std::string why;
    std::string peer;
};

// `peer` is the socket peer address text ("" = unknown); `headers` has lower-case names (HttpRequest::headers). Only a loopback peer
// can make a request local; headers can only make it remote: forwarding headers, a Host that is not a loopback name, any Origin or a
// Sec-Fetch-Site other than `none`.
MediaOrigin media_origin(const std::string& peer, const std::map<std::string, std::string>& headers, const MediaPolicy& policy);

struct MediaLimits {
    uint64_t max_bytes_image = 32ull << 20;
    uint64_t max_bytes_video = 1ull << 30;
    double read_seconds = 60.0;                           // one source's whole read, name lookup and connect included
};

// Reads one source (data: URL, http(s) URL, file: URL or path). True: `out` holds the bytes. False: `err_client` is the message for
// the client (HTTP 400 text) and `err_log` the line for the operator, which never holds a path or URL the client named for a remote
// client.
bool read_media_source(const std::string& source, MediaKind kind, const MediaPolicy& policy, const MediaOrigin& origin,
                       const MediaLimits& limits, std::vector<uint8_t>& out, std::string& err_client, std::string& err_log);

// Strict base64 (standard alphabet, padding required, nothing else allowed).
bool base64_decode(const std::string& text, std::vector<uint8_t>& out);

}  // namespace bfuzed
