#include "server/routes.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <limits>

#include "serve/api.hpp"
#include "serve/api_json.hpp"
#include "serve/doc_text.hpp"
#include "serve/http_headers.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMost = 64u << 20;                   // a backup with the statistics of years is the largest

const char* type_of(int status) { return status >= 500 ? "server_error" : status == 401 ? "authentication_error" : status == 403 ? "forbidden" : status == 429 ? "rate_limit_error" : "invalid_request_error"; }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool sends_json(const HttpRequest& req) {
    const std::string type = lower(req.header("content-type"));
    const size_t end = std::min(type.find(';'), type.size()), last = type.find_last_not_of(' ', end ? end - 1 : 0);
    return last != std::string::npos && type.substr(0, last + 1) == "application/json";
}

}  // namespace

std::string decoded(std::string_view s) {
    const auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && digit(s[i + 1]) >= 0 && digit(s[i + 2]) >= 0) out += static_cast<char>(digit(s[i + 1]) * 16 + digit(s[i + 2])), i += 2;
        else out += s[i] == '+' ? ' ' : s[i];
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// One request
// ---------------------------------------------------------------------------------------------------------------------

std::string Asked::param(std::string_view name) const {
    const std::string_view q = req.query;
    for (size_t at = 0; at < q.size();) {
        const size_t end = std::min(q.find('&', at), q.size());
        const std::string_view pair = q.substr(at, end - at);
        const size_t eq = std::min(pair.find('='), pair.size());
        if (decoded(pair.substr(0, eq)) == name) return eq < pair.size() ? decoded(pair.substr(eq + 1)) : std::string();
        at = end + 1;
    }
    return {};
}

std::string Asked::text(const char* name) const {
    const Json* j = body.get(name);
    return j && j->is_str() ? j->s : std::string();
}

bool Asked::flag(const char* name, bool otherwise) const {
    json_bool(body.get(name), otherwise);
    return otherwise;
}

std::optional<double> Asked::number(const char* name) const {
    double v = 0.0;
    return json_number(body.get(name), v) ? std::optional(v) : std::nullopt;
}

std::vector<std::string> Asked::list(const char* name) const {
    const Json* j = body.get(name);
    if (!j) return {};
    if (j->is_str()) return {j->s};
    std::vector<std::string> v;
    for (const Json& x : j->a)
        if (x.is_str()) v.push_back(x.s);
    return v;
}

void Asked::reply(const std::string& json, int status, const std::string& headers) {
    answered = true;
    std::string out = json_response(status, json, cors, "Cache-Control: no-store\r\n" + headers);
    if (req.method == "HEAD") out.resize(out.find("\r\n\r\n") + 4);
    conn.send(out);
}

void Asked::refuse(int status, const std::string& code, const std::string& message, const std::string& param, const JsonObject& more, int retry_after) {
    std::string headers = status == 401 ? "WWW-Authenticate: Bearer\r\n" : "";
    if (retry_after > 0 || status == 503) headers += "Retry-After: " + std::to_string(retry_after > 0 ? retry_after : 5) + "\r\n";
    if (path.compare(0, 12, "/v1/messages") == 0) return reply(messages_error_json(status, message), status, headers);     // this API has a form of its own, and its programs read no other
    JsonObject o;
    o("error", JsonObject()("message", message)("type", type_of(status))("param", text_or_null(param))("code", text_or_null(code))).members(more);
    reply(o.str(), status, headers);
}

void Asked::send(int status, const std::string& type, std::string_view content, const std::string& headers) {
    answered = true;
    std::string out = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) + "\r\n";
    if (status != 304) out += "Content-Type: " + type + "\r\nContent-Length: " + std::to_string(content.size()) + "\r\n";
    out += headers + cors + "Connection: close\r\n\r\n";
    if (req.method != "HEAD") out += content;
    conn.send(out);
}

// ---------------------------------------------------------------------------------------------------------------------
// All of them
// ---------------------------------------------------------------------------------------------------------------------

void Routes::add(std::vector<Route> routes) {
    for (Route& r : routes) {
        const bool below = !r.path.empty() && r.path.back() == '*';
        const std::string path = below ? r.path.substr(0, r.path.size() - 1) : r.path;
        (below ? below_ : exact_)[path].push_back(std::move(r));
    }
}

const Route* Routes::find(const std::string& method, const std::string& path, std::string& rest, std::string& allowed) const {
    const auto of = [&](const std::vector<Route>& list) -> const Route* {
        for (const Route& r : list) {
            if (r.method == method || (method == "HEAD" && r.method == "GET")) return &r;
            if (allowed.find(r.method) == std::string::npos) allowed += (allowed.empty() ? "" : ", ") + r.method;
        }
        return nullptr;
    };
    if (const auto at = exact_.find(path); at != exact_.end())
        if (const Route* r = of(at->second)) return r;
    for (size_t cut = path.rfind('/'); cut != std::string::npos; cut = cut ? path.rfind('/', cut - 1) : std::string::npos)      // the longest one that fits
        if (const auto at = below_.find(path.substr(0, cut + 1)); at != below_.end() && path.size() > cut + 1)
            if (const Route* r = of(at->second)) return rest = percent_decode_path(path.substr(cut + 1)), r;
    return nullptr;
}

const Route* Routes::route_of(const HttpRequest& req, std::string& path, std::string& rest, std::string& allowed) const {
    path = req.path;
    if (path.compare(0, 7, "/v1/v1/") == 0) path.erase(0, 3);                                              // some clients put their /v1 behind an address that ends with it
    std::string method = req.method;
    if (method == "OPTIONS") method = lower(req.header("access-control-request-method")).empty() ? "GET" : req.header("access-control-request-method");
    const Route* route = find(method, path, rest, allowed);
    if (!route && allowed.empty() && path.compare(0, 4, "/v1/") != 0 && path != "/") {                     // and some leave it out: programs may, in what is for them
        const Route* named = find(method, "/v1" + path, rest, allowed);
        if (named && named->right <= Right::Use) route = named, path = "/v1" + path;
        else if (!named || named->right > Right::Use) allowed.clear();
    }
    return route;
}

size_t Routes::most_body(const HttpRequest& head) {
    std::string path, rest, allowed;
    const Route* const route = route_of(head, path, rest, allowed);
    if (!route) return otherwise ? kMost : 0;
    if (route->right == Right::Open) return 1;                // anybody may ask, and nobody has more to say there than what is read of everybody
    const Caller who = gate_.who(head, route->right);
    return gate_.check(head, who, route->right) ? 0 : route->raw ? std::numeric_limits<size_t>::max() : kMost;
}

void Routes::handle(const HttpRequest& req, Conn& conn) {
    std::string path, rest, allowed;
    const Route* const route = route_of(req, path, rest, allowed);
    const Right right = route ? route->right : Right::See;
    const Caller who = gate_.who(req, right);
    Asked a{req, conn, who, path, rest, gate_.cors(req, who, right), {}};
    a.body.type = Json::Obj;
    if (req.method == "OPTIONS") {                            // a browser asks whether a page may ask
        conn.send("HTTP/1.1 204 No Content\r\n" + a.cors + "Connection: close\r\n\r\n");
        return;
    }
    try {
        // Names come out of these: what is no text can be neither shown nor kept, and Windows makes no path of it. (What programs send to a model is the engine's to read.)
        if (!doctext::valid_utf8(decoded(req.target)) || (route && !route->raw && !doctext::valid_utf8(req.body))) return a.refuse(400, "not_utf8", "A text in this request is not UTF-8.");
        if (!route && allowed.empty() && !who.uses && !who.manages) {                                      // what there is and what not is nobody's business who may not come in
            if (const Denied no = gate_.check(req, who, Right::Use)) return a.refuse(no.status, no.code, no.message, {}, {}, no.retry_after);
        }
        if (!route) {
            if (otherwise && who.manages && otherwise(a)) return;
            if (allowed.empty()) return a.refuse(404, "not_here", path == "/" ? "The interface is turned off (--ui off). The API is at /v1." : "There is no '" + path + "' here.");
            return a.reply(JsonObject()("error", JsonObject()("message", "'" + path + "' takes " + allowed + ".")("type", "invalid_request_error")("param", nullptr)("code", "wrong_method")).str(), 405,
                           "Allow: " + allowed + "\r\n");
        }
        if (const Denied no = gate_.check(req, who, right)) {
            if (turned_away) turned_away(req, who, no);
            return a.refuse(no.status, no.code, no.message, {}, {}, no.retry_after);
        }
        if (req.unread) return a.refuse(503, "try_again", "This was changed just now. Send it again.");      // he would have been turned away a moment ago
        if (req.too_long) {
            Denied no;
            const auto mb = [](uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MB"; };
            no.status = 413, no.code = "request_too_large", no.reason = "too_large", no.message = mb(req.too_long) + ", the limit is " + mb(req.most) + ".";
            if (turned_away && route->raw) turned_away(req, who, no);
            return a.refuse(no.status, no.code, no.message);
        }
        if (req.method == "POST" && !route->raw) {
            if (!sends_json(req)) return a.refuse(415, "not_json", "Send Content-Type: application/json.");

            std::string err;
            if (req.body.find_first_not_of(" \t\r\n") != std::string::npos && (!json_parse(req.body, a.body, err) || a.body.type != Json::Obj)) return a.refuse(400, "not_json", "Send a JSON object.");
            if (a.body.type != Json::Obj) a.body = Json(), a.body.type = Json::Obj;
        }
        route->f(a);
        if (!a.answered) a.reply("{}");
    } catch (const std::exception& e) {
        const std::string what = route ? route->method + " " + route->path : "A request";                      // (as the list has it: what stands behind it may be a name that the user has given)
        std::string error;
        {
            const console::Together with_its_file;
            console::problem("%s failed: %s\n", console::ours(what), console::reason(e.what()));
            if (fault) error = fault("Something went wrong inside the server, at " + (route ? route->path.substr(route->path.rfind("/v1/", 0) == 0 ? 4 : 1) : std::string("an unknown place")) + ": " + e.what());
        }
        if (!a.answered) a.refuse(500, "internal", "Something went wrong inside the server; the log says more.", {}, error.empty() ? JsonObject() : JsonObject()("fault", error));
    }
}

}  // namespace bfuzed
