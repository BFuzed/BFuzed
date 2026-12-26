// POST /v1/answer_now: the client tells a request that is still thinking to close its thinking and answer.
#include "serve/api.hpp"
#include "serve/api_json.hpp"

namespace bfuzed {
namespace {
ApiError refusal(int status, const char* type, const char* code, const std::string& message) {
    ApiError e;
    e.status = status;
    e.type = type;
    e.code = code;
    e.message = message;
    return e;
}

// A field that may be absent or null, but must be a non-empty string when it is there.
bool text_field(const Json& body, const char* name, std::string& out, ApiError& err) {
    const Json* f = body.get(name);
    if (!json_present(f)) return true;
    if (!f->is_str() || f->s.empty()) {
        err = refusal(400, "invalid_request_error", "invalid_value", std::string("'") + name + "' must be a non-empty string");
        return false;
    }
    out = f->s;
    return true;
}

}  // namespace

void ApiHandler::handle_answer_now(const HttpRequest& req, Conn& c) {
    const std::string route = "/v1/answer_now";
    auto fail = [&](const ApiError& e) {
        send_error(c, req, e);
        metrics_.count_request(route, e.status);
    };
    Json body;
    body.type = Json::Obj;
    if (!req.body.empty()) {
        std::string why;
        if (!json_parse(req.body, body, why) || body.type != Json::Obj) {
            fail(refusal(400, "invalid_request_error", "invalid_json", "Request body must be a JSON object" + (why.empty() ? std::string() : ": " + why)));
            return;
        }
    }
    std::string request_id, session_id;
    ApiError bad;
    if (!text_field(body, "request_id", request_id, bad) || !text_field(body, "session_id", session_id, bad)) {
        fail(bad);
        return;
    }
    if (session_id.empty()) session_id = req.header("x-session-id");
    if (request_id.empty() && session_id.empty()) {
        fail(refusal(400, "invalid_request_error", "no_target",
                     "name the request: request_id (the X-Request-Id of its response, or the x-client-request-id it was sent with)"));
        return;
    }
    if (request_id.empty()) {
        fail(refusal(404, "not_found_error", "unknown_session", "this server keeps no sessions: name the request by its request_id (the X-Request-Id of its response)"));
        return;
    }
    const LiveRequests::Outcome o = live_.answer_now(request_id);
    if (o.status != 200) {
        ApiError e = refusal(o.status, o.status == 404 ? "not_found_error" : "invalid_request_error", o.code.c_str(), o.message);
        e.state = o.state;
        fail(e);
        return;
    }
    send_json(c, req, 200, "{\"object\":\"answer_now\",\"request_id\":" + json_quote(o.request_id) + ",\"state\":" + json_quote(o.state) + "}");
    metrics_.count_request(route, 200);
}

}  // namespace bfuzed
