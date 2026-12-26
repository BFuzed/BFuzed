// What the server in front may ask of its engine besides the requests of programs: figures while somebody looks at them, settings that apply at once, the end of requests, an empty prompt cache. No other client
// reaches these routes.
#include "serve/api.hpp"
#include "serve/api_json.hpp"
#include "serve/reporter.hpp"

namespace bfuzed {
namespace {
// What can be different from one request to the next: a new option that counts at once stands here.
void take_live(ServerOptions& to, const ServerOptions& from) {
    to.default_sampling = from.default_sampling;
    to.makers = from.makers;
    to.client_sampling = from.client_sampling;
    to.system = from.system;
    to.seed_given = from.seed_given;
    if (from.seed_given) to.process_seed = from.process_seed;
    to.embd_pooling = from.embd_pooling;
    to.default_max_tokens = from.default_max_tokens;
    to.effort = from.effort;
    to.reasoning_budget_tokens = from.reasoning_budget_tokens;
    to.answer_room = from.answer_room;
}

}  // namespace

void ApiHandler::take(const ServerOptions& fresh) {
    {
        const std::lock_guard<std::mutex> lock(live_options_);
        take_live(opt_, fresh);
        opt_.model_id = fresh.model_id;
        opt_.queue_max = fresh.queue_max;
    }
    queue_.set_max(static_cast<size_t>(fresh.queue_max) + (opt_.behind_server ? static_cast<size_t>(opt_.slots) : 0));
}

ServerOptions ApiHandler::options_for(const HttpRequest& req) const {
    ServerOptions opt = options();
    const std::string sent = opt.behind_server && opt.reread ? req.header(kWordsHeader) : std::string();
    Json list;
    std::string err;
    if (sent.empty() || !json_parse(sent, list, err) || list.type != Json::Arr) return opt;
    std::vector<std::string> words;
    for (const Json& w : list.a) words.push_back(w.s);
    ServerOptions fresh;
    if (opt.reread(words, fresh, err)) take_live(opt, fresh);
    return opt;
}

bool ApiHandler::handle_inner(const HttpRequest& req, Conn& c) {
    const std::string& p = req.path;

    const bool look = p == "/v1/look", settings = p == "/v1/settings", cancel = p == "/v1/requests/cancel", clear = p == "/v1/prompt_cache/clear";
    if (req.method != "POST" || !(look || settings || cancel || clear)) return false;
    ApiError e;
    Json body;
    if (!json_parse(req.body.empty() ? "{}" : req.body, body, e.message) || body.type != Json::Obj) {
        e.message = "send a JSON object";
        send_error(c, req, e);
        return true;
    }
    if (look) {
        bool on = false;
        json_bool(body.get("on"), on);
        if (reporter_) reporter_->look(on);
        send_json(c, req, 200, "{}");
    } else if (settings) {
        std::vector<std::string> words;
        if (const Json* w = body.get("words"); w && w->type == Json::Arr)
            for (const Json& x : w->a) words.push_back(x.s);
        ServerOptions fresh;
        if (!opt_.reread || !opt_.reread(words, fresh, e.message)) {
            send_error(c, req, e);
            return true;
        }
        take(fresh);
        send_json(c, req, 200, "{\"status\":\"ok\"}");
    } else if (cancel) {
        const Json* id = body.get("id");
        double number = 0.0;
        bool all = false;
        json_bool(body.get("all"), all);
        if (all) {
            send_json(c, req, 200, "{\"status\":\"stopping\",\"requests\":" + std::to_string(book_.cancel_all()) + "}");
        } else if (json_number(id, number) ? book_.cancel(static_cast<uint64_t>(number)) : id && id->is_str() && book_.cancel(id->s)) {
            send_json(c, req, 200, "{\"status\":\"stopping\"}");
        } else {
            e.status = 404;
            e.code = "unknown_request";
            e.message = "There is no such request any more.";
            send_error(c, req, e);
        }
        queue_.wake();                                        // one that is queued ends at once
    } else {
        bool ram = false, drive = false;
        json_bool(body.get("ram"), ram);
        json_bool(body.get("drive"), drive);
        metrics_.let_go(2.0, [this] { queue_.wake(); });      // conversations that still hold a slot come into the prompt cache first
        uint64_t in_ram = 0, on_drive = 0;
        if (opt_.forget) opt_.forget(ram, drive, in_ram, on_drive);
        queue_.wake();                                        // and the server is told how the memory is now
        send_json(c, req, 200, "{\"ram\":" + std::to_string(in_ram) + ",\"drive\":" + std::to_string(on_drive) + "}");
    }
    return true;
}

}  // namespace bfuzed
