// POST /v1/embeddings: the final hidden state of each input (prefill only), pooled and L2-normalised by the engine.
#include <chrono>
#include <cstring>

#include "serve/api.hpp"
#include "serve/api_json.hpp"
#include "serve/base64.hpp"

namespace bfuzed {
namespace {
constexpr size_t kMaxInputs = 2048;

ApiError bad(const std::string& msg, const std::string& param = {}, const std::string& code = {}) {
    ApiError e;
    e.message = msg;
    e.param = param;
    e.code = code;
    return e;
}

}  // namespace

void ApiHandler::handle_embeddings(const HttpRequest& req, Conn& c) {
    const std::string route = "/v1/embeddings";
    const uint64_t came = book_.calls();
    const ServerOptions opt = options();
    RequestBook::Arrival about;
    about.number = number_of(req);
    about.api = "embeddings";
    auto fail = [&](const ApiError& e, const std::string& extra = {}) {
        send_error(c, req, e, extra);
        metrics_.count_request(route, e.status);
        book_.refused(about, "refused", e.code, e.message, e.status);
    };
    if (req.body.size() > opt.max_body) { fail(bad("Request body too large.", {}, "request_too_large")); return; }
    Json j;
    std::string perr;
    if (!json_parse(req.body, j, perr) || j.type != Json::Obj) {
        fail(bad("Request body must be a JSON object" + (perr.empty() ? std::string() : ": " + perr)));
        return;
    }
    if (json_present(j.get("dimensions"))) { fail(bad("dimensions is not supported: the embedding has the model's hidden size", "dimensions", "unsupported_parameter")); return; }
    bool base64 = false;
    if (const Json* ef = j.get("encoding_format"); json_present(ef)) {
        if (!ef->is_str() || (ef->s != "float" && ef->s != "base64")) { fail(bad("'encoding_format' must be 'float' or 'base64'", "encoding_format")); return; }
        base64 = ef->s == "base64";
    }
    const Json* input = j.get("input");
    if (!json_present(input)) { fail(bad("'input' is required", "input")); return; }

    auto ids_of = [&](const Json& arr, std::vector<int32_t>& out) {
        out.clear();
        for (const Json& x : arr.a) {
            double v;
            if (!json_number(&x, v) || v < 0 || v >= lang_.vocab_size() || v != static_cast<double>(static_cast<int64_t>(v))) return false;
            out.push_back(static_cast<int32_t>(v));
        }
        return true;
    };
    auto work = std::make_unique<EmbedWork>();
    work->pooling = opt.embd_pooling;
    auto add_text = [&](const std::string& s) {
        if (s.empty()) return false;
        work->inputs.push_back(tok_.encode(s, false));
        return !work->inputs.back().empty();
    };
    bool ok = true;
    if (input->is_str()) {
        ok = add_text(input->s);
    } else if (input->type == Json::Arr && !input->a.empty()) {
        if (input->a[0].type == Json::Num) {   // one token array
            std::vector<int32_t> ids;
            ok = ids_of(*input, ids) && !ids.empty();
            if (ok) work->inputs.push_back(std::move(ids));
        } else {
            if (input->a.size() > kMaxInputs) { fail(bad("at most " + std::to_string(kMaxInputs) + " inputs per request", "input")); return; }
            for (const Json& x : input->a) {
                if (x.is_str()) {
                    ok = add_text(x.s);
                } else if (x.type == Json::Arr) {
                    std::vector<int32_t> ids;
                    ok = ids_of(x, ids) && !ids.empty();
                    if (ok) work->inputs.push_back(std::move(ids));
                } else {
                    ok = false;
                }
                if (!ok) break;
            }
        }
    } else {
        ok = false;
    }
    if (!ok) { fail(bad("'input' must be a non-empty string, a non-empty array of strings, a token array or an array of token arrays (no empty element, ids in [0, " + std::to_string(lang_.vocab_size()) + "))", "input")); return; }
    size_t total = 0;
    for (const auto& in : work->inputs) {
        about.prompt = static_cast<int>(in.size());
        if (static_cast<int>(in.size()) > opt.max_seq) {
            fail(bad("This model's maximum context length is " + std::to_string(opt.max_seq) + " tokens. However, an input has " + std::to_string(in.size()) + " tokens.", "input", "context_length_exceeded"));
            return;
        }
        total += in.size();
    }

    auto job = std::make_shared<Job>();
    job->events = std::make_shared<EventChannel>();
    job->gen.id = counter_.fetch_add(1);
    job->embed = std::move(work);
    std::shared_ptr<EventChannel> ch = job->events;
    about.id = new_id("embd-");
    about.prompt = static_cast<int>(total);
    const auto card = job->embed->card = book_.arrive(about);
    book_.set_jobs(card, {job}, came);
    if (!queue_.try_push(job)) {
        book_.withdraw(card);
        ApiError q;
        q.status = 503;
        q.type = "server_overloaded";
        q.code = "queue_full";
        q.message = std::to_string(opt.queue_max) + (opt.queue_max == 1 ? " request is" : " requests are") + " queued already.";
        fail(q, "Retry-After: 1\r\n");
        return;
    }
    struct Watch {
        Conn& conn;
        ~Watch() { conn.on_gone({}); }
    } watch{c};
    c.on_gone([&] {
        job->cancel = true;
        ch->close();
    });

    std::string body = "{\"object\":\"list\",\"data\":[";      // it can be large: a long list has more than 100 MB
    int index = 0;
    for (;;) {
        Event ev;
        if (!ch->pop(ev)) {
            card->left();
            card->ended("cancelled", {}, 0);
            metrics_.count_request(route, 499);
            return;
        }
        if (ev.type == Event::Embedding) {
            std::string vec;
            if (base64) {
                vec = json_quote(base64_encode(reinterpret_cast<const uint8_t*>(ev.embedding.data()), ev.embedding.size() * sizeof(float)));
            } else {
                vec = "[";
                for (size_t i = 0; i < ev.embedding.size(); ++i) {
                    if (i) vec += ",";
                    vec += fmt_float(ev.embedding[i]);
                }
                vec += "]";
            }
            if (index) body += ",";
            body += "{\"object\":\"embedding\",\"index\":" + std::to_string(index++) + ",\"embedding\":";
            body += vec;
            body += "}";
            continue;
        }
        if (ev.type == Event::Error && ev.again && about.number) return;                                   // the server in front asks the next engine, because this one ends without a word
        if (ev.type == Event::Error) {
            ApiError se;
            se.status = ev.status;
            se.type = "server_error";
            se.code = ev.code;
            se.message = ev.text;
            card->ended(ev.code == "cancelled" ? "cancelled" : "failed", ev.code == "cancelled" ? "" : ev.text, 0);
            send_error(c, req, se, kDoNotRepeat);
            metrics_.count_request(route, ev.status);
            return;
        }
        if (ev.type != Event::End) continue;
        card->ended("done", {}, 0);
        body += "],\"model\":" + json_quote(opt.model_id) + ",\"usage\":{\"prompt_tokens\":" + std::to_string(total) + ",\"total_tokens\":" + std::to_string(total) + "}}";
        send_json(c, req, 200, body);
        metrics_.count_request(route, 200);
        return;
    }
}

}  // namespace bfuzed
