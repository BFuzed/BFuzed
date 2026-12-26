// ApiHandler: routing, authentication, CORS, error and id helpers, and the small endpoints.
#include "serve/api.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "chat_format.hpp"
#include "serve/api_json.hpp"
#include "serve/http_headers.hpp"

namespace bfuzed {
bool is_loopback_host(const std::string& h) {
    return h == "localhost" || h == "::1" || h == "[::1]" || h.rfind("127.", 0) == 0;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

ApiHandler::ApiHandler(const ServerOptions& opt, const BpeTokenizer& tok, JobQueue& queue, Metrics& metrics)
    : opt_(opt), lang_(*opt_.dialect), tok_(tok), queue_(queue), metrics_(metrics) {
    std::random_device rd;
    id_seed_ = (static_cast<uint64_t>(rd()) << 32) ^ rd();
    started_ = static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    think_close_ = lang_.think_close(tok_);
    wrap_up_ = lang_.wrap_up(tok_);
}

std::string ApiHandler::new_id(const char* prefix) {
    const uint64_t n = counter_.fetch_add(1);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%016llx%08llx", prefix, static_cast<unsigned long long>(splitmix64(id_seed_ ^ n)),
                  static_cast<unsigned long long>(splitmix64(n * 31 + id_seed_) & 0xFFFFFFFFull));
    return buf;
}

uint64_t ApiHandler::next_seed(const ServerOptions& o) { return o.seed_given ? o.process_seed : splitmix64(o.process_seed + counter_.fetch_add(1)); }

// Compares in constant time for equal lengths; the length itself is not secret here.
static bool secure_equal(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= static_cast<unsigned char>(a[i] ^ b[i]);
    return d == 0;
}

bool request_authorized(const HttpRequest& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    std::string got = req.header("authorization");
    if (got.size() > 7 && (got.compare(0, 7, "Bearer ") == 0 || got.compare(0, 7, "bearer ") == 0)) got = got.substr(7);
    else got = req.header("x-api-key");
    return secure_equal(got, api_key);
}

std::string cors_header_lines(const HttpRequest& req, const std::string& host, const std::string& api_key, const std::vector<std::string>& origins) {
    const bool any = is_loopback_host(host) && api_key.empty();
    if (any) return "Access-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-Request-Id, X-Seed\r\n";
    std::string origin = req.header("origin");
    while (!origin.empty() && origin.back() == '/') origin.pop_back();
    if (origin.empty()) return {};
    for (std::string o : origins) {
        while (!o.empty() && o.back() == '/') o.pop_back();
        if (o == origin) return "Access-Control-Allow-Origin: " + origin + "\r\nAccess-Control-Expose-Headers: X-Request-Id, X-Seed\r\nVary: Origin\r\n";
    }
    return {};
}

bool ApiHandler::authorized(const HttpRequest& req) const { return request_authorized(req, opt_.api_key); }

uint64_t ApiHandler::number_of(const HttpRequest& req) const { return opt_.behind_server ? std::strtoull(req.header(kNumberHeader).c_str(), nullptr, 10) : 0; }

std::string ApiHandler::cors_lines(const HttpRequest& req) const {
    // an engine behind the server sends no CORS headers: that one answers the browser
    return opt_.behind_server ? std::string() : cors_header_lines(req, opt_.host, opt_.api_key, opt_.cors_origins);
}

int control_request_refusal(const HttpRequest& req, const std::vector<std::string>& trusted_origins, bool check_origin, const char* what, std::string& message) {
    auto lower = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    std::string type = lower(req.header("content-type"));
    type = type.substr(0, type.find(';'));
    while (!type.empty() && type.back() == ' ') type.pop_back();
    while (!type.empty() && type.front() == ' ') type.erase(type.begin());
    if (type != "application/json") { message = "send application/json"; return 415; }
    std::string origin = req.header("origin");
    while (!origin.empty() && (origin.back() == '/' || origin.back() == ' ')) origin.pop_back();
    if (check_origin && !origin.empty()) {
        const std::string host = lower(req.header("host"));
        const std::string o = lower(origin);
        const size_t sep = o.find("://");
        const bool same_host = sep != std::string::npos && !host.empty() && (o.compare(0, sep, "http") == 0 || o.compare(0, sep, "https") == 0) && o.substr(sep + 3) == host;
        bool trusted = false;
        for (std::string t : trusted_origins) {
            while (!t.empty() && t.back() == '/') t.pop_back();
            trusted = trusted || lower(t) == o;
        }
        if (!same_host && !trusted) { message = std::string(what) + " only from the server's own page"; return 403; }
    }
    if (req.body.size() > 64 * 1024) { message = "control request body is limited to 64 KiB"; return 413; }
    if (req.body.find_first_not_of(" \t\r\n") != std::string::npos) {
        Json j;
        std::string err;
        if (!json_parse(req.body, j, err) || j.type != Json::Obj) { message = "send a JSON object"; return 400; }
    }
    return 0;
}

const char* http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 403: return "Forbidden";
        case 415: return "Unsupported Media Type";
        case 429: return "Too Many Requests";
        case 499: return "Client Closed Request";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

std::string json_response(int code, const std::string& body, const std::string& cors, const std::string& extra) {
    return "HTTP/1.1 " + std::to_string(code) + " " + http_status_text(code) + "\r\nContent-Type: application/json; charset=utf-8\r\n" + cors + extra +
           "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

void ApiHandler::send_json(Conn& c, const HttpRequest& req, int code, const std::string& body, const std::string& extra) const {
    c.send(json_response(code, body, cors_lines(req), extra));
}

static bool is_messages_path(const std::string& p) { return p == "/v1/messages" || p.rfind("/v1/messages/", 0) == 0 || p.rfind("/v1/v1/messages", 0) == 0; }

void ApiHandler::send_error(Conn& c, const HttpRequest& req, const ApiError& e, const std::string& extra) const {
    std::string x = extra;
    if (e.status == 401) x += "WWW-Authenticate: Bearer\r\n";
    send_json(c, req, e.status, is_messages_path(req.path) ? messages_error_json(e.status, e.message) : error_json(e), x);
}

void ApiHandler::handle(const HttpRequest& req, Conn& c) {
    const std::string& p = req.path;
    auto done = [&](int code) { metrics_.count_request(p, code); };
    if (req.method == "OPTIONS") {
        std::string r = "HTTP/1.1 204 No Content\r\n" + cors_lines(req) +
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, x-client-request-id\r\n"
                        "Access-Control-Max-Age: 600\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        c.send(r);
        done(204);
        return;
    }
    if (p == "/health" || p == "/v1/health") {
        send_json(c, req, 200, "{\"status\":\"ok\"}");
        done(200);
        return;
    }
    if (!authorized(req)) {
        ApiError e;
        e.status = 401;
        e.type = "authentication_error";
        e.code = "invalid_api_key";
        e.message = "Incorrect or missing API key.";
        send_error(c, req, e);
        done(401);
        return;
    }
    if (req.too_long) {
        ApiError e;
        e.status = 413;
        e.code = "request_too_large";
        e.message = std::to_string(req.too_long) + " bytes, the limit is " + std::to_string(req.most) + ".";
        send_error(c, req, e);
        done(413);
        return;
    }
    auto wrong_method = [&](const char* allow) {
        ApiError e;
        e.status = 405;
        e.message = "Method not allowed.";
        send_error(c, req, e, std::string("Allow: ") + allow + "\r\n");
        done(405);
    };
    if (p == "/v1/models" || p.rfind("/v1/models/", 0) == 0) {
        if (req.method != "GET") return wrong_method("GET");
        handle_models(req, c);
    } else if (p == "/v1/chat/completions") {
        if (req.method != "POST") return wrong_method("POST");
        handle_generation(req, c, Dialect::Chat);
    } else if (p == "/v1/completions") {
        if (req.method != "POST") return wrong_method("POST");
        handle_generation(req, c, Dialect::Completions);
    } else if (p == "/v1/responses") {
        if (req.method != "POST") return wrong_method("POST");
        handle_generation(req, c, Dialect::Responses);
    } else if (p.rfind("/v1/responses/", 0) == 0) {
        ApiError e;
        e.status = 404;
        e.code = "not_found";
        e.message = "This server keeps no responses (stateless): send the whole conversation to POST /v1/responses.";
        send_error(c, req, e);
        done(404);
    } else if (p == "/v1/messages" || p == "/v1/v1/messages") {
        if (req.method != "POST") return wrong_method("POST");
        handle_generation(req, c, Dialect::Messages);
    } else if (p == "/v1/messages/count_tokens" || p == "/v1/v1/messages/count_tokens") {
        if (req.method != "POST") return wrong_method("POST");
        handle_generation(req, c, Dialect::CountTokens);
    } else if (p == "/v1/embeddings") {
        if (req.method != "POST") return wrong_method("POST");
        handle_embeddings(req, c);
    } else if (p == "/tokenize" || p == "/detokenize") {
        if (req.method != "POST") return wrong_method("POST");
        handle_tokenize(req, c, p == "/detokenize");
    } else if (p == "/props") {
        if (req.method != "GET") return wrong_method("GET");
        handle_props(req, c);
    } else if (p == "/v1/status" || p == "/status") {
        if (req.method != "GET") return wrong_method("GET");
        handle_status(req, c);
    } else if (p == "/slots") {
        if (req.method != "GET") return wrong_method("GET");
        handle_slots(req, c);
    } else if (p == "/v1/answer_now") {
        if (req.method != "POST") return wrong_method("POST");
        handle_answer_now(req, c);
    } else if (p == "/v1/vram") {
        if (req.method != "POST") return wrong_method("POST");
        handle_vram(req, c);
    } else if (p == "/v1/shutdown") {
        if (req.method != "POST") return wrong_method("POST");
        handle_shutdown(req, c);
    } else if (opt_.behind_server && handle_inner(req, c)) {
        return;
    } else if (p == "/metrics" && (opt_.behind_server || opt_.metrics)) {                                    // (the server in front looks at the setting, so that it counts at once)
        if (req.method != "GET") return wrong_method("GET");
        handle_metrics(req, c);
    } else {
        ApiError e;
        e.status = 404;
        e.message = "Not found.";
        send_error(c, req, e);
        done(404);
    }
}

std::string ApiHandler::input_modalities() const {
    std::string why;
    return opt_.vision ? (opt_.vision->video_on(why) ? "[\"text\",\"image\",\"video\"]" : "[\"text\",\"image\"]") : "[\"text\"]";
}

std::string ApiHandler::model_row() const {
    return "{\"id\":" + json_quote(options().model_id) + ",\"object\":\"model\",\"created\":" + std::to_string(started_) +
           ",\"owned_by\":" + json_quote(opt_.owner) + ",\"max_model_len\":" + std::to_string(opt_.max_seq) +
           ",\"context_length\":" + std::to_string(opt_.max_seq) +
           ",\"architecture\":{\"input_modalities\":" + input_modalities() + ",\"output_modalities\":[\"text\"]},\"status\":{\"value\":\"loaded\"}}";
}

// The server's state in one object: what runs, how busy it is, how fast it was, what it has done since it started.
void ApiHandler::handle_status(const HttpRequest& req, Conn& c) {
    metrics_.refresh([this] { queue_.wake(); });
    const ServerOptions opt = options();
    const PortInfo pi = metrics_.port();
    uint64_t requests = 0;
    for (const auto& kv : metrics_.requests()) requests += kv.second;
    const long long now = static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    char speed[160];
    std::snprintf(speed, sizeof(speed), "{\"prefill_tokens_per_second\":%.3f,\"decode_tokens_per_second\":%.3f}", pi.last_prefill_tps, pi.last_decode_tps);
    const int waiting = static_cast<int>(queue_.size());   // the queue as it is now, not as the engine thread saw it at the start of its step
    // why the request at the head of the queue waits: no free sequence slot, the pool slots or the cold-KV RAM its slot needs are promised to running requests
    const AdmitBlock blocked = waiting > 0 ? static_cast<AdmitBlock>(metrics_.queue_blocked.load()) : AdmitBlock::None;
    const std::string blocked_by = blocked == AdmitBlock::None ? std::string("null") : "\"" + std::string(admit_block_name(blocked)) + "\"";
    const std::string admission =
        "{\"pool_free_slots\":" + std::to_string(pi.kv_pool_free_slots) + ",\"promised_slots\":" + std::to_string(pi.kv_pool_promised_slots) +
        ",\"parked_slots\":" + std::to_string(pi.kv_pool_reclaimable_slots) + ",\"cold_kv_budget_bytes\":" + std::to_string(pi.cold_kv_budget_bytes) +
        ",\"cold_kv_yield_bytes\":" + std::to_string(pi.cold_kv_yield_bytes) + ",\"cold_kv_promised_bytes\":" + std::to_string(pi.cold_kv_promised_bytes) + ",\"overtakes\":" + std::to_string(metrics_.admit_overtakes.load()) +
        ",\"requeued\":" + std::to_string(metrics_.admit_requeued.load()) + "}";
    // the prefix cache's tiers: restores from each, what each holds, the bytes written to disk, and what happened to the points
    const std::string prefix_cache =
        std::string("{\"ram\":{\"enabled\":") + (pi.prefix_ram_on ? "true" : "false") + ",\"hits\":" + std::to_string(pi.prefix_ram_hits) +
        ",\"bytes\":" + std::to_string(pi.prefix_ram_bytes) + ",\"entries\":" + std::to_string(pi.prefix_ram_entries) +
        ",\"budget_bytes\":" + std::to_string(pi.prefix_ram_budget) + "},\"disk\":{\"enabled\":" + (pi.prefix_disk_on ? "true" : "false") +
        ",\"hits\":" + std::to_string(pi.prefix_hits_disk) + ",\"bytes\":" + std::to_string(pi.prefix_disk_bytes) + ",\"entries\":" + std::to_string(pi.prefix_disk_entries) +
        ",\"budget_bytes\":" + std::to_string(pi.prefix_disk_budget) + ",\"written_bytes\":" + std::to_string(pi.prefix_disk_written_bytes) +
        "},\"points\":{\"captured\":" + std::to_string(pi.prefix_captured) + ",\"demoted\":" + std::to_string(pi.prefix_demoted) +
        ",\"superseded\":" + std::to_string(pi.prefix_superseded) + ",\"flushed\":" + std::to_string(pi.prefix_flushed) + ",\"dropped\":" + std::to_string(pi.prefix_dropped) + "}}";
    const std::string body =
        "{\"service\":" + json_quote(opt_.owner) + ",\"version\":" + json_quote(opt_.version) + ",\"state\":\"" + (pi.active > 0 || waiting > 0 ? "busy" : "idle") +
        "\",\"model\":" + json_quote(opt.model_id) + ",\"loaded\":true,\"context_length\":" + std::to_string(opt_.max_seq) +
        ",\"slots\":{\"total\":" + std::to_string(opt_.slots) + ",\"active\":" + std::to_string(pi.active) + "},\"queue\":{\"waiting\":" + std::to_string(waiting) +
        ",\"max\":" + std::to_string(opt.queue_max) + ",\"blocked_by\":" + blocked_by + "},\"admission\":" + admission + ",\"speed\":" + speed + ",\"totals\":{\"requests\":" + std::to_string(requests) +
        ",\"prompt_tokens\":" + std::to_string(metrics_.prompt_tokens.load()) + ",\"cached_prompt_tokens\":" + std::to_string(metrics_.cached_tokens.load()) +
        ",\"generated_tokens\":" + std::to_string(metrics_.generated_tokens.load()) + ",\"cancelled\":" + std::to_string(metrics_.cancelled.load()) +
        ",\"failed\":" + std::to_string(metrics_.failed.load()) + "},\"prefix_cache\":" + prefix_cache + ",\"uptime_s\":" + std::to_string(now - started_) +
        ",\"models\":[" + model_row() + "],\"swap\":null}";
    send_json(c, req, 200, body);
    metrics_.count_request("/v1/status", 200);
}

// llama.cpp's slot list: one object per request slot.
void ApiHandler::handle_slots(const HttpRequest& req, Conn& c) {
    const PortInfo pi = metrics_.port();
    std::string body = "[";
    for (size_t i = 0; i < pi.slot_rows.size(); ++i) {
        const SlotRow& r = pi.slot_rows[i];
        body += std::string(i ? "," : "") + "{\"id\":" + std::to_string(r.id) + ",\"id_task\":" + (r.busy ? std::to_string(r.job) : std::string("-1")) +
                ",\"n_ctx\":" + std::to_string(opt_.max_seq) + ",\"is_processing\":" + (r.busy ? "true" : "false") + ",\"state\":\"" + (r.busy ? "processing" : "idle") +
                "\",\"prompt_tokens\":" + std::to_string(r.busy ? r.prompt_tokens : 0) + ",\"generated_tokens\":" + std::to_string(r.busy ? r.generated_tokens : 0) +
                ",\"next_token\":{\"n_decoded\":" + std::to_string(r.busy ? r.generated_tokens : 0) + "}}";
    }
    send_json(c, req, 200, body + "]");
    metrics_.count_request("/slots", 200);
}

void ApiHandler::handle_models(const HttpRequest& req, Conn& c) {
    const std::string one = model_row();
    if (req.path == "/v1/models") {
        send_json(c, req, 200, "{\"object\":\"list\",\"data\":[" + one + "]}");
    } else {
        const std::string id = percent_decode_path(req.path.substr(std::strlen("/v1/models/")));
        if (id != options().model_id) {
            ApiError e;
            e.status = 404;
            e.code = "model_not_found";
            e.message = "The model '" + id + "' does not exist.";
            send_error(c, req, e);
            metrics_.count_request("/v1/models/{id}", 404);
            return;
        }
        send_json(c, req, 200, one);
    }
    metrics_.count_request("/v1/models", 200);
}

void ApiHandler::handle_props(const HttpRequest& req, Conn& c) {
    const ServerOptions now = options();
    const SamplingParams s = now.sampling(now.effort != "off");
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "{\"default_generation_settings\":{\"n_ctx\":%d,\"params\":{\"temperature\":%g,\"top_k\":%d,\"top_p\":%g,\"min_p\":%g,"
                  "\"presence_penalty\":%g,\"frequency_penalty\":%g,\"repeat_penalty\":%g,\"seed\":%llu,\"stream\":false}},\"total_slots\":%d,",
                  opt_.max_seq, static_cast<double>(s.temp), s.top_k, static_cast<double>(s.top_p), static_cast<double>(s.min_p),
                  static_cast<double>(s.presence_penalty), static_cast<double>(s.frequency_penalty), static_cast<double>(s.repetition_penalty), static_cast<unsigned long long>(s.seed), opt_.slots);
    std::string body = buf;
    std::string video_why;
    const bool video = opt_.vision && opt_.vision->video_on(video_why);
    body += "\"model_path\":" + json_quote(opt_.model_file) + ",\"chat_template\":\"" + lang_.name() + "\",\"modalities\":{\"vision\":" + (opt_.vision ? "true" : "false") +
            ",\"video\":" + (video ? "true" : "false") + ",\"audio\":false},\"endpoints\":[\"/v1/chat/completions\",\"/v1/completions\",\"/v1/responses\",\"/v1/messages\",\"/v1/messages/count_tokens\",\"/v1/embeddings\",\"/v1/answer_now\",\"/v1/models\",\"/tokenize\",\"/detokenize\",\"/props\",\"/health\"],\"embedding_pooling\":\"" + std::string(opt_.embd_pooling == EmbedPooling::Mean ? "mean" : "last") + "\","
            "\"bos_token\":" + json_quote(lang_.begin_text()) + ",\"eos_token\":" + json_quote(lang_.end_text()) + ",\"build_info\":" + json_quote(opt_.version) + "}";
    send_json(c, req, 200, body);
    metrics_.count_request("/props", 200);
}

void ApiHandler::handle_metrics(const HttpRequest& req, Conn& c) {
    metrics_.refresh([this] { queue_.wake(); });
    const PortInfo pi = metrics_.port();
    std::string m;
    auto line = [&](const std::string& name, const std::string& type, const std::string& val) {
        m += "# TYPE " + name + " " + type + "\n" + name + " " + val + "\n";
    };
    m += "# TYPE bfuzed_requests_total counter\n";
    for (const auto& kv : metrics_.requests()) {
        const size_t bar = kv.first.find('|');
        m += "bfuzed_requests_total{route=\"" + kv.first.substr(0, bar) + "\",code=\"" + kv.first.substr(bar + 1) + "\"} " + std::to_string(kv.second) + "\n";
    }
    line("bfuzed_requests_cancelled_total", "counter", std::to_string(metrics_.cancelled.load()));
    line("bfuzed_requests_failed_total", "counter", std::to_string(metrics_.failed.load()));
    line("bfuzed_prompt_tokens_total", "counter", std::to_string(metrics_.prompt_tokens.load()));
    line("bfuzed_cached_prompt_tokens_total", "counter", std::to_string(metrics_.cached_tokens.load()));
    line("bfuzed_generated_tokens_total", "counter", std::to_string(metrics_.generated_tokens.load()));
    line("bfuzed_queue_depth", "gauge", std::to_string(queue_.size()));
    {   // why the head of the queue waits: one series per reason, 1 for the current one
        const int qb = queue_.size() > 0 ? metrics_.queue_blocked.load() : 0;
        m += "# TYPE bfuzed_queue_blocked gauge\n";
        for (const AdmitBlock r : {AdmitBlock::Slots, AdmitBlock::Vram, AdmitBlock::Ram})
            m += std::string("bfuzed_queue_blocked{reason=\"") + admit_block_name(r) + "\"} " + (qb == static_cast<int>(r) ? "1" : "0") + "\n";
    }
    line("bfuzed_admission_overtakes_total", "counter", std::to_string(metrics_.admit_overtakes.load()));
    line("bfuzed_admission_requeued_total", "counter", std::to_string(metrics_.admit_requeued.load()));
    line("bfuzed_kv_pool_free_slots", "gauge", std::to_string(pi.kv_pool_free_slots));
    line("bfuzed_kv_pool_promised_slots", "gauge", std::to_string(pi.kv_pool_promised_slots));
    line("bfuzed_cold_kv_budget_bytes", "gauge", std::to_string(pi.cold_kv_budget_bytes));
    line("bfuzed_cold_kv_yield_bytes", "gauge", std::to_string(pi.cold_kv_yield_bytes));
    line("bfuzed_cold_kv_promised_bytes", "gauge", std::to_string(pi.cold_kv_promised_bytes));
    line("bfuzed_slots_active", "gauge", std::to_string(pi.active));
    char b[64];
    std::snprintf(b, sizeof(b), "%.3f", pi.last_prefill_tps);
    line("bfuzed_prefill_tokens_per_second", "gauge", b);
    std::snprintf(b, sizeof(b), "%.3f", pi.last_decode_tps);
    line("bfuzed_decode_tokens_per_second", "gauge", b);
    line("bfuzed_grammar_requests_total", "counter", std::to_string(metrics_.grammar_requests.load()));
    line("bfuzed_grammar_refusals_total", "counter", std::to_string(pi.grammar_refusals));
    std::snprintf(b, sizeof(b), "%.6f", pi.grammar_mask_seconds);
    line("bfuzed_grammar_mask_seconds_total", "counter", b);
    line("bfuzed_prefix_cache_memory_hits_total", "counter", std::to_string(pi.prefix_hits_memory));
    line("bfuzed_prefix_cache_disk_hits_total", "counter", std::to_string(pi.prefix_hits_disk));
    line("bfuzed_prefix_cache_ram_hits_total", "counter", std::to_string(pi.prefix_ram_hits));
    line("bfuzed_prefix_cache_ram_bytes", "gauge", std::to_string(pi.prefix_ram_bytes));
    line("bfuzed_prefix_cache_ram_entries", "gauge", std::to_string(pi.prefix_ram_entries));
    line("bfuzed_prefix_cache_ram_budget_bytes", "gauge", std::to_string(pi.prefix_ram_budget));
    line("bfuzed_prefix_cache_disk_bytes", "gauge", std::to_string(pi.prefix_disk_bytes));
    line("bfuzed_prefix_cache_disk_entries", "gauge", std::to_string(pi.prefix_disk_entries));
    line("bfuzed_prefix_cache_disk_budget_bytes", "gauge", std::to_string(pi.prefix_disk_budget));
    line("bfuzed_prefix_cache_disk_written_bytes_total", "counter", std::to_string(pi.prefix_disk_written_bytes));
    line("bfuzed_prefix_cache_points_captured_total", "counter", std::to_string(pi.prefix_captured));
    line("bfuzed_prefix_cache_points_demoted_total", "counter", std::to_string(pi.prefix_demoted));
    line("bfuzed_prefix_cache_points_superseded_total", "counter", std::to_string(pi.prefix_superseded));
    line("bfuzed_prefix_cache_points_flushed_total", "counter", std::to_string(pi.prefix_flushed));
    line("bfuzed_prefix_cache_points_dropped_total", "counter", std::to_string(pi.prefix_dropped));
    std::string r = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n" + cors_lines(req) + "Content-Length: " + std::to_string(m.size()) +
                    "\r\nConnection: close\r\n\r\n" + m;
    c.send(r);
    metrics_.count_request("/metrics", 200);
}

void ApiHandler::handle_vram(const HttpRequest& req, Conn& c) {
    ApiError e;
    {
        std::string why;
        if (const int refused = control_request_refusal(req, opt_.cors_origins, !opt_.behind_server, "the VRAM reserve can be changed", why)) {
            e.status = refused;
            e.type = refused == 403 ? "forbidden" : "invalid_request_error";
            e.message = why;
            send_error(c, req, e);
            metrics_.count_request("/v1/vram", refused);
            return;
        }
    }
    if (!opt_.vram_request) {
        e.status = 501;
        e.type = "server_error";
        e.code = "not_implemented";
        e.message = "VRAM can only be given back while the server runs with --dynamic-vram.";
        send_error(c, req, e);
        metrics_.count_request("/v1/vram", 501);
        return;
    }
    int64_t reserve_mib = 0;
    if (!req.body.empty()) {
        Json j;
        std::string perr;
        double v = 0;
        if (!json_parse(req.body, j, perr) || j.type != Json::Obj || (json_present(j.get("reserve_mib")) && (!json_number(j.get("reserve_mib"), v) || v < 0 || v > 1.0e6))) {
            e.message = "The body must be empty or {\"reserve_mib\": a number of MiB >= 0}.";
            e.param = "reserve_mib";
            send_error(c, req, e);
            metrics_.count_request("/v1/vram", 400);
            return;
        }
        reserve_mib = static_cast<int64_t>(v);
    }
    std::string msg;
    const bool ok = opt_.vram_request(reserve_mib, msg);
    if (!ok) {
        e.status = 409;
        e.code = "vram_request_refused";
        e.message = msg.empty() ? "The request was refused." : msg;
        send_error(c, req, e);
        metrics_.count_request("/v1/vram", 409);
        return;
    }
    send_json(c, req, 200, "{\"status\":\"accepted\",\"reserve_mib\":" + std::to_string(reserve_mib) + ",\"message\":" + json_quote(msg) + "}");
    metrics_.count_request("/v1/vram", 200);
}

// The server asks its engine to stop in an orderly way (so the prompt cache reaches the disk). Only an engine that runs behind the server answers: a
// stand-alone server stops with Ctrl+C / SIGTERM, which takes the same path.
void ApiHandler::handle_shutdown(const HttpRequest& req, Conn& c) {
    ApiError e;
    std::string why;
    if (const int refused = control_request_refusal(req, opt_.cors_origins, !opt_.behind_server, "the server can be stopped", why)) {
        e.status = refused;
        e.type = refused == 403 ? "forbidden" : "invalid_request_error";
        e.message = why;
        send_error(c, req, e);
        metrics_.count_request("/v1/shutdown", refused);
        return;
    }
    if (!opt_.behind_server || !opt_.shutdown_request) {
        e.status = 501;
        e.type = "server_error";
        e.code = "not_implemented";
        e.message = "An engine that runs by itself is stopped with Ctrl+C or SIGTERM.";
        send_error(c, req, e);
        metrics_.count_request("/v1/shutdown", 501);
        return;
    }
    send_json(c, req, 200, "{\"status\":\"stopping\"}");
    metrics_.count_request("/v1/shutdown", 200);
    opt_.shutdown_request();
}

void ApiHandler::handle_tokenize(const HttpRequest& req, Conn& c, bool detokenize) {
    const std::string route = detokenize ? "/detokenize" : "/tokenize";
    Json j;
    std::string err;
    ApiError e;
    if (!json_parse(req.body, j, err) || j.type != Json::Obj) {
        e.message = "Request body must be a JSON object" + (err.empty() ? std::string() : ": " + err);
        send_error(c, req, e);
        metrics_.count_request(route, 400);
        return;
    }
    if (detokenize) {
        const Json* t = j.get("tokens");
        if (!t || t->type != Json::Arr) {
            e.message = "'tokens' must be an array of token ids.";
            e.param = "tokens";
            send_error(c, req, e);
            metrics_.count_request(route, 400);
            return;
        }
        std::vector<int32_t> ids;
        for (const Json& x : t->a) {
            double v;
            if (!json_number(&x, v) || v < 0 || v >= lang_.vocab_size()) {
                e.message = "token ids must be integers in [0, " + std::to_string(lang_.vocab_size()) + ").";
                e.param = "tokens";
                send_error(c, req, e);
                metrics_.count_request(route, 400);
                return;
            }
            ids.push_back(static_cast<int32_t>(v));
        }
        send_json(c, req, 200, "{\"content\":" + json_quote(sanitize_utf8_str(tok_.decode(ids))) + "}");
        metrics_.count_request(route, 200);
        return;
    }
    const Json* content = j.get("content");
    if (!content || !content->is_str()) {
        e.message = "'content' must be a string.";
        e.param = "content";
        send_error(c, req, e);
        metrics_.count_request(route, 400);
        return;
    }
    bool parse_special = true, with_pieces = false;
    json_bool(j.get("parse_special"), parse_special);
    json_bool(j.get("with_pieces"), with_pieces);
    const std::vector<int32_t> ids = tok_.encode(content->s, parse_special);
    std::string body = "{\"tokens\":[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) body += ",";
        if (with_pieces)
            body += "{\"id\":" + std::to_string(ids[i]) + ",\"piece\":" + json_quote(sanitize_utf8_str(tok_.decode_token(ids[i]))) + "}";
        else
            body += std::to_string(ids[i]);
    }
    body += "]}";
    send_json(c, req, 200, body);
    metrics_.count_request(route, 200);
}

}  // namespace bfuzed
