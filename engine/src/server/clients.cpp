#include "server/clients.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>

#include "product.hpp"
#include "serve/api.hpp"
#include "serve/api_json.hpp"
#include "serve/events.hpp"
#include "serve/request_handler.hpp"
#include "server/model_names.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr double kSign = 10.0;                                // seconds between two signs of life of a stream that waits
constexpr double kLongest = 1e9;                              // the keeper has the limit
constexpr double kNotices = 3.0;                              // so long at the most until the keeper knows that an engine has ended
constexpr double kFirstLook = 5.0;                            // so long somebody waits who asks before the folders have been looked through

const char* const kStreamHead = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n";
const char* const kNoEngine = "No model is loaded. Load one in BFuzed, or send a request that loads one.";
const char* const kLive[] = {"work", "pulse", "memory", "readings"};                                        // topics that need what an engine only tells while somebody looks

bool same(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// What stands in a request, and what a client is told
// ---------------------------------------------------------------------------------------------------------------------

void read_wish(std::string_view b, std::string& model, bool& stream) {
    size_t i = 0;
    const auto blanks = [&] { while (i < b.size() && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r')) ++i; };
    const auto quoted = [&](std::string_view& s) {            // a string, still with its escapes; i stands on its first quote
        const size_t from = ++i;
        for (;;) {
            i = b.find('"', i);
            if (i == std::string_view::npos) return i = b.size(), false;
            size_t slashes = 0;
            while (i - slashes > from && b[i - slashes - 1] == '\\') ++slashes;
            if (slashes % 2 == 0) break;
            ++i;
        }
        s = b.substr(from, i++ - from);
        return true;
    };
    std::string_view s;
    const auto skip = [&] {                                   // one value
        blanks();
        if (i >= b.size()) return false;
        if (b[i] == '"') return quoted(s);
        for (size_t depth = 0; i < b.size();) {
            const char c = b[i];
            if (c == '"') {
                if (!quoted(s)) return false;
                continue;
            }
            if (c == '{' || c == '[') ++depth;
            else if (depth == 0 && (c == ',' || c == '}' || c == ']')) return true;
            else if (c == '}' || c == ']') --depth;
            ++i;
            if (depth == 0 && (c == '}' || c == ']')) return true;
        }
        return false;
    };
    blanks();
    if (i >= b.size() || b[i] != '{') return;
    ++i;
    for (;;) {
        blanks();
        if (i >= b.size() || b[i] != '"' || !quoted(s)) return;
        const std::string_view name = s;
        blanks();
        if (i >= b.size() || b[i] != ':') return;
        ++i;
        blanks();
        const size_t from = i;
        if (!skip()) return;
        if (name == "stream") stream = b.substr(from, 4) == "true";
        if (name == "model" && b[from] == '"') {
            Json j;
            std::string err;
            if (json_parse(std::string(b.substr(from, i - from)), j, err)) model = j.s;
        }
        blanks();
        if (i >= b.size() || b[i] != ',') return;
        ++i;
    }
}

std::string api_error(const char* api, int status, const std::string& code, const std::string& message, const std::string& param) {
    if (same(api, "messages")) return messages_error_json(status, message);
    const char* const type = status >= 499 ? "server_error" : "invalid_request_error";
    return JsonObject()("error", JsonObject()("message", message)("type", type)("param", text_or_null(param))("code", text_or_null(code))).str();
}

std::string api_error_event(const char* api, int status, const std::string& code, const std::string& message, const std::string& id) {
    if (same(api, "messages")) return "event: error\ndata: " + api_error(api, status, code, message) + "\n\n";
    if (same(api, "responses")) {
        const JsonObject error = JsonObject()("code", code.empty() ? "server_error" : code)("message", message);
        return "event: response.failed\ndata: " + JsonObject()("type", "response.failed")("response", JsonObject()("id", text_or_null(id))("object", "response")("status", "failed")("error", error)("output", JsonArray())).str() + "\n\n";
    }
    return "data: " + api_error(api, status, code, message) + "\n\n";
}

namespace {
// What an engine would refuse at first sight, in its own words: no model is loaded for that. Empty: nothing that can be seen without one.
struct Unusable { std::string message, param, code; };
std::optional<Unusable> unusable(const char* api, const std::string& body) {
    Json j;
    std::string err;
    if (!json_parse(body, j, err) || j.type != Json::Obj) return Unusable{"Request body must be a JSON object" + (err.empty() ? std::string() : ": " + err), {}, {}};
    if (same(api, "chat") || same(api, "messages")) {
        const Json* const m = j.get("messages");
        if (m && m->type == Json::Arr && !m->a.empty()) return {};
        return Unusable{same(api, "chat") ? "'messages' must be a non-empty array" : "messages: at least one message is required", "messages", {}};
    }
    if (same(api, "responses") && !json_present(j.get("input"))) return Unusable{"input is required: a string or an array of input items", "input", "missing_required_parameter"};
    if (same(api, "completions") && !j.get("prompt")) return Unusable{"'prompt' is required", "prompt", {}};
    if (same(api, "embeddings") && !json_present(j.get("input"))) return Unusable{"'input' is required", "input", {}};
    return {};
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The part
// ---------------------------------------------------------------------------------------------------------------------

Clients::Clients(Keeper& keeper, const Levels& levels, Board& board, Timers& timers, std::string file, double write_after, ClientsBook::Around around)
    : keeper_(keeper), levels_(levels), board_(board), book_(board, timers, std::move(file), write_after, std::move(around)), started_(static_cast<long long>(wall_now())) {
    for (const char* topic : kLive) board_.on_wanted(topic, [this](const std::string&, bool) { look_anew(); });
    board_.on_change({"engine"}, [this] { book_.others_changed(); });                                       // what those wait for who are not in the engine yet
}

Clients::~Clients() { stop(); }

void Clients::start() {
    book_.start();
    looker_ = std::thread([this] { tell_look(); });
}

void Clients::stop() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stopped_ = true;
    }
    look_.notify_all();
    if (looker_.joinable()) looker_.join();
    book_.write();
}

// An engine tells how it is going, second by second, only while somebody looks. It is told so on a thread of its own: neither the reader who has just come nor the one who tells of a new engine has to wait for that.
void Clients::look_anew() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        look_stale_ = true;
    }
    look_.notify_all();
}

void Clients::tell_look() {
    std::shared_ptr<EngineLink> told_to;
    bool told = false;
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        look_.wait(lock, [this] { return look_stale_ || stopped_; });
        if (stopped_) return;
        look_stale_ = false;
        const std::shared_ptr<EngineLink> to = link_;
        lock.unlock();
        if (to != told_to) told_to = to, told = false;        // a new one keeps still until it is told something else
        const bool on = std::any_of(std::begin(kLive), std::end(kLive), [this](const char* topic) { return board_.wanted(topic); });
        Engine::Reply r;
        if (to && on != told && ask_engine_at(to->port(), to->key(), "/v1/look", on ? "{\"on\":true}" : "{\"on\":false}", 5000, r)) told = on;
        lock.lock();
    }
}

void Clients::set_rules(const Rules& r) {
    const std::lock_guard<std::mutex> lock(mu_);
    rules_ = r;
}

Clients::Rules Clients::rules() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return rules_;
}

void Clients::engine_ready(const Level& level, const Engine& engine) {
    const auto fresh = std::make_shared<EngineLink>(engine.port(), engine.key());
    {
        const std::lock_guard<std::mutex> lock(mu_);
        link_ = fresh;
        serves_ = level.id;
        gone_port_ = 0;
    }
    book_.engine_ready(level);
    look_anew();
    fresh->prepare();
}

void Clients::engine_says(const Json& report) {
    if (const Json* l = report.get("loaded")) {
        const std::lock_guard<std::mutex> lock(mu_);
        loaded_ = *l;
    }
    if (report.get("ends"))
        if (const std::shared_ptr<EngineLink> l = link()) l->close();
    book_.report(report);
}

void Clients::engine_gone() {
    std::shared_ptr<EngineLink> old;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        old = std::move(link_);
        link_.reset();
        if (old) gone_port_ = old->port();
    }
    gone_.notify_all();
    if (old) old->close();
    book_.engine_gone();
}

bool Clients::serves(const std::optional<Level>& named) const {
    const std::lock_guard<std::mutex> lock(mu_);
    return link_ && (!named || named->id == serves_);
}

std::shared_ptr<EngineLink> Clients::link() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return link_;
}

std::shared_ptr<EngineLink> Clients::link_to(int port, const std::string& key) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (link_ && link_->port() == port && link_->key() == key) return link_;
    return std::make_shared<EngineLink>(port, key);           // (its word that it is ready has not come here yet)
}

bool Clients::has_gone(int port, double most) {
    std::unique_lock<std::mutex> lock(mu_);
    return gone_.wait_for(lock, std::chrono::duration<double>(most), [&] { return gone_port_ == port; });
}

std::string Clients::client_of(const HttpRequest& req) const {
    const std::string title = req.header("x-title");
    return counted_client(title.empty() ? req.header("x-openrouter-title") : title, req.header("user-agent"));
}

std::vector<Route> Clients::routes() {
    std::vector<Route> r;
    const auto post = [&](const char* path, Forms api, bool listed) { r.push_back({"POST", path, Right::Use, [this, api, listed](Asked& a) { ask(a, api, listed); }, true}); };
    post("/v1/chat/completions", "chat", true);
    post("/v1/completions", "completions", true);
    post("/v1/responses", "responses", true);
    post("/v1/messages", "messages", true);
    post("/v1/embeddings", "embeddings", true);
    post("/v1/messages/count_tokens", "messages", false);
    r.push_back({"GET", "/v1/responses/*", Right::Use, [](Asked& a) { a.refuse(404, "not_found", "This server keeps no responses (stateless): send the whole conversation to POST /v1/responses."); }, false});
    for (const char* path : {"/tokenize", "/detokenize"}) r.push_back({"POST", path, Right::Use, [this](Asked& a) { look(a); }, true});
    for (const char* path : {"/props", "/slots", "/metrics"}) r.push_back({"GET", path, Right::Use, [this](Asked& a) { look(a); }, false});
    for (const char* path : {"/v1/models", "/v1/models/*"}) r.push_back({"GET", path, Right::Use, [this](Asked& a) { models(a); }, false});
    for (const char* path : {"/health", "/v1/health"}) r.push_back({"GET", path, Right::Open, [this](Asked& a) { health(a); }, false});
    for (const char* path : {"/status", "/v1/status"}) r.push_back({"GET", path, Right::Use, [this](Asked& a) { status(a); }, false});
    r.push_back({"POST", "/v1/answer_now", Right::Use, [this](Asked& a) { answer_now(a); }, false});
    r.push_back({"POST", "/v1/requests/cancel", Right::Manage, [this](Asked& a) { cancel(a); }, false});
    r.push_back({"POST", "/v1/prompt_cache/clear", Right::Manage, [this](Asked& a) { forget(a); }, false});
    r.push_back({"POST", "/v1/vram", Right::Manage, [this](Asked& a) { give_back(a); }, false});
    r.push_back({"GET", "/v1/requests", Right::Manage, [this](Asked& a) { book_.list(a); }, false});
    r.push_back({"GET", "/v1/requests/*", Right::Manage, [this](Asked& a) { book_.one(a); }, false});
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// A request for the model
// ---------------------------------------------------------------------------------------------------------------------

struct Clients::Running {
    std::mutex mu;
    Keeper::Place* place = nullptr;                           // while it waits
    Relay* relay = nullptr;                                   // while the engine has it
    bool gone = false, cancelled = false;

    void leaves() {                                           // its client has closed the connection
        const std::lock_guard<std::mutex> lock(mu);
        gone = true;
        if (place) place->leave();
        if (relay) relay->left();
    }
    std::pair<std::string, std::string> why() {               // what it waits for, in a word and in a sentence; empty: it does not
        const std::lock_guard<std::mutex> lock(mu);
        return place ? place->why() : std::pair<std::string, std::string>();
    }
    void cancel() {                                           // somebody does not want it to wait any longer
        const std::lock_guard<std::mutex> lock(mu);
        cancelled = true;
        if (place) place->leave();
    }
    void cut() {                                              // it was told to end, and has not: its connections are closed
        const std::lock_guard<std::mutex> lock(mu);
        if (relay) relay->cut();
    }
    bool only_cancelled() {                                   // and its client is still there
        const std::lock_guard<std::mutex> lock(mu);
        return cancelled && !gone;
    }
    bool holds(Keeper::Place* p, Relay* r) {                  // what the three above reach from now on; false: its client has gone already
        const std::lock_guard<std::mutex> lock(mu);
        place = p, relay = r;
        return !gone && !cancelled;
    }
};

void Clients::ask(Asked& a, Forms api, bool listed) {
    a.answered = true;
    const Rules rule = rules();
    Wish w;
    read_wish(a.req.body, w.model, w.stream);
    const std::string client = client_of(a.req);
    Levels::Meaning means;
    if (!w.model.empty()) {
        means = levels_.meaning(w.model, true);
        if (!means.no.empty() && !levels_.looked()) levels_.looked(kFirstLook), means = levels_.meaning(w.model, true);
    }
    std::optional<Level> named = means.level;
    if (!means.no.empty()) {                                  // one that requests may not load is there for them when somebody has loaded it. Where nothing can answer at all, the keeper says why
        const std::optional<Level> there = keeper_.status().model;
        if (there && (means.level ? *means.level == *there : there->family == means.family)) named = there, means.no.clear();
        else if (!there && !levels_.usual(true)) means.no.clear();
    }
    const std::shared_ptr<Running> run = std::make_shared<Running>();
    const bool more_than_a_name = !means.preset.empty();      // a preset behind it: "qwen4-35b:Coding"
    std::vector<std::string> words;
    const std::string with = more_than_a_name && named && preset && preset(named->family, means.preset, words) ? means.preset : std::string();

    uint64_t n = 0;
    size_t in_front = 0;
    if (listed) {
        in_front = book_.queued();
        ClientsBook::Coming c;
        c.client = client, c.api = api, c.device = a.who.device, c.asked = w.model, c.preset = with, c.test = !a.req.header("x-bfuzed-test").empty();
        c.cancel = [run] { run->cancel(); };
        c.why = [run] { return run->why(); };
        n = book_.come(std::move(c));
    }
    bool begun = false;                                       // the head of a stream has gone out
    const auto refuse = [&](int status, const std::string& code, const std::string& message, int retry_after) {
        if (begun) {
            a.conn.send(api_error_event(api, status, code, message));
            return;
        }
        std::string head = "Cache-Control: no-store\r\n";
        if (retry_after > 0) head += "Retry-After: " + std::to_string(retry_after) + "\r\n";
        else if (status == 499 || status == 502) head += kDoNotRepeat;
        a.conn.send(json_response(status, api_error(api, status, code, message), a.cors, head));
    };
    const auto refused = [&](int status, const std::string& code, const std::string& message, int retry_after = 0) {
        refuse(status, code, message, retry_after);
        if (n) book_.refused(n, code, message, status);
    };
    const auto cancelled = [&] {
        const Event e = cancelled_here();
        refuse(e.status, e.code, e.text, 0);
        if (n) book_.cancelled(n);
    };

    if (!means.no.empty()) return refused(404, "model_not_found", means.no);                               // never another level in its place
    if (!serves(named)) {                                     // it would have a model loaded: not for something that is refused then
        if (const std::optional<Unusable> no = unusable(api, a.req.body)) {
            a.conn.send(json_response(400, api_error(api, 400, no->code, no->message, no->param), a.cors, "Cache-Control: no-store\r\n"));
            if (n) book_.refused(n, no->code, no->message, 400);
            return;
        }
    }
    if (rule.strict_names && !w.model.empty() && !named) return refused(404, "model_not_found", "The model '" + w.model + "' does not exist.");
    if (in_front >= rule.queue_max) return refused(503, "queue_full", std::to_string(in_front) + (in_front == 1 ? " request is" : " requests are") + " queued already.", 1);

    // The way to the engine takes the words of the preset along.
    Relay::Way way;
    way.target = a.path + (a.req.query.empty() ? "" : "?" + a.req.query);
    way.number = n;
    way.local = a.who.local;
    way.to_client = a.cors;
    if (!with.empty()) way.to_engine = std::string(kWordsHeader) + ": " + json_text(words) + "\r\n";
    else if (more_than_a_name && n) console::say("#%llu%s: preset '%s' not found, ignored\n", static_cast<unsigned long long>(n), console::left_out(client.empty() ? client : " " + client), means.preset.c_str());

    // The client may leave at any moment. In the usual case, when nobody waits for anything, that is looked after once the request is on its way.
    struct Watch {
        Conn& conn;
        const std::shared_ptr<Running>& run;
        bool on = false;
        void begin() {
            if (!std::exchange(on, true)) conn.on_gone([r = run] { r->leaves(); });
        }
        ~Watch() {
            if (on) conn.on_gone({});
        }
    } watch{a.conn, run};

    Relay relay(a.req, a.conn);
    for (int tries = 0;; ++tries) {
        const std::unique_ptr<Keeper::Place> place = keeper_.line_up({w.model, client, a.who.local && !a.req.header("x-bfuzed-alone").empty()});
        struct Reach {                                        // nobody reaches the place or the relay any more when they go
            Running& run;
            ~Reach() { run.holds(nullptr, nullptr); }
        } reach{*run};
        Keeper::Place::Is is = place->wait(0.0);
        if (is == Keeper::Place::Is::Waits) {
            run->holds(place.get(), nullptr);
            watch.begin();
            while (is == Keeper::Place::Is::Waits) {
                if (w.stream) {
                    if (!a.conn.send((begun ? "" : kStreamHead + a.cors + "Connection: close\r\n\r\n") + std::string(": keep-alive\n\n"))) place->leave();
                    begun = true;
                }
                is = place->wait(w.stream ? kSign : kLongest);
            }
        }
        if (is == Keeper::Place::Is::Refused) {
            if (place->status) return refused(place->status, place->code, place->message, place->retry_after);
            if (run->only_cancelled()) return cancelled();
            if (n) book_.left(n);
            return;
        }

        if (n) book_.passes(n, place->level, !more_than_a_name && (w.model.empty() || (named && *named == place->level) || means.family == place->level.family));
        place->on_cut([run] { run->cut(); });
        relay.begins = [p = place.get()] { p->begun(); };
        if (tries) place->begun();                            // there is no third try
        const std::shared_ptr<EngineLink> link = link_to(place->port, place->key);
        way.begun = begun;
        Relay::End end = Relay::End::Gone;
        relay.on_its_way = [&watch] { watch.begin(); };
        if (run->holds(nullptr, &relay)) end = relay.run(*link, way);
        else if (run->only_cancelled()) return cancelled();   // in the very moment in which its turn came
        run->holds(nullptr, nullptr);
        switch (end) {
            case Relay::End::Whole:
                if (n) book_.answered(n, relay.status());
                break;
            case Relay::End::Gone:
                if (n) book_.left(n);
                break;
            case Relay::End::Refused:                         // the engine's own words, as an event
                if (same(api, "messages")) {
                    a.conn.send("event: error\ndata: " + relay.error() + "\n\n");
                } else {
                    Json j;
                    std::string err;
                    const Json* const e = json_parse(relay.error(), j, err) ? j.get("error") : nullptr;
                    const auto part = [&](const char* key) { const Json* v = e ? e->get(key) : nullptr; return v && v->is_str() ? v->s : std::string(); };
                    a.conn.send(api_error_event(api, relay.status(), part("code"), part("message")));
                }
                if (n) book_.answered(n, relay.status());
                break;
            case Relay::End::CutOff:                          // half a reply must not look like a whole one
                if (relay.was_cut()) {
                    const Event e = cancelled_here();
                    if (relay.stream()) a.conn.send(api_error_event(api, e.status, e.code, e.text, relay.id()));
                    if (n) book_.cancelled(n);
                    break;
                }
                if (relay.stream()) a.conn.send(api_error_event(api, 502, "engine_ended", "The engine stopped unexpectedly. This reply is not complete.", relay.id()));
                if (n) book_.cut_off(n);
                has_gone(link->port(), kNotices);             // it goes with its engine: so the keeper counts it
                break;
            case Relay::End::Nothing:
                if (relay.was_cut()) {
                    cancelled();
                    break;
                }
                // The engine has ended before it did anything for this request: that must not be the client's trouble. Another one is asked, once.
                if (tries == 0 && has_gone(link->port(), kNotices)) {
                    if (n) book_.waits_again(n);
                    continue;
                }
                refuse(502, "engine_ended", "The engine stopped unexpectedly.", 0);
                if (n) book_.cut_off(n);
                break;
        }
        link->prepare();                                      // for the next one
        return;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Looking
// ---------------------------------------------------------------------------------------------------------------------

// To the engine that is there, past everything that waits.
void Clients::look(Asked& a) {
    if (a.path == "/metrics" && !rules().metrics) return a.refuse(404, "metrics_off", "Metrics are off. They are turned on in the settings of the API, or with --metrics.");
    if (const std::shared_ptr<EngineLink> l = link()) {
        Relay relay(a.req, a.conn);
        Relay::Way way;
        way.target = a.path + (a.req.query.empty() ? "" : "?" + a.req.query);
        way.local = a.who.local;
        way.to_client = a.cors;
        const Relay::End end = relay.run(*l, way);
        if (end != Relay::End::Nothing) return void(a.answered = true);
    }
    if (a.path == "/slots") return a.reply("[]");
    a.refuse(503, "not_loaded", kNoEngine);
}

// A model by one of its names. The fields are those of the engine's own list; `title`: for people, "Qwen 4 35B BFuzed6.59"; `state`: "loaded", "loading", "unloaded".
std::string Clients::model_row(const Level& l, const std::string& id, const std::string& title, const char* state) const {
    int context = l.context;
    bool vision = l.vision, video = false;
    if (same(state, "loaded")) {
        const std::lock_guard<std::mutex> lock(mu_);
        double n = 0.0;
        if (json_number(loaded_.get("context"), n)) context = static_cast<int>(n);
        json_bool(loaded_.get("vision"), vision), json_bool(loaded_.get("video"), video);
    }
    const Raw length{context > 0 ? std::to_string(context) : "null"};
    JsonArray input;
    input("text");
    if (vision) input("image");
    if (vision && video) input("video");
    return JsonObject()("id", id)("title", title)("object", "model")("created", started_)("owned_by", product_slug())("max_model_len", length)("context_length", length)
                       ("architecture", JsonObject()("input_modalities", input)("output_modalities", JsonArray()("text")))("status", JsonObject()("value", state)).str();
}

void Clients::models(Asked& a) {
    levels_.looked(kFirstLook);                               // a program that starts with the computer asks before the folders have been looked through
    const Keeper::Status s = keeper_.status();
    const Rules rule = rules();
    const auto state = [&](const Level& l) { return !s.model || !(*s.model == l) ? "unloaded" : s.loaded ? "loaded" : s.state == "loading" ? "loading" : "unloaded"; };
    // What a request may ask for. Where it cannot change the model, only the one that answers; where nothing is loaded for it, only what is there.
    std::vector<Level> all;
    for (const Level& l : levels_.all()) {
        const bool here = s.model && *s.model == l && (s.loaded || s.state == "loading");
        if (here) all.insert(all.begin(), l);
        else if (l.ready && l.by_request && rule.may_load) all.push_back(l);
    }
    const bool one_only = !rule.may_change || (!rule.may_load && !all.empty());
    if (one_only && all.size() > 1) {
        const std::optional<Level> u = s.loaded || s.state == "loading" ? s.model : levels_.usual(true);
        std::erase_if(all, [&](const Level& l) { return u && !(l == *u); });
    }
    JsonArray list;
    std::vector<std::string> named;
    const auto add = [&](const Level& l, const std::string& id, const std::string& title) {
        if (id.empty() || std::find(named.begin(), named.end(), id) != named.end()) return;
        named.push_back(id);
        list(Raw{model_row(l, id, title, state(l))});
    };
    const auto stands_for = [&](const Level& l) {             // the level that the name of its model means now
        const std::optional<Level> m = s.model && s.model->family == l.family ? s.model : levels_.meaning(l.family, true).level;
        return m && std::find(all.begin(), all.end(), *m) != all.end() ? *m : l;
    };
    for (size_t i = 0; i < all.size(); ++i) {                 // by model: its official name, one that the user has given to it, then each level
        const Level& l = all[i];
        if (std::any_of(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(i), [&](const Level& x) { return x.family == l.family; })) continue;
        const Level now = stands_for(l);
        add(now, l.model_api(), l.name), add(now, l.api_name, l.name);
        for (const Level& x : all)
            if (x.family == l.family) add(x, x.api, x.title());
    }
    for (const Level& l : all) add(l, l.nick, l.title());
    if (a.rest.empty()) return a.reply(JsonObject()("object", "list")("data", list));
    const Levels::Meaning means = levels_.meaning(a.rest, true);
    const std::string behind = means.preset.empty() ? "" : ":" + means.preset;
    const auto same = [](const std::string& x, const std::string& y) { return !x.empty() && names::plain(x) == names::plain(y); };
    for (const Level& l : all) {
        if (!means.family.empty() && l.family == means.family) return a.reply(model_row(stands_for(l), (same(l.api_name, a.rest) ? l.api_name : l.model_api()) + behind, l.name, state(stands_for(l))));
        if (means.family.empty() && means.level && l == *means.level) return a.reply(model_row(l, (same(l.nick, a.rest) ? l.nick : l.api) + behind, l.title(), state(l)));
    }
    a.refuse(404, "model_not_found", means.no.empty() ? "The model '" + a.rest + "' does not exist." : means.no);
}

// Whether a request would be answered: 200, also when it would have to load a model first.
void Clients::health(Asked& a) {
    const Keeper::Status s = keeper_.status();
    if (s.state == "loading" || s.state == "unloading") return a.reply("{\"status\":\"loading\"}", 503, "Retry-After: 5\r\n");
    if (s.state == "paused" || s.state == "none" || s.state == "updating") return a.reply(JsonObject()("status", s.state), 503);
    if (s.state == "failed") {                                // an engine that has stopped is started by the next request; a model that did not load is not
        Json j;
        std::string err;
        const Json* const f = json_parse(s.json, j, err) ? j.get("failed") : nullptr;
        const Json* const again = f ? f->get("again") : nullptr;
        if (again && again->is_str() && again->s != "request") return a.reply(JsonObject()("status", "failed")("error", s.why), 503);
    }
    if (!s.loaded && !rules().may_load) return a.reply("{\"status\":\"unloaded\"}", 503);
    a.reply("{\"status\":\"ok\"}");
}

void Clients::status(Asked& a) {
    if (const std::shared_ptr<EngineLink> l = link()) {
        Relay relay(a.req, a.conn);
        Relay::Way way;
        way.target = "/v1/status";
        way.to_client = a.cors;
        if (relay.run(*l, way) != Relay::End::Nothing) return void(a.answered = true);
    }
    const Keeper::Status s = keeper_.status();
    a.reply(JsonObject()("service", product_slug())("version", kProductVersion)("state", s.state)("model", s.model ? Raw{json_text(s.model->in_api())} : Raw{"null"})("loaded", false)
                        ("queue", JsonObject()("waiting", s.queued)("max", rules().queue_max)("blocked_by", nullptr))("uptime_s", static_cast<long long>(wall_now()) - started_));
}

// ---------------------------------------------------------------------------------------------------------------------
// Requests that run
// ---------------------------------------------------------------------------------------------------------------------

void Clients::cancel(Asked& a) {
    Engine::Reply r;
    if (a.flag("all")) {
        const Keeper::Status s = keeper_.status();
        book_.cancel_waiting();
        keeper_.ask_engine("/v1/requests/cancel", "{\"all\":true}", 5000, r);
        return a.reply(JsonObject()("status", "stopping")("requests", s.running + s.queued));
    }
    uint64_t n = 0;
    const std::string id = a.text("id");
    if (book_.cancel(id, n) || (n && keeper_.ask_engine("/v1/requests/cancel", JsonObject()("id", n).str(), 5000, r) && r.status == 200)) return a.reply("{\"status\":\"stopping\"}");
    a.refuse(404, "unknown_request", id.empty() ? "Say which request: {\"id\": \"r12\"}, or {\"all\": true}." : "There is no such request any more.");
}

// "id": the name of the list, "r12"; "request_id": the id of its response, or the one that the client has sent with it.
void Clients::answer_now(Asked& a) {
    Engine::Reply r;
    const std::string id = a.text("id");
    Json body = a.body;
    if (!id.empty()) std::erase_if(body.o, [](const auto& m) { return m.first == "id" || m.first == "request_id"; }), body.o.emplace_back("request_id", *a.body.get("id"));
    if (!keeper_.ask_engine("/v1/answer_now", json_dumps(body), 5000, r)) return a.refuse(404, "unknown_request", "There is no such request any more.");
    a.reply(r.body, r.status);
}

// ---------------------------------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------------------------------

void Clients::forget(Asked& a) {
    Engine::Reply r;
    if (keeper_.ask_engine("/v1/prompt_cache/clear", json_dumps(a.body), 60000, r)) return a.reply(r.body, r.status);     // (it deletes files: a drive can take its time)
    a.reply(JsonObject()("ram", 0)("drive", a.flag("drive") && forget_on_drive ? forget_on_drive() : uint64_t{0}));
}

void Clients::give_back(Asked& a) {
    Engine::Reply r;
    if (!keeper_.ask_engine("/v1/vram", json_dumps(a.body), 10000, r)) return a.refuse(409, "not_loaded", "No model is loaded.");
    a.reply(r.body, r.status);
}

}  // namespace bfuzed
