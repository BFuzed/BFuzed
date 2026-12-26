#pragma once
// The OpenAI-compatible API: routing, request validation, response writers. Socket-free: it works on HttpRequest and Conn.
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "embed_pooling.hpp"
#include "memory/memory_contract.hpp"
#include "sampler.hpp"
#include "serve/chat_dialect.hpp"
#include "serve/http_types.hpp"
#include "serve/job.hpp"
#include "serve/request_handler.hpp"
#include "serve/live_requests.hpp"
#include "serve/metrics.hpp"
#include "serve/request_book.hpp"
#include "serve/thinking_budget.hpp"
#include "serve/media_service.hpp"
#include "tokenizer.hpp"

namespace bfuzed {
class DocumentService;

// The sampling seed of choice `index` (0-based) of a request with `n` > 1: choice 0 uses the request's seed itself (so it equals the same request
// with n = 1); choice i >= 1 uses the SplitMix64 output of the state seed + i * 0x9E3779B97F4A7C15.
inline uint64_t choice_seed(uint64_t seed, int index) {
    if (index <= 0) return seed;
    uint64_t z = seed + static_cast<uint64_t>(index) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct ServerOptions {
    const ChatDialect* dialect = &qwen4_dialect();   // the model's chat language, by the architecture its file names
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;                             // empty: no authentication
    std::vector<std::string> cors_origins;           // allowed origins when `*` is not used
    int queue_max = 64;
    bool metrics = false;
    // POST /v1/vram: asks the engine to give VRAM back (reserve_mib > 0: leave that much free) or to take it back (0: the default margin). Thread-safe; the
    // engine acts at its next quiet point. Null: the engine has no dynamic VRAM (the route answers 501).
    std::function<bool(int64_t reserve_mib, std::string& message)> vram_request;
    // POST /v1/shutdown (the server asks its engine before it ends it): the server stops taking requests, the conversations that hold a request slot and the
    // prompt cache's RAM tier are written to the disk tier within a bounded time, and the process exits. Null: the route answers 501.
    std::function<void()> shutdown_request;
    // For the server in front of this engine. Its options as this command line would make them: what of them can change while the server runs is taken over (ApiHandler::take).
    std::function<bool(const std::vector<std::string>& words, ServerOptions& fresh, std::string& err)> reread;
    // Forgets the conversations that are kept for later. Null: there is no prompt cache.
    std::function<void(bool in_ram, bool on_drive, uint64_t& ram_bytes, uint64_t& drive_bytes)> forget;
    std::string prompt_cache_dir;                    // the disk tier's folder; empty: the default (a prompt_cache folder next to the executable)
    MemSpec prompt_cache_disk;                       // given: the disk tier's size (GB, or a share of the drive's free space); not given: auto (run_server resolves it)
    bool prompt_cache_disk_off = false;              // no disk tier
    int prompt_cache_min_tokens = 8192;
    MemSpec prompt_cache_ram;                        // given: a fixed RAM budget for the RAM tier; not given: auto (run_server resolves it)
    bool prompt_cache_ram_off = false;               // no RAM tier
    int prompt_cache_ram_min_tokens = 2048;
    bool logprobs = true;                            // logprobs / top_logprobs; the engine must fill the rows of a job that asks for them
    std::shared_ptr<MediaService> vision;            // null: pictures and videos are refused
    std::shared_ptr<DocumentService> documents;      // null: document parts are refused
    bool lazy_tool_grammar = false;                  // tool_choice auto: constrain tool calls once the model starts one
    int max_seq = 4096;
    int default_max_tokens = 0;                      // <= 0: until the end of the context
    std::string model_id = "bfuzed";
    std::string owner = "bfuzed";
    std::string version = "0";
    std::string model_file;                          // file name only, reported by /props
    std::string drafter, kv, lora;                   // reported to the server in front: the draft model's name (empty: none), the form of the KV cache, the adapter's name (empty: none)
    std::vector<std::pair<std::string, std::string>> automatic;      // the same: options and what they came to, as JSON: {"max-seq", "32768"}
    SamplingParams default_sampling;                 // for a request that says nothing: what was set, or a file recommends
    struct Makers { bool temp = false, top_p = false, top_k = false, presence = false; } makers;            // where nobody has set anything the word of the model's makers counts, and it depends on whether a reply reasons
    SamplingParams sampling(bool reasons) const;     // both together
    bool client_sampling = true;                     // false: the sampling values that clients send are not used
    std::string system;                              // the system prompt of requests that bring none
    uint64_t process_seed = 0;                       // of every reply when `seed_given`, else the base of their seeds
    bool seed_given = false;
    int slots = 1;
    size_t max_body = 64u << 20;
    bool behind_server = false;                      // the server started this engine: the client's address comes from it, and it sends the CORS headers
    int keepalive_s = 10;
    EmbedPooling embd_pooling = EmbedPooling::Mean;   // which hidden row(s) make the vector of /v1/embeddings
    std::string effort;                              // how much the model thinks for a request that says nothing about it ("" : as its makers have it)
    int reasoning_budget_tokens = 0;                 // thinking budget of a request that names none (0: none)
    AnswerRoom answer_room;                          // output tokens a thinking reply keeps for its answer
};

// The API a generation request arrived on.
enum class Dialect { Chat, Completions, Responses, Messages, CountTokens };

struct ApiError {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string code;
    std::string param;
    std::string message;
    std::string state;       // POST /v1/answer_now: what the request is doing
};

class Reporter;

class ApiHandler : public RequestHandler {
public:
    ApiHandler(const ServerOptions& opt, const BpeTokenizer& tok, JobQueue& queue, Metrics& metrics);
    // Answers one request on `conn`. Blocks while a generation runs (the connection thread is the one that waits).
    void handle(const HttpRequest& req, Conn& conn) override;
    // The options as they are now. Those that the server can change while requests run are read through this.
    ServerOptions options() const {
        const std::lock_guard<std::mutex> lock(live_options_);
        return opt_;
    }
    // As they are now, but for what the server in front has sent along for this request alone: the values of a preset that its client has named.
    ServerOptions options_for(const HttpRequest& req) const;
    // Takes over what can change while the server runs: the sampling and the lengths a request gets when it names none, the model's name, the length of the queue.
    void take(const ServerOptions& fresh);
    RequestBook& book() { return book_; }
    void set_reporter(Reporter* r) { reporter_ = r; }        // who tells the server in front how things are; before the first request

private:
    bool authorized(const HttpRequest& req) const;
    std::string cors_lines(const HttpRequest& req) const;
    void send_json(Conn& c, const HttpRequest& req, int code, const std::string& body, const std::string& extra = {}) const;
    void send_error(Conn& c, const HttpRequest& req, const ApiError& e, const std::string& extra = {}) const;
    std::string new_id(const char* prefix);
    uint64_t next_seed(const ServerOptions& o);              // of a request that brings none

    std::string input_modalities() const;
    void handle_models(const HttpRequest& req, Conn& c);
    void handle_props(const HttpRequest& req, Conn& c);
    void handle_metrics(const HttpRequest& req, Conn& c);
    void handle_vram(const HttpRequest& req, Conn& c);
    void handle_shutdown(const HttpRequest& req, Conn& c);
    void handle_status(const HttpRequest& req, Conn& c);
    void handle_slots(const HttpRequest& req, Conn& c);
    std::string model_row() const;
    void handle_tokenize(const HttpRequest& req, Conn& c, bool detokenize);
    void handle_generation(const HttpRequest& req, Conn& c, Dialect d);
    void handle_embeddings(const HttpRequest& req, Conn& c);
    void handle_answer_now(const HttpRequest& req, Conn& c);
    // for the server in front of this engine (inner_api.cpp)
    bool handle_inner(const HttpRequest& req, Conn& c);      // false: not one of its routes

    uint64_t number_of(const HttpRequest& req) const;        // by which the server knows the request; 0: it came directly

    mutable std::mutex live_options_;
    ServerOptions opt_;
    const ChatDialect& lang_;                        // *opt_.dialect
    const BpeTokenizer& tok_;
    JobQueue& queue_;
    Metrics& metrics_;
    std::atomic<uint64_t> counter_{1};
    LiveRequests live_;                              // running requests, for POST /v1/answer_now
    RequestBook book_;
    Reporter* reporter_ = nullptr;
    int32_t think_close_ = -1;                       // the token that ends the thinking
    std::vector<int32_t> wrap_up_;                   // the tokens that close a thinking that reached its budget
    uint64_t id_seed_;
    long long started_;
};

// True for loopback host names / addresses.
bool is_loopback_host(const std::string& host);

// What the engine's API and the server share.
bool request_authorized(const HttpRequest& req, const std::string& api_key);
std::string cors_header_lines(const HttpRequest& req, const std::string& host, const std::string& api_key, const std::vector<std::string>& origins);
const char* http_status_text(int code);
// A request that changes the server's state (load, unload, VRAM) must be JSON from this server's own page or a trusted origin, so that a page of
// another site cannot drive it. 0 when allowed, else the HTTP status of the refusal (415, 403, 413 or 400) with its message in `message`.
// `check_origin` false: another process already checked it (an engine behind the server).
int control_request_refusal(const HttpRequest& req, const std::vector<std::string>& trusted_origins, bool check_origin, const char* what, std::string& message);
// A complete JSON response (`cors` and `extra` are header lines ending in CRLF).
std::string json_response(int code, const std::string& body, const std::string& cors, const std::string& extra = {});

}  // namespace bfuzed
