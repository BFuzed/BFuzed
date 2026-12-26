#pragma once
// The generation requests that are running, and the last ones that finished, so that POST /v1/answer_now can find a request by the id of its
// response or by the id the client sent with it.
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "serve/budget_guard.hpp"

namespace bfuzed {
class LiveRequests {
public:
    // How many finished ids are remembered (the oldest are forgotten first).
    static constexpr size_t kFinishedKept = 1024;

    struct Entry {
        std::string id;                                       // the response id (also the X-Request-Id)
        std::string client_id;                                // the client's x-client-request-id (may be empty)
        std::string server_id;                                // "r12" (may be empty)
        std::vector<std::shared_ptr<ThinkControl>> choices;   // one per choice of the request (n)
    };

    // What the answer-now route reports.
    struct Outcome {
        int status = 200;
        std::string request_id;   // the response id of the request found
        std::string state;        // "thinking" | "queued" on success; on a refusal what the request is doing ("answering", "finished")
        std::string code;         // refusals: not_thinking | unknown_request
        std::string message;
    };

    // Registers a running request; a request with the same id is replaced. `number`: by which the server in front knows it, which may name it as "r12"; 0: none.
    std::shared_ptr<Entry> open(const std::string& id, const std::string& client_id, uint64_t number, std::vector<std::shared_ptr<ThinkControl>> choices);
    // The request has ended (null: nothing to do). Its ids stay known as finished.
    void close(const std::shared_ptr<Entry>& entry);
    // Asks the request named by a response id or a client id to stop thinking and answer.
    Outcome answer_now(const std::string& request_id);

private:
    std::mutex m_;
    std::map<std::string, std::shared_ptr<Entry>> live_;   // by response id
    std::map<std::string, std::string> finished_;          // id or client id -> response id
    std::deque<std::string> finished_order_;               // the keys of finished_, oldest first
};

}  // namespace bfuzed
