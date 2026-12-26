#pragma once
// The API for programs, as they reach it: which model a request means, its place in the line, the way to the engine and back, and what a client is told when that is not possible, in the form of the API it speaks.
// The engine answers; what it says goes on as it is, byte for byte.
//
//   A name that means a model on this computer gets that model, when requests may load it; any other name is answered by the model that is there. No request ever fails because of a name, unless the user wants it so.
//   While a model loads, or another one has its turn, a request waits. A streamed one gets the head of its answer at once and a sign of life every ten seconds.
//   Looking (the list of models, health, status, metrics) never loads a model and never counts as use.
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "server/clients_book.hpp"
#include "server/clients_relay.hpp"
#include "server/keeper.hpp"
#include "server/levels.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class Clients : public Module {
public:
    struct Rules {
        size_t queue_max = 64;                                // requests that may wait for their turn; one more is refused
        bool strict_names = false;                            // a name that means no model on this computer is refused
        bool may_load = true, may_change = true;              // as the keeper has them: what the list of models may promise
        bool metrics = false;                                 // GET /metrics answers
    };
    // `file`, `write_after`: of the book of requests.
    Clients(Keeper& keeper, const Levels& levels, Board& board, Timers& timers, std::string file, double write_after, ClientsBook::Around around);
    ~Clients() override;

    ClientsBook& book() { return book_; }
    void set_rules(const Rules& r);
    void turned_away(const HttpRequest& req, const Caller& who, const Denied& why) { book_.turned_away(req, who, why, client_of(req), address ? address() : std::string()); }
    std::vector<std::string> running() const { return book_.running(); }                       // what the engine works on, in words
    // The words of the engine's command line for a request that names a preset ("Qwen 4 35B:Coding"): what counts at once is different for it. False: there is no such preset.
    std::function<bool(const std::string& family, const std::string& preset, std::vector<std::string>& words)> preset;
    // Deletes the conversations that lie on the drive, while no engine has them open; how many bytes that were.
    std::function<uint64_t()> forget_on_drive;
    std::function<std::string()> address;                     // of this server, as programs of this computer reach it

    // ---- told by the keeper (Keeper::Told) ----
    void engine_ready(const Level& level, const Engine& engine);
    void engine_says(const Json& report);
    void engine_gone();

    std::vector<Route> routes() override;
    void start() override;
    void stop() override;

private:
    struct Running;                                           // a request, as long as its thread looks after it
    struct Wish { std::string model, preset; bool stream = false; };                          // what stands in its body
    using Forms = const char*;                                // the API it speaks: "chat", "completions", "responses", "messages", "embeddings"

    void ask(Asked& a, Forms api, bool listed);               // a request for the model
    void look(Asked& a);                                      // one that only the engine can answer, and that never loads one
    void models(Asked& a);
    void health(Asked& a);
    void status(Asked& a);
    void cancel(Asked& a);
    void answer_now(Asked& a);
    void forget(Asked& a);                                    // the conversations in the prompt cache
    void give_back(Asked& a);                                 // memory of the card
    bool serves(const std::optional<Level>& named) const;     // the engine that is there answers a request for this level, or for none
    std::shared_ptr<EngineLink> link() const;
    std::shared_ptr<EngineLink> link_to(int port, const std::string& key);
    bool has_gone(int port, double most);                     // waits until the keeper knows that the engine at this port has ended
    Rules rules() const;
    std::string client_of(const HttpRequest& req) const;
    std::string model_row(const Level& l, const std::string& id, const std::string& title, const char* state) const;
    void look_anew();                                         // somebody has begun to look, or nobody does any more, or there is a new engine
    void tell_look();                                         // the thread that tells the engine

    Keeper& keeper_;
    const Levels& levels_;
    Board& board_;
    ClientsBook book_;
    const long long started_;

    mutable std::mutex mu_;
    std::condition_variable gone_;
    Rules rules_;
    std::shared_ptr<EngineLink> link_;                        // to the engine that serves; null: none does
    std::string serves_;                                      // the level that it has
    Json loaded_;                                             // what it said when it was ready
    int gone_port_ = 0;                                       // of the engine that has ended last
    std::condition_variable look_;
    bool look_stale_ = false, stopped_ = false;
    std::thread looker_;
};

// What a client is told when something went wrong, in the form that its API has for it: as the body of an answer, or as an event of a stream that has begun already.
std::string api_error(const char* api, int status, const std::string& code, const std::string& message, const std::string& param = {});      // param: the field it is about, where the API has a place for it
std::string api_error_event(const char* api, int status, const std::string& code, const std::string& message, const std::string& id = {});
// The members "model" and "stream" of a request, without reading the rest of it: a body can hold many megabytes of pictures. What is no JSON object has neither.
void read_wish(std::string_view body, std::string& model, bool& stream);

}  // namespace bfuzed
