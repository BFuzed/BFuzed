#include "serve/live_requests.hpp"

namespace bfuzed {
std::shared_ptr<LiveRequests::Entry> LiveRequests::open(const std::string& id, const std::string& client_id, uint64_t number, std::vector<std::shared_ptr<ThinkControl>> choices) {
    auto e = std::make_shared<Entry>();
    e->id = id;
    e->client_id = client_id;
    if (number) e->server_id = "r" + std::to_string(number);
    e->choices = std::move(choices);
    std::lock_guard<std::mutex> lk(m_);
    live_[id] = e;
    return e;
}

void LiveRequests::close(const std::shared_ptr<Entry>& entry) {
    if (!entry) return;
    std::lock_guard<std::mutex> lk(m_);
    live_.erase(entry->id);
    for (const std::string* key : {&entry->id, &entry->client_id, &entry->server_id}) {
        if (key->empty()) continue;
        auto [it, fresh] = finished_.insert_or_assign(*key, entry->id);
        (void)it;
        if (fresh) finished_order_.push_back(*key);
    }
    while (finished_order_.size() > kFinishedKept) {
        finished_.erase(finished_order_.front());
        finished_order_.pop_front();
    }
}

LiveRequests::Outcome LiveRequests::answer_now(const std::string& request_id) {
    Outcome out;
    std::lock_guard<std::mutex> lk(m_);
    std::shared_ptr<Entry> found;
    if (auto it = live_.find(request_id); it != live_.end()) found = it->second;
    if (!found) {
        for (const auto& kv : live_)
            if (!request_id.empty() && (kv.second->client_id == request_id || kv.second->server_id == request_id)) { found = kv.second; break; }
    }
    if (!found) {
        if (auto it = finished_.find(request_id); it != finished_.end()) {
            out.status = 409;
            out.code = "not_thinking";
            out.state = "finished";
            out.request_id = it->second;
            out.message = "request " + it->second + " has finished";
        } else {
            out.status = 404;
            out.code = "unknown_request";
            out.request_id = request_id;
            out.message = "no running or recent request " + request_id;
        }
        return out;
    }
    out.request_id = found->id;
    bool any_open = false, any_queued = false, any_off = false;
    for (const auto& c : found->choices) {
        if (!c) continue;
        const ThinkPhase p = c->get();
        if (p == ThinkPhase::Queued || p == ThinkPhase::Thinking) {
            any_open = true;
            any_queued = any_queued || p == ThinkPhase::Queued;
        } else if (p == ThinkPhase::Off) {
            any_off = true;
        }
    }
    if (!any_open) {
        out.status = 409;
        out.code = "not_thinking";
        out.state = "answering";
        out.message = "request " + found->id + (any_off ? " runs with thinking off" : " is already answering");
        return out;
    }
    for (const auto& c : found->choices) {
        if (!c) continue;
        const ThinkPhase p = c->get();
        if (p == ThinkPhase::Queued || p == ThinkPhase::Thinking) c->answer_now.store(true, std::memory_order_relaxed);
    }
    out.status = 200;
    out.state = any_queued ? "queued" : "thinking";
    return out;
}

}  // namespace bfuzed
