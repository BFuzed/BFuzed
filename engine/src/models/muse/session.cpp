#include "models/muse/session.hpp"

namespace bfuzed::muse {
std::unique_ptr<Session> Session::make(std::shared_ptr<Window> w, int64_t context, std::string& err, KvForms global) {
    std::unique_ptr<Session> p(new Session);
    p->w_ = std::move(w);
    if (context < 1 || context > kMaxContext) { err = "a context of " + std::to_string(context) + " tokens: the model takes 1 to " + std::to_string(kMaxContext); return nullptr; }
    if (cudaMalloc(&p->state_, sizeof(WindowState)) != cudaSuccess) { p->state_ = nullptr; err = "no VRAM for a conversation"; return nullptr; }
    if (!p->kv_.open(context, p->w_->model().stages(), err, global)) return nullptr;

    p->set_state({});
    return p->w_->check(err) ? std::move(p) : nullptr;
}

Session::~Session() {
    if (w_) w_->forget(reinterpret_cast<uint64_t>(this));
    if (state_) cudaFree(state_);
}

bool Session::window(int rows, int64_t last, bool head, std::string& err) {
    WindowCall c;
    c.rows = rows;
    c.last = last;
    c.head = head;
    c.kv = &kv_;
    c.stage = [&](int32_t* tokens, int32_t* pos, cudaStream_t s) { launch_stage(state_, drafts_, rows, tokens, pos, s); };
    c.bind = reinterpret_cast<uint64_t>(this);
    return w_->run(c, err);
}

bool Session::tree_window(int rows, int64_t last, std::string& err) {
    WindowCall c;
    c.rows = rows;
    c.last = last;
    c.kv = &kv_;
    c.ways = true;
    c.stage = [&](int32_t* tokens, int32_t* pos, cudaStream_t s) { launch_stage_tree(state_, tree_, rows, tokens, pos, w_->way(), s); };
    c.bind = reinterpret_cast<uint64_t>(this);
    return w_->run(c, err);
}

}  // namespace bfuzed::muse
