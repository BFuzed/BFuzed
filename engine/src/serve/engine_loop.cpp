#include "serve/engine_loop.hpp"
#include "util/clean_text.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <vector>

namespace bfuzed {
namespace { const char* const kStopping = "the server is stopping"; }

void EngineLoop::run() {
    // A step can take long (a solo generation runs until another request arrives): the port publishes the status itself while it runs.
    // (metrics_.queue_depth stays what the last look at the queue saw: the arrival probe compares the queue with it.)
    std::unordered_map<uint64_t, std::shared_ptr<Job>> active;
    std::shared_ptr<Job> entering;   // the one the port is taking now: its whole prompt may be read before it is among the active ones
    const auto publish = [&](bool rests) {
        PortInfo now = port_.info();
        for (const SlotRow& r : now.slot_rows) {
            if (!r.busy) continue;
            const auto it = active.find(r.job);
            const std::shared_ptr<Job> job = it != active.end() ? it->second : entering && entering->gen.id == r.job ? entering : nullptr;
            if (job && job->assembler) job->assembler->read(r.known_tokens, r.read_tokens);
        }
        metrics_.set_port(now);
        if (metrics_.details_wanted() || rests) metrics_.set_details(port_.memory(), port_.health());
    };
    port_.set_progress([&] { publish(false); });
    port_.set_stop([this] { return stop_.load(); });
    port_.set_wake([this] { queue_.wake(); });
    // The port cannot go on (its card is gone): the loop ends, and what has not written a word yet is given back, so that the server in front asks the next engine.
    const auto lost = [this] { return !port_.lost().empty(); };
    std::vector<JobEnd> finished;
    unsigned long long answered = 0;
    // An admit failed because the running requests hold the memory it needs: nothing is offered again until one of them has finished.
    bool hold = false;
    // Nothing runs and the queue's first requests wait for memory the machine may free (page-locked RAM: other programs, the RAM pool's copies): the
    // port says when to ask again (admit_check), and the loop waits for that or for a new request instead of asking without a pause.
    bool stalled = false;
    auto close_job = [&](const JobEnd& end) {
        auto it = active.find(end.id);
        if (it == active.end()) return;
        if (end.retry) {   // the port could not give the request its memory and nothing of it was sent: it waits at the head of the queue
            std::shared_ptr<Job> back = it->second;
            active.erase(it);
            back->assembler->mark_waiting();
            queue_.push_front(std::move(back));
            ++metrics_.admit_requeued;
            hold = true;
            return;
        }
        Job& j = *it->second;
        JobEnd e = end;
        if (e.prompt_tokens == 0) e.prompt_tokens = static_cast<int>(j.gen.prompt.size());
        if (e.failed && is_internal(e.err) && e.err.find("out of memory") == std::string::npos && e.err.compare(0, 16, "internal error: ") != 0) e.err.insert(0, "internal error: ");
        j.assembler->finish(e);
        metrics_.prompt_tokens += static_cast<uint64_t>(e.prompt_tokens);
        metrics_.cached_tokens += static_cast<uint64_t>(e.cached_tokens);
        metrics_.generated_tokens += static_cast<uint64_t>(j.assembler->completion_tokens());
        if (e.cancelled) ++metrics_.cancelled;
        if (e.failed) ++metrics_.failed;
        const int read = e.prompt_tokens - e.cached_tokens, made = j.assembler->completion_tokens();
        const auto rate = [](int tokens, double ms) { return tokens > 0 && ms > 0 ? tokens * 1e3 / ms : 0.0; };
        if (!j.numbered) {                                    // else the server in front says it, who knows whose request it was
            const std::string speeds = console::speed_text(e.prompt_tokens, e.cached_tokens, rate(read, j.assembler->prompt_ms()), made, rate(made - 1, j.assembler->predicted_ms()));
            if (e.failed) console::problem("#%llu: 500, %s\n", ++answered, console::reason(e.err));
            else console::say("#%llu: %s%s\n", ++answered, e.cancelled ? "cancelled, " : "", console::ours(speeds));
        }
        active.erase(it);
    };
    // An embeddings request runs on the engine thread while no generation is active (it uses the engine's own sequence).
    const auto stop_embed = [&](Job& j) {
        ++metrics_.cancelled;
        j.events->push(cancelled_here());
    };
    const auto fail_embed = [&](Job& j, const std::string& why, bool again) {
        Event f;
        f.type = Event::Error;
        f.again = again;
        f.text = why;
        if (again && j.embed->card) j.embed->card->given_back();
        j.events->push(std::move(f));
    };
    auto run_embed = [&](Job& j) {
        const EmbedWork& w = *j.embed;
        int total = 0;
        for (const auto& text : w.inputs) total += static_cast<int>(text.size());
        if (w.card) w.card->started();
        EndInfo end;
        end.finish_reason = "stop";
        size_t done = 0;
        const auto go_on = [&](int read) {
            if (w.card) w.card->read(0, std::min(total, end.prompt_tokens + read));
            return !j.cancel.load() && !stop_.load();
        };
        const auto take = [&](std::vector<float>&& v) {
            end.prompt_tokens += static_cast<int>(w.inputs[done++].size());
            Event e;
            e.type = Event::Embedding;
            e.embedding = std::move(v);
            j.events->push(std::move(e));
        };
        std::string err;
        if (!port_.embed_all(w.inputs, w.pooling, take, go_on, err)) {
            ++metrics_.failed;
            return fail_embed(j, lost() ? port_.lost() : err, lost());
        }
        if (done < w.inputs.size()) return j.cancel.load() ? stop_embed(j) : fail_embed(j, kStopping, false);
        metrics_.prompt_tokens += static_cast<uint64_t>(end.prompt_tokens);
        Event f;
        f.type = Event::End;
        f.end = std::move(end);
        j.events->push(std::move(f));
    };
    // Moves queued jobs into the port. The queue is served in order, except that a request that fits is admitted past one that does not (a few
    // places deep, serve/admission.hpp); the request at the head says in the status why it waits.
    auto admit_queued = [&]() {
        using Clock = std::chrono::steady_clock;
        AdmitBlock head_block = AdmitBlock::None;
        while (!hold) {
            std::vector<AdmissionEntry> entries;
            std::vector<std::shared_ptr<Job>> cand;
            const auto now = Clock::now();
            const size_t window = static_cast<size_t>(std::max(1, policy_.lookahead));
            for (size_t i = 0; entries.size() < window;) {
                std::shared_ptr<Job> job = queue_.at(i);
                if (!job) break;
                if (job->cancel.load()) {   // the client left while it was queued, or somebody stopped it: its prompt is not read, and a client that is still there gets its end
                    queue_.erase_at(i);
                    if (job->embed) { stop_embed(*job); continue; }
                    ++metrics_.cancelled;
                    if (job->assembler) {
                        JobEnd e;
                        e.id = job->gen.id;
                        e.cancelled = true;
                        e.prompt_tokens = static_cast<int>(job->gen.prompt.size());
                        job->assembler->finish(e);
                    }
                    continue;
                }
                AdmissionEntry e;
                e.barrier = job->embed != nullptr;
                // an embeddings request runs on the engine's own sequence: only while nothing else does
                e.verdict = job->embed ? (active.empty() ? AdmitBlock::None : AdmitBlock::Slots) : port_.admit_check(job->gen);
                if (e.verdict == AdmitBlock::Vram || e.verdict == AdmitBlock::Ram) {
                    if (!job->memory_blocked) {
                        job->memory_blocked = true;
                        job->blocked_since = now;
                    }
                }
                e.passed = job->admit_passed;
                e.blocked_s = job->memory_blocked ? std::chrono::duration<double>(now - job->blocked_since).count() : 0.0;
                entries.push_back(e);
                cand.push_back(std::move(job));
                ++i;
            }
            const int pick = select_admission(entries, policy_, head_block);
            if (pick < 0) break;
            std::shared_ptr<Job> job = cand[static_cast<size_t>(pick)];
            if (job->embed) {
                queue_.erase_at(static_cast<size_t>(pick));
                run_embed(*job);
                continue;
            }
            std::string err;
            job->assembler->mark_start();
            entering = job;
            const bool taken = port_.admit(job->gen, err);
            entering.reset();
            if (!taken) {
                if (lost()) break;                            // it stays in the queue, and goes back with it
                if (port_.admit_retryable()) {   // it stays queued (a request that cannot get its memory waits; nothing of it was started)
                    job->assembler->mark_waiting();
                    if (!active.empty()) {       // the memory is held by requests that run: offered again when one of them has finished
                        hold = true;
                        head_block = pick == 0 ? AdmitBlock::Vram : head_block;
                    } else if (pick == 0) {      // nothing runs: the machine's RAM is short now; the port asks again in a moment
                        head_block = AdmitBlock::Ram;
                    }
                    break;
                }
                queue_.erase_at(static_cast<size_t>(pick));
                JobEnd e;
                e.id = job->gen.id;
                e.failed = true;
                e.err = err;
                active[e.id] = job;
                close_job(e);
                continue;
            }
            queue_.erase_at(static_cast<size_t>(pick));
            for (int j = 0; j < pick; ++j) {   // everything in front of it was passed
                ++cand[static_cast<size_t>(j)]->admit_passed;
                ++metrics_.admit_overtakes;
            }
            active[job->gen.id] = job;
        }
        if (hold && queue_.size() > 0 && head_block == AdmitBlock::None) head_block = AdmitBlock::Vram;
        metrics_.queue_blocked = queue_.size() > 0 ? static_cast<int>(head_block) : 0;
        stalled = active.empty() && queue_.size() > 0;
    };
    while (!stop_.load()) {
        if (active.empty()) hold = false;
        admit_queued();
        if (lost()) break;
        metrics_.queue_depth = static_cast<int>(queue_.size());
        for (auto& kv : active)
            if (kv.second->cancel.load()) port_.cancel(kv.first);
        if (active.empty()) {
            // Nothing runs. What the port has to do besides is done now, how things are is published, and then the thread sleeps until somebody wants something of it: a request, the end, a thread of the port,
            // whoever asks how things are. There is a clock only when the port wants one, or while a request waits for memory.
            if (metrics_.takes_let_go()) port_.let_go(), metrics_.let_go_done();
            const double again = port_.idle();
            if (lost()) break;
            publish(true);
            if (stalled) {
                queue_.wait(0.05, queue_.size());
                continue;
            }
            metrics_.rests(true);
            queue_.wait(again);
            metrics_.rests(false);
            continue;
        }
        finished.clear();
        const bool busy = port_.step(finished);
        bool freed = false;
        for (JobEnd& e : finished) {
            freed = freed || !e.retry;
            if (e.failed && lost()) e.again = true, e.err = port_.lost();
            close_job(e);
        }
        if (lost()) break;
        if (freed) hold = false;   // a request ended: its memory is back, offer the queue again
        if (!busy && finished.empty() && !active.empty()) {   // a port that is idle owns none of these jobs
            std::vector<uint64_t> ids;
            for (auto& kv : active) ids.push_back(kv.first);
            for (uint64_t id : ids) {
                JobEnd e;
                e.id = id;
                e.failed = true;
                e.err = "the engine dropped the request";
                close_job(e);
            }
        }
        publish(false);
    }
    // Stopping: nobody queues anything any more; the port gives up what it runs (these steps generate nothing), so its slots are as free as after any reply; and whatever ran or waited ends with
    // an error, so no connection waits for tokens that never come.
    const bool gone = lost();
    const std::string why = gone ? port_.lost() : kStopping;
    queue_.close();
    std::vector<uint64_t> running;
    for (auto& kv : active) running.push_back(kv.first);
    for (uint64_t id : running) port_.cancel(id);
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (bool busy = !gone && !running.empty(); busy && std::chrono::steady_clock::now() < give_up;) {
        finished.clear();
        busy = port_.step(finished);
    }
    port_.set_stop(nullptr);
    port_.set_progress(nullptr);
    port_.set_wake(nullptr);
    for (uint64_t id : running) {
        JobEnd e;
        e.id = id;
        e.failed = true;
        e.again = gone;
        e.err = why;
        close_job(e);
    }
    while (auto job = queue_.front()) {
        queue_.pop_front();
        if (job->embed) {
            fail_embed(*job, why, gone);
            continue;
        }
        JobEnd e;
        e.id = job->gen.id;
        e.failed = true;
        e.again = gone;
        e.err = why;
        job->assembler->mark_start();
        active[e.id] = job;
        close_job(e);
    }
}

}  // namespace bfuzed
