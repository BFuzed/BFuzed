#include "models/muse/batch_port.hpp"

#include "dense/on_card.hpp"
#include "serve/token_guard.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <emmintrin.h>
#include <exception>
#include <numeric>
#include <utility>

namespace bfuzed::muse {
namespace {
constexpr int kAhead = 3;                                     // windows and chunks a card has to do, where their rows do not depend on the drafts before them
constexpr int kOwnRows = 32;                                  // rows of a window that replies keep when prompts want some
constexpr int kLeastRoom = 8;                                 // rows of a window that prompts get, if need be in place of the newest replies' rows
constexpr int kBesideRows = 512;                              // of a chunk while others wait for their next window
constexpr int kPlainWindows = 8;                             // without drafts, until the contexts give their memory back;
constexpr int kNewContext = 64;                               // and so many more after they came back, for an empty context makes poor drafts
constexpr int64_t kShared = 1024;                             // tokens of a common beginning that are worth a point of their own
constexpr size_t kIndexed = 4096;                            // tokens of a conversation that join its index at a time: a fraction of a millisecond
constexpr double kBetter = 1.03;                             // so much more than the drafter's rows copied drafts have to bring
constexpr float kUnsure = 0.85f;                             // the drafter's chance for its first draft, below which a long repeat may say something else
constexpr double kPatience = 0.3;                             // seconds a window may have waited when it gets its names; the card waits for kHostLimit

}  // namespace

BatchPort::~BatchPort() {
    std::string err;
    while (batch_ && batch_->under_way())
        if (!(batch_->open() ? batch_->run({}, err) : batch_->finish(err))) break;
    for (const dense::Stage& s : cards_) {                    // nothing uses the memory any more that goes now
        const dense::OnCard on(s.device);
        cudaDeviceSynchronize();
    }
}

std::unique_ptr<BatchPort> BatchPort::make(std::shared_ptr<Model> m, const BatchPortConfig& c, std::string& err) {
    std::unique_ptr<BatchPort> made(new BatchPort);
    BatchPort& p = *made;
    p.model_ = std::move(m);
    p.cards_ = p.model_->stages();
    p.c_ = c;
    p.ring_ = (kWindow + std::max(c.prompt_rows, dense::kMaxRows) + 95) / 96 * 96;                                  // whole tiles of the prompt attention's keys
    const int tree = c.drafter ? tree_rows_of(c.tree_rows, p.model_->info().level) : 0;
    p.tree_ = tree ? std::clamp(tree, dense::kRows, kTreeRows) : 0;
    p.block_ = std::max(kBlock, p.tree_);
    if (!c.drafter) p.c_.copies = 0;
    p.lead_ = (p.c_.copies ? dense::kMaxRows : p.block_) + kBlock;
    p.most_ = std::clamp(c.drafter ? std::max(c.slots * dense::kRows, p.block_) : round_rows(c.slots), dense::kRows, dense::kMaxRows);
    WindowConfig wc;
    wc.rows = p.most_;
    wc.taps = static_cast<bool>(c.drafter);
    wc.banks = static_cast<int>(p.cards_.size());
    const std::shared_ptr<Window> w = Window::make(p.model_, wc, err);
    PromptConfig pc;
    pc.rows = c.prompt_rows;
    pc.tap_rows = c.drafter ? c.prompt_rows / 2 : 0;
    pc.window = w.get();
    pc.fast = c.fast_prompt;
    if (!w || (pc.rows && !(p.path_ = PromptPath::make(p.model_, pc, err))) || !(p.batch_ = Batch::make(w, c.slots, c.context, p.ring_, p.tree_ > 0, err, c.kv))) return nullptr;
    p.batch_->set_prompt_path(p.path_.get());
    std::vector<cudaStream_t> streams;
    for (const dense::Stage& s : p.cards_) streams.push_back(w->stream_on(s.device));
    if (!(p.parked_ = Parked::make(p.cards_, streams, {p.ring_ - kWindow, c.slots, c.ram_floor}, err))) return nullptr;
    if (c.drafter) {
        if (!(p.drafter_ = c.drafter(*p.batch_, err))) return nullptr;
        p.batch_->set_drafter(p.drafter_.get());
        p.contexts_ = true;
        if (c.slots > 1 && c.costs.window[1] == 0) {
            const int n = std::min(c.slots, kPassRows / kRowStep);                    // a draft writes its own rows beside the context, so an empty one needs memory too
            bool ok = true;
            for (int i = 0; i < n; ++i) ok = ok && p.drafter_->back(i, p.lead_, err);
            if (!ok || !p.batch_->measure(p.c_.costs, p.most_, err)) return nullptr;
            for (int i = 0; i < n; ++i) p.drafter_->give_back(i);
        }
    }
    const Model* part = p.model_.get();
    for (size_t i = 0; i < p.cards_.size(); ++i, part = part->next().get()) {
        const dense::OnCard on(p.cards_[i].device);
        CardFree free;
        card_free(free);
        const uint64_t room = room_for_conversations(free, part->info().less, c.keep), taken = i ? 0 : c.spare;
        p.room_[i] = c.pieces ? c.pieces : room > taken ? static_cast<int64_t>((room - taken) / static_cast<uint64_t>(KvCache::kPiece)) : 0;
    }
    if (!p.pieces_of(kWindow + kSpareCells).within(p.room_)) { err = "No VRAM is left for a conversation\nOptions: close other GPU programs | a shorter --ctx-size | --kv int8 | a smaller level"; return nullptr; }
    while (!p.pieces_of(p.c_.context + kSpareCells).within(p.room_)) p.c_.context -= 256;   // one alone can always go on to the end of its context
    p.whole_room_ = p.room_;
    for (size_t i = 0; i < p.cards_.size(); ++i)
        p.card_.push_back({std::make_unique<CardRoom>(i, [&p, i] {
            char line[96];
            std::snprintf(line, sizeof line, "conversations hold %.2f GB of card %d and have room for %.2f GB", static_cast<double>((p.room_[i] - room_now(p.book_, p.room_)[i]) * KvCache::kPiece) / 1e9, p.cards_[i].device,
                          static_cast<double>(p.room_[i] * KvCache::kPiece) / 1e9);
            return std::string(line);
        }, c.card)});
    p.book_.resize(static_cast<size_t>(c.slots));
    p.seat_.resize(static_cast<size_t>(c.slots));
    p.c_.scrub.activity = &p.activity_;
    p.c_.scrub.wake = [&p] { p.waker_(); };
    p.scrub_ = WeightScrub::begin(p.model_, p.drafter_ ? p.drafter_->weights() : nullptr, p.c_.scrub);
    p.after_.begin(p.cards_, [&p] { p.waker_(); });
    return made;
}

double BatchPort::idle() {
    collect(), mind_cards(), make_way();
    if (activity_.working()) {
        for (const dense::Stage& s : cards_) {
            const dense::OnCard on(s.device);
            cudaDeviceSynchronize();
        }
        activity_.rest();
    }
    after_.go_on(scrub_.get());
    bool waits = false;                                       // a conversation that could give its memory to another program
    for (size_t i = 0; i < seat_.size(); ++i) waits = waits || (seat_[i].state != Seat::Taken && book_[i].held != Pieces{});
    double again = -1;
    for (size_t i = 0; i < cards_.size(); ++i)
        if (waits || room_[i] != whole_room_[i])
            if (const double s = card_[i].room->again(); s >= 0) again = again < 0 ? s : std::min(again, s);
    return again;
}

Pieces BatchPort::pieces_of(int64_t positions) const {
    Pieces p{};
    for (size_t i = 0; i < cards_.size(); ++i) p[i] = KvCache::pieces(positions, cards_[i].first, cards_[i].last, c_.kv, ring_);
    if (contexts_) p[0] += drafter_->pieces(positions);       // they lie on the main card
    return p;
}

// The slot that holds the most of the prompt, also while windows of its last request still run: the new rows come after theirs. Else an empty one, else the oldest.
int BatchPort::seat_for(const std::vector<int32_t>& prompt, const PromptShape& shape, Held::Start& start) const {
    int best = -1;
    start = {};
    for (size_t i = 0; i < seat_.size(); ++i) {
        const Seat& s = seat_[i];
        if (s.state == Seat::Taken) continue;
        const Held::Start x = s.held.start(prompt, shape, ring_ - kWindow);
        if (s.state == Seat::Closing && x.from < 1) continue;
        if (best < 0 || x.from > start.from || (x.from == start.from && s.turn < seat_[static_cast<size_t>(best)].turn)) best = static_cast<int>(i), start = x;
    }
    return best;
}

void BatchPort::keep(size_t slot) {
    Seat& s = seat_[slot];
    parked_->store(s.held, batch_->kv(static_cast<int>(slot)));
    parked_->wait(s.held);
    s.held = Held{};
}

void BatchPort::keep_all() {
    if (!after_.lost().empty()) return;                       // what the cards hold is worth nothing any more
    std::string err;
    for (size_t i = 0; i < seat_.size(); ++i) {
        if (seat_[i].state == Seat::Taken) continue;
        while (!batch_->quiet(static_cast<int>(i)) && batch_->healthy(err)) _mm_pause();
        keep(i);
    }
}

bool BatchPort::settle(Live& l) {
    Seat& s = seat_[static_cast<size_t>(l.slot)];
    const KvCache& kv = batch_->kv(l.slot);
    if (l.cells == Live::Waits) {
        if (batch_->in_flight(l.slot) || batch_->done() < l.before || !parked_->ready(s.held)) return false;         // the request before it still uses the slot
        if (l.stored) keep(static_cast<size_t>(l.slot));
        else if (s.held.parted(l.start)) {                    // two conversations with the same beginning: neither may be there for the third one
            parked_->store(s.held, kv);
            if (const int64_t at = Held::beginning(l.start.common); l.start.point < 0 && at >= std::max(kShared, s.held.brought) && at + ring_ - kWindow >= s.held.reached) parked_->store_shared(l.key, at, kv);
        }
        l.cells = Live::Comes;
        if (!l.stored) {
            s.held.go_on(l.start, l.shape);
            if (l.start.point >= 0) parked_->restore(s.held, kv);
        }
    }
    if (l.stored) {
        if (!grow(l, l.n + lead_)) return false;
        l.start = {};
        if (parked_->load(l.key, l.stored, s.held, kv)) l.start = {l.stored, 0, l.stored};                           // else it is gone: the prompt is read from its start
        l.stored = 0;
        s.held.go_on(l.start, l.shape);
    }
    if (l.cells == Live::Comes) {
        if (!parked_->ready(s.held)) return false;
        if (l.start.point >= 0) batch_->forget_drafts(l.slot);                                                       // the drafter's context lies behind the place, or belongs to somebody else
        begin_reading(l);
    }
    return true;
}

// The slot holds what the prompt goes on from.
void BatchPort::begin_reading(Live& l) {
    l.cells = Live::Settled;
    l.cached = l.read = l.start.from;
    l.reached = seat_[static_cast<size_t>(l.slot)].held.reached;
    l.pictures = std::make_unique<PromptPictures>(l.job.media.get(), l.read);
    l.chunks = path_ ? l.shape.chunks : l.read;
}

// A prompt that begins like another one, further than it can go on from: whoever reads that beginning next stores it.
void BatchPort::find_twins(Live& l) {
    if (!parked_->cache()) return;
    const int64_t least = std::max<int64_t>(std::max(l.start.from, l.stored) + kShared, parked_->cache()->min_tokens());
    const auto common = [&](const std::vector<int32_t>& t) { return Held::beginning(std::mismatch(t.begin(), t.end(), l.key.begin(), l.key.end()).first - t.begin()); };
    for (const auto& o : live_) {
        const int64_t at = std::min({common(o->key), place_at(o->shape.chunks), place_at(l.shape.chunks)});
        if (at < least || o->running || !here(*o) || std::max(o->start.from, o->stored) >= at || o->read >= at || (o->share && o->share != at)) continue;
        o->share = at, l.look = true;                         // it is still being read
        return;
    }
    for (const auto& o : live_) l.share = std::max(l.share, common(o->key));
    for (const Seat& s : seat_) if (s.state != Seat::Taken) l.share = std::max(l.share, common(s.held.tokens));
    l.share = std::min(l.share, place_at(l.shape.chunks));
    if (l.share < least) l.share = 0;
}

// When there is no RAM for one more: a conversation with two gives up the older one, else the one that has waited longest for its next turn its only one.
void BatchPort::mark(Seat& s, const KvCache& kv) {
    while (!parked_->mark(s.held, kv)) {
        Seat* from = nullptr;
        for (Seat& o : seat_) {
            const size_t n = o.held.points.size();
            if (&o == &s || n < (o.state == Seat::Free ? 1u : 2u)) continue;
            if (!from || n > from->held.points.size() || (n == from->held.points.size() && o.turn < from->turn)) from = &o;
        }
        if (!from) return;
        from->held.points.erase(from->held.points.begin());
    }
}

AdmitBlock BatchPort::admit_check(const GenJob& job) const {
    Held::Start start;
    if (seat_for(job.media ? job.media->key(job.prompt) : job.prompt, shape_of(static_cast<int64_t>(job.prompt.size()), job.media.get()), start) < 0) return AdmitBlock::Slots;
    if (std::any_of(live_.begin(), live_.end(), [](const auto& l) { return l->leaving || l->away; })) return AdmitBlock::Vram;   // they come first
    const Pieces need = pieces_of(static_cast<int64_t>(job.prompt.size()) + c_.reserve);
    return need.within(room_to_promise(book_, room_)) || live_.empty() ? AdmitBlock::None : AdmitBlock::Vram;
}

bool BatchPort::admit(GenJob job, std::string& err) {
    const int64_t n = static_cast<int64_t>(job.prompt.size());
    if (job.media && !path_) { err = "images are read in chunks, and this engine reads its prompts by windows"; return false; }
    if (n < 1 || n > c_.context) { err = "the prompt has " + console::grouped(n) + " tokens, the context " + console::grouped(c_.context) + ". Start with a larger --ctx-size."; return false; }
    for (const int32_t t : job.prompt)
        if (t < 0 || t >= kVocab) { err = "token " + std::to_string(t) + " is not in the vocabulary"; return false; }
    if (!activity_.working() && !after_.go_on(scrub_.get())) { err = after_.lost(); return false; }
    collect();
    activity_.work();
    auto l = std::make_unique<Live>();
    l->key = job.media ? job.media->key(job.prompt) : job.prompt;
    l->shape = shape_of(n, job.media.get());
    int at = seat_for(l->key, l->shape, l->start);
    if (at < 0) { err = "every slot is busy"; return false; }
    if (const int64_t stored = parked_->find(l->key, l->shape); stored > l->start.from) {
        Held::Start none;
        const int empty = seat_for({}, {}, none);             // not the slot that holds less of it: another prompt may go on there
        if (empty >= 0) at = empty, l->start = none, l->stored = stored;
    }
    find_twins(*l);
    if (c_.copies) l->repeats = std::make_unique<Repeats>(c_.copies);
    const size_t slot = static_cast<size_t>(at);
    l->job = std::move(job);
    l->slot = at;
    l->before = batch_->last(at);
    l->n = n;
    l->pos = n - 1;
    l->since = Clock::now();
    hits_ += l->start.from > 0;
    seat_[slot].state = Seat::Taken;
    if (Held& h = seat_[slot].held; !l->stored && l->start.point < 0 && !(parked_->cache() && h.parted(l->start))) {      // its rows can come right behind those of the request before it
        h.go_on(l->start, l->shape);
        begin_reading(*l);
    }
    book_[slot].running = true;
    book_[slot].promised = least(pieces_of(n + c_.reserve), room_);
    if (live_.empty()) rate_from_ = {};
    live_.push_back(std::move(l));
    return true;
}

void BatchPort::cancel(uint64_t id) {
    for (auto& l : live_)
        if (l->job.id == id) l->ended = l->cancelled = true;
}

// ---- what the card has decided

void BatchPort::take(Live& l, const Batch::Record& r) {
    const Clock::time_point now = Clock::now();
    if (l.pos == l.n - 1 && r.out.n_keep) prefill_tps_ = static_cast<double>(l.n - l.cached) / std::chrono::duration<double>(now - l.since).count();
    l.pos += r.out.n_keep;
    const Live::Hope hope = l.hopes.empty() ? Live::Hope{} : std::move(l.hopes.front());
    if (!l.hopes.empty()) l.hopes.pop_front();
    const int before = l.emitted;
    for (int j = 0; j < r.out.n_keep && !l.ended; ++j) {
        const int32_t t = j < kTreeWay ? r.out.tokens[j] : j + 1 < r.out.n_keep ? hope.copy[static_cast<size_t>(j)] : r.out.next_anchor;                                   // AcceptJoint::keep
        if (std::find(l.job.stop_ids, l.job.stop_ids + l.job.n_stop, t) != l.job.stop_ids + l.job.n_stop) { l.ended = l.hit_stop = true; break; }
        if (l.job.max_new < 1) { l.ended = true; break; }
        if (l.job.guard) l.job.guard->observe(t);
        l.key.push_back(t);
        l.out.push_back(t);
        if (l.job.logprob_top >= 0) logprob_row_from_record(r.logprobs + static_cast<size_t>(j) * kLogprobStride, l.job.logprob_top, l.lp.emplace_back());
        ++stats_.tokens;
        if (++l.emitted >= l.job.max_new) l.ended = true;
    }
    if (hope.drafts > 0) l.drafted += static_cast<uint64_t>(hope.drafts), l.kept += static_cast<uint64_t>(std::clamp(l.emitted - before, 0, std::max(static_cast<int>(r.out.n_keep) - 1, 0)));
    if (hope.rows > 1 && !l.ended) {                          // not of a window that the reply's end cut short
        const auto count = [&](int draft, double likely, double kept) {
            likely_[static_cast<size_t>(draft)] = 0.998 * likely_[static_cast<size_t>(draft)] + likely;
            kept_[static_cast<size_t>(draft)] = 0.998 * kept_[static_cast<size_t>(draft)] + kept;
        };
        if (hope.tree) count(kTree, std::accumulate(hope.kept.begin(), hope.kept.begin() + hope.rows - 1, 0.0), r.out.n_keep - 1);
        else for (int j = 0; j + 1 < hope.rows; ++j) count(j, hope.kept[static_cast<size_t>(j)], r.out.n_keep > j + 1);
    }
    if (!hope.copy.empty()) {
        const int kept = r.out.n_keep - 1;
        if (!l.ended) l.repeats->learn(hope.match, kept, kept < static_cast<int>(hope.copy.size()));
        stats_.copies_kept += static_cast<uint64_t>(kept);
    }
    // the speed of all replies together, from the first token on after a time without any
    if (rate_from_ == Clock::time_point{}) rate_from_ = now, rated_ = stats_.tokens;
    const double sec = std::chrono::duration<double>(now - rate_from_).count();
    if (sec > 0.5 || (sec > 0 && l.ended && live_.size() == 1)) decode_tps_ = static_cast<double>(stats_.tokens - rated_) / sec, rate_from_ = now, rated_ = stats_.tokens;
}

bool BatchPort::collect() {
    bool any = false;
    Batch::Record r;
    for (auto& l : live_) {
        for (; batch_->next(l->slot, r); any = true)
            if (l->running) take(*l, r);                      // else it is one of the request before
        if (l->repeats && !l->ended) l->repeats->read(l->key, kIndexed);
        const DraftOut* const d = batch_->drafts(l->slot);
        if (!l->running || !d || d->seq == l->drafts) continue;
        l->drafts = d->seq;
        Chances& c = l->chances;
        c.block = l->block;
        float all = 1, least = 1;
        for (size_t j = 0; j < kDrafts; ++j) {
            const bool there = static_cast<int>(j) + 1 < l->block;
            if (there) l->said[j] = all *= std::clamp(d->conf[j], 0.f, 1.f), least = std::min(least, all * static_cast<float>(trust(static_cast<int>(j))));
            else l->said[j] = 0;
            c.kept[j] = there ? least : 0.f;
            c.path[j] = there ? least : c.path[j - 1] * std::pow(least, 1.f / static_cast<float>(l->block - 1));
        }
        if (l->tree)
            for (size_t j = 0; j < l->said.size(); ++j) l->said[j] = d->chance[j], c.kept[j] = d->chance[j] * static_cast<float>(trust(kTree));
        l->usual.lean(c, 0.1f);
    }
    if (chunk_ && batch_->done() >= chunk_) {
        double running = 0, reading = 0;
        for (const auto& l : live_) (l->running ? running : reading) += here(*l);
        rest_until_ = Clock::now() + std::chrono::microseconds(static_cast<int64_t>(batch_->milliseconds(chunk_) * 1e3 * (reading > running ? running / reading : 1.0)));
        chunk_ = 0;
    }
    for (size_t i = 0; i < seat_.size(); ++i) {
        const int slot = static_cast<int>(i);
        if (seat_[i].state != Seat::Closing) continue;
        while (batch_->next(slot, r)) any = true;
        if (!batch_->in_flight(slot) && !batch_->under_way(slot) && batch_->quiet(slot)) seat_[i].state = Seat::Free;
    }
    return any;
}

void BatchPort::deliver() {
    for (auto& l : live_) {
        if (!l->out.empty() && !l->cancelled) {
            std::vector<int32_t> out;
            std::vector<LogprobRow> lp;
            out.swap(l->out);
            lp.swap(l->lp);
            if (l->job.sink && !l->job.sink->on_tokens(out.data(), static_cast<int>(out.size()), lp.empty() ? nullptr : lp.data())) l->ended = true;
        }
        if (l->job.cancel && l->job.cancel->load()) l->ended = l->cancelled = true;
    }
    if (publish_ && Clock::now() - published_ > std::chrono::milliseconds(500)) published_ = Clock::now(), publish_();
}

void BatchPort::leave(std::vector<JobEnd>& finished) {
    for (auto it = live_.begin(); it != live_.end();) {
        Live& l = **it;
        if (!l.ended) { ++it; continue; }
        const size_t slot = static_cast<size_t>(l.slot);
        JobEnd e;
        e.id = l.job.id;
        e.hit_stop = l.hit_stop;
        e.cancelled = l.cancelled;
        e.failed = l.failed;
        e.err = l.err;
        e.prompt_tokens = static_cast<int>(l.n);
        e.cached_tokens = static_cast<int>(l.cached);
        e.completion_tokens = l.emitted;
        e.drafted = l.drafted, e.kept = l.kept;
        finished.push_back(std::move(e));
        check_cells(*model_, c_.kv, dropped_);
        book_[slot].running = false;
        Seat& s = seat_[slot];
        if (l.failed || l.away) {
            s.held = Held{};
        } else if (l.cells == Live::Settled) {                // else the slot holds what it held
            l.key.resize(std::min(l.key.size(), static_cast<size_t>(computed(l))));                                           // the last chosen token has no row yet
            s.held.tokens = std::move(l.key);
            s.held.reached = l.reached;
        }
        s.state = Seat::Closing;
        s.turn = ++turns_;
        it = live_.erase(it);
    }
}

void BatchPort::fail_all(const std::string& err) {
    for (auto& l : live_) l->ended = l->failed = true, l->err = err;
}

// ---- what the card does next

int BatchPort::most_rows(const Live& l) const {
    const int rows = batch_->rows_in_flight(l.slot);
    const int64_t bound = l.pos + rows;
    if (!l.running || !here(l) || batch_->under_way(l.slot) || batch_->crowded(l.slot) || !backed(l, bound + lead_)) return 0;
    if (l.job.guard && l.job.guard->lazy() && rows && !l.job.guard->idle(rows + kBlock)) return 0;                    // it has to see every token before it acts
    // The card ends a reply at its budget by itself; every window under way brings one token at least.
    return static_cast<int>(std::max<int64_t>(0, std::min<int64_t>({l.tree ? tree_ : l.block, std::max(l.job.max_new, 1) - l.emitted - batch_->in_flight(l.slot), c_.context - bound})));
}

// The drafter's first draft and the copy's have to be the same, unless the repeat is long and the drafter unsure of it.
int BatchPort::copies(Live& l, int rows) const {
    const int n = l.repeats && rows > 1 ? std::min({l.repeats->offer(), rows - 1, batch_->widest(l.slot) - 1}) : 0;
    if (n < 1) return 0;
    const DraftOut* const d = l.fresh ? batch_->drafts(l.slot) : nullptr;
    const bool known = d && d->seq == l.drafts;
    if (known && d->token[0] != l.repeats->token()[0] && (l.repeats->match() < Repeats::kLong || d->conf[0] >= kUnsure)) return 0;
    const Chances& c = known ? l.chances : l.usual;
    return l.repeats->expect(n) > kBetter * (1 + std::accumulate(c.kept.begin(), c.kept.begin() + std::min(rows, kTreeRows) - 1, 0.0)) ? n : 0;
}

int BatchPort::copies_alone(Live& l) const {
    const int64_t bound = l.pos + batch_->rows_in_flight(l.slot);
    const int most = static_cast<int>(std::min<int64_t>({l.repeats->offer(), batch_->widest(l.slot) - 1, most_ - 1, std::max(l.job.max_new, 1) - l.emitted - 1, c_.context - bound - 1}));
    if (most < 1 || c_.costs.window[1] == 0) return 0;
    double rate = 0;
    const int n = l.repeats->best(c_.costs, most, rate);
    const int rows = l.tree ? tree_ : kBlock;
    const double usual = 1 + std::accumulate(l.usual.kept.begin(), l.usual.kept.begin() + rows - 1, 0.0);
    return rate > kBetter * usual / (c_.costs.window[static_cast<size_t>(round_rows(rows) / kRowStep)] + c_.costs.context + c_.costs.drafts(1, kBlock)) ? n : 0;
}

int64_t BatchPort::unread(const Live& l) const {
    return l.running || !here(l) || l.cells != Live::Settled || l.look || (l.share && l.read == l.share) || !backed(l, l.n + lead_) ? 0 : l.n - 1 - l.read;
}

void BatchPort::divide() {
    const int banks = batch_->banks();
    std::vector<Chances> usual;
    for (const auto& l : live_)
        if (l->running && here(*l)) usual.push_back(l->usual);
    if (banks < 2 || usual.size() < 2 || c_.windows) { shares_ = c_.windows ? std::clamp(c_.windows, 1, banks) : banks, divided_ = 0; return; }
    if (usual.size() == divided_ && stats_.windows < weigh_at_) return;
    divided_ = usual.size(), weigh_at_ = stats_.windows + 16;
    shares_ = windows_for(usual, c_.costs, plan_, banks, most_, shares_);
}

// The oldest ones first. Over several cards: no more than this window's share of all that run, so the ones under way with it have as much to do.
std::vector<BatchPort::Live*> BatchPort::ready(int64_t keys) {
    std::vector<Live*> run;
    size_t all = 0;
    const size_t windows = static_cast<size_t>(shares_);
    for (auto& l : live_) {
        const int most = most_rows(*l);
        all += most || (l->running && !l->ended && batch_->under_way(l->slot));
        if (most && l->pos + batch_->rows_in_flight(l->slot) + block_ <= keys) l->chances.most = most, run.push_back(l.get());
    }
    run.resize(std::min(run.size(), (all + windows - 1) / windows));
    return run;
}

void BatchPort::drop(size_t slot) {
    parked_->wait(seat_[slot].held);
    batch_->kv(static_cast<int>(slot)).give_back();
    if (drafter_) drafter_->give_back(static_cast<int>(slot));
    book_[slot].held = {};
    seat_[slot].turn = 0;
    seat_[slot].backed = 0;
}

bool BatchPort::drop_waiting() {
    size_t oldest = book_.size();
    for (size_t i = 0; i < book_.size(); ++i)
        if (seat_[i].state == Seat::Free && book_[i].held != Pieces{} && (oldest == book_.size() || seat_[i].turn < seat_[oldest].turn)) oldest = i;
    if (oldest == book_.size()) return false;
    keep(oldest);
    drop(oldest);
    return true;
}

// Conversations that wait owe what the rule asks for. Those that run may take what is free, down to the least that windows need: a reply that stands still for long is worse than a card with little left. When the room
// has become smaller, it grows again only if that is worth it, so that nobody comes and goes with every little change.
void BatchPort::mind_cards() {
    constexpr int64_t kWorth = (128 << 20) / KvCache::kPiece;
    for (size_t i = 0; i < cards_.size(); ++i) {
        const dense::OnCard on(cards_[i].device);
        CardRoom& c = *card_[i].room;
        const int64_t wants = c.wants(static_cast<uint64_t>((whole_room_[i] - room_[i]) * KvCache::kPiece)) / KvCache::kPiece;
        if (!c.looked()) continue;
        if (wants > 0) card_[i].owed = wants;
        const int64_t may = room_[i] - room_now(book_, room_)[i] + c.spare() / KvCache::kPiece;                      // hold in all
        room_[i] = std::clamp<int64_t>(may < room_[i] ? may : std::max(room_[i], may - kWorth), 0, whole_room_[i]);
    }
}

void BatchPort::make_way() {
    for (size_t i = 0; i < cards_.size(); ++i) {
        const int64_t owed = std::exchange(card_[i].owed, 0), before = room_now(book_, room_)[i];
        if (!owed) continue;
        const Clock::time_point t0 = Clock::now();
        int64_t gave = 0;
        while (gave < owed && drop_waiting()) gave = room_now(book_, room_)[i] - before;
        if (gave) card_[i].room->did(gave * KvCache::kPiece, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
}

bool BatchPort::alone(const Live& l) const {
    for (size_t i = 0; i < book_.size(); ++i)
        if (static_cast<int>(i) != l.slot && book_[i].held != Pieces{}) return false;
    return &l == live_.front().get();
}

// Memory for the cells of `positions` positions, as far as the books and the cards have it. Conversations that only wait for a next turn give theirs first, the oldest one ahead.
bool BatchPort::grow(Live& l, int64_t positions) {
    if (backed(l, positions)) return true;
    KvCache& kv = batch_->kv(l.slot);
    Book& b = book_[static_cast<size_t>(l.slot)];
    positions = std::min(positions, c_.context + kSpareCells);
    const Pieces want = pieces_of(positions);
    while (!(want - b.held).within(room_now(book_, alone(l) ? whole_room_ : room_)))
        if (!drop_waiting()) return false;
    if (Clock::now() < full_until_) return false;
    std::string err;
    const bool ok = kv.back(positions, err) && (!contexts_ || drafter_->back(l.slot, positions, err));
    if (ok) seat_[static_cast<size_t>(l.slot)].backed = positions;
    for (size_t i = 0; i < cards_.size(); ++i) b.held[i] = kv.pieces_on(i) + (drafter_ && !i ? drafter_->held(l.slot) : 0);
    if (!ok) full_until_ = Clock::now() + std::chrono::milliseconds(250);   // the books had it, the card has not: another program took it, and may give it back
    return ok;
}

// Between two windows, none waiting on the card. Oldest first: whoever cannot grow makes the newest one leave, itself if nobody is newer. Those in RAM return when there is room for
// them and their promise.
bool BatchPort::move(std::string& err) {
    const auto newest = [&]() -> Live* {                      // null: there is only the oldest one, and it stays
        Live *oldest = nullptr, *last = nullptr;
        for (auto& l : live_)
            if (!l->ended) oldest = oldest ? oldest : l.get(), last = l->away ? last : l.get();
        return last == oldest ? nullptr : last;
    };
    bool leaving = false, away = false, waiting = false, reading = false;
    make_way();
    for (auto& l : live_) {
        if (!l->leaving || batch_->in_flight(l->slot) || batch_->under_way(l->slot) || !batch_->quiet(l->slot)) continue;
        if (l->cells == Live::Settled) {
            const std::vector<KvCache::Bytes> cells = batch_->kv(l->slot).cells(computed(*l));
            l->image.resize(KvCache::size(cells));
            if (!parked_->copy(cells, l->image.data(), false, err)) return false;
        } else {                                              // it has nothing there yet: it begins anew in an empty slot
            keep(static_cast<size_t>(l->slot));
            l->start = {};
            l->stored = parked_->find(l->key, l->shape);
            l->cells = Live::Waits;
        }
        for (size_t i = 0; i < cards_.size(); ++i)
            if (room_[i] < whole_room_[i]) card_[i].room->did(book_[static_cast<size_t>(l->slot)].held[i] * KvCache::kPiece, 0);
        drop(static_cast<size_t>(l->slot));
        book_[static_cast<size_t>(l->slot)] = {};
        l->leaving = false;
        l->away = true;
        ++stats_.moves;
    }
    for (auto& l : live_) leaving = leaving || l->leaving;
    if (const Pieces now = room_now(book_, room_); !leaving && !Pieces{}.within(now)) {                              // the room has become too small for those who run
        if (Live* const last = newest()) last->leaving = leaving = true;
        else
            for (size_t i = 0; i < cards_.size(); ++i)
                if (now[i] < 0) card_[i].room->cannot("what this model and the oldest conversation hold has to stay");
    }
    for (auto& l : live_) {
        if (l->ended) continue;
        if (l->away) {
            Book& b = book_[static_cast<size_t>(l->slot)];
            const Pieces want = least(pieces_of(l->pos + c_.reserve), room_);
            if (away || leaving || !want.within(room_to_promise(book_, room_))) { away = true; continue; }
            b.running = true;
            b.promised = want;
            if (!grow(*l, l->pos + lead_)) {
                b.running = false;
                away = true;
                continue;
            }
            if (l->cells == Live::Settled && !parked_->copy(batch_->kv(l->slot).cells(computed(*l)), l->image.data(), true, err)) return false;
            batch_->forget_drafts(l->slot);                   // its context stayed behind
            std::vector<uint8_t>().swap(l->image);
            l->away = false;
        } else if (!l->running) {
            if (l->share && l->read == l->share && !batch_->under_way(l->slot) && batch_->quiet(l->slot)) parked_->store_shared(l->key, std::exchange(l->share, 0), batch_->kv(l->slot));
            if (l->look && !reading) {                        // the prompts before it have been read
                l->look = false;
                if (const int64_t stored = parked_->find(l->key, l->shape); stored > std::max(l->start.from, l->stored)) l->stored = stored, l->cells = Live::Waits;
            }
            reading = reading || l->cells != Live::Settled || l->read < l->chunks;
            waiting = waiting || leaving || !settle(*l) || !grow(*l, l->n + lead_);                                 // first come, first served
        } else if (!l->leaving && !leaving) {
            const int64_t bound = l->pos + batch_->rows_in_flight(l->slot);
            if (grow(*l, bound + kAhead * kBlock + lead_) || backed(*l, bound + lead_)) continue;
            if (Live* const last = newest()) last->leaving = leaving = true;                                         // the oldest one waits for the card itself
        }
    }
    return true;
}

bool BatchPort::will_draft(size_t n) const { return contexts_ && (n < 2 || plan_rows(std::vector<Chances>(n), c_.costs, plan_, most_).drafts); }

bool BatchPort::draft_anew(const std::vector<Live*>& who, int block, std::string& err) {
    std::vector<int> slots;
    for (Live* l : who)
        if (!l->fresh) l->fresh = true, l->block = block, slots.push_back(l->slot);
    if (slots.empty()) return true;
    if (!batch_->first_drafts(slots, block, err)) return false;
    drafted_ = batch_->queued();
    return true;
}

// A context takes a third of a conversation's memory. When nobody drafts for a while the contexts give theirs back, and when fewer requests run and drafts pay again they come back, empty.
// No window is open.
bool BatchPort::weigh_contexts(std::string& err) {
    std::vector<Live*> run;
    std::vector<Chances> usual;
    for (auto& l : live_)
        if (l->running && here(*l)) run.push_back(l.get()), usual.push_back(l->usual);
    if (!drafter_ || run.empty()) return true;
    if (plain_ < kPlainWindows && (contexts_ || run.size() > 1)) return true;
    if (contexts_) {
        if (batch_->done() < drafted_) return true;
        for (auto& l : live_) l->fresh = false;
        plain_ = 0;
        for (size_t i = 0; i < seat_.size(); ++i) drafter_->give_back(static_cast<int>(i)), book_[i].held[0] = batch_->kv(static_cast<int>(i)).pieces_on(0);
        contexts_ = false;
        return true;
    }
    const RowPlan would = run.size() > 1 ? plan_rows(usual, c_.costs, {}, most_) : RowPlan{0, true};
    if (!would.drafts) return true;
    contexts_ = true;
    std::vector<int64_t> had;
    for (Seat& s : seat_) had.push_back(std::exchange(s.backed, 0));                                                 // grow() gives a context what the cache has already
    bool ok = true;
    for (const auto& l : live_)
        if (const int64_t positions = had[static_cast<size_t>(l->slot)]; positions && !l->away) ok = ok && grow(*l, positions);
    if (!ok) {                                                // no room yet: one request less may make it
        for (size_t i = 0; i < seat_.size(); ++i) {
            drafter_->give_back(static_cast<int>(i));
            book_[i].held[0] = batch_->kv(static_cast<int>(i)).pieces_on(0);
            seat_[i].backed = std::max(seat_[i].backed, batch_->kv(static_cast<int>(i)).backed() ? had[i] : 0);
        }
        contexts_ = false;
        plain_ = 0;
        return true;
    }
    plain_ = -kNewContext;
    for (size_t i = 0; i < seat_.size(); ++i) batch_->forget_drafts(static_cast<int>(i));
    return draft_anew(run, would.block, err);
}

bool BatchPort::start(std::string& err) {
    size_t n = 0;
    for (const auto& l : live_) n += l->running && !l->ended;
    std::vector<Live*> drafting;
    for (auto& l : live_) {
        if (l->running || !here(*l) || l->cells != Live::Settled || l->read < l->n - 1 || !backed(*l, l->n + lead_)) continue;
        if (batch_->in_flight(l->slot) || batch_->done() < l->before) continue;                                      // the request before it still uses the slot's records
        Request q;
        q.sampling = l->job.sampling;
        q.prompt = l->job.prompt.data();
        q.n_prompt = l->n;
        q.stop = l->job.stop_ids;
        q.n_stop = l->job.n_stop;
        q.max_new = std::max(l->job.max_new, 1);
        q.guard = l->job.guard;
        q.logprob_top = l->job.logprob_top;
        l->running = true;
        l->tree = tree_ && !q.guard && q.logprob_top < 0 && tree_takes(q.sampling);
        l->usual.most = l->tree ? tree_ : kBlock;
        l->pictures.reset();
        mark(seat_[static_cast<size_t>(l->slot)], batch_->kv(l->slot));
        if (!batch_->begin(l->slot, q, l->err)) l->ended = l->failed = true;                                         // the request's own fault: the others go on
        else if (will_draft(++n)) drafting.push_back(l.get());
    }
    return draft_anew(drafting, n > 1 && plan_.drafts ? plan_.block : kBlock, err);
}

std::vector<int> BatchPort::whole(const std::vector<Live*>& run, int most) const {
    std::vector<int> rows;                                    // as many as each of them can use, or as many as a path has if that fills the window
    for (const Live* l : run) rows.push_back(l->tree ? tree_ : l->block);
    if (run.size() == 1) rows[0] = std::min(rows[0], most);
    if (std::accumulate(rows.begin(), rows.end(), 0) <= most) return rows;
    for (int& r : rows) r = std::min(r, dense::kRows);
    const int all = std::accumulate(rows.begin(), rows.end(), 0);
    return all <= most && all + kRowStep > most ? rows : std::vector<int>{};
}

// The rows of these replies in the next window, at most `most`: for one alone a path or a tree as large as is usually worth its time; one row each when nobody drafts.
RowPlan BatchPort::plan(const std::vector<Live*>& run, int most) const {
    const int n = static_cast<int>(run.size());
    if (!n) return {0, plan_.drafts, 0, plan_.block};
    if (contexts_ && n == 1) {
        const int tree = run[0]->tree ? std::clamp(most, dense::kRows, tree_) : dense::kRows;
        return {c_.costs.window[1] == 0 ? tree : rows_alone(run[0]->usual, c_.costs, plan_.rows, tree), true, 0};
    }
    if (contexts_) {                                          // whether they draft is a matter of what their drafts are usually worth, how many rows they get one of the drafts at hand
        std::vector<Chances> now, usual;
        for (const Live* l : run) now.push_back(l->chances), usual.push_back(l->usual);
        if (const RowPlan u = plan_rows(usual, c_.costs, plan_, most); u.drafts) {
            const RowPlan p = plan_rows(now, c_.costs, u, most, u.block);
            return p.drafts ? p : RowPlan{round_rows(n * kLeastRows), true, p.rate, u.block};
        }
    }
    return {std::min(n, most), false, 0};
}

// The next chunk of a prompt. All chunks of a prompt have about the same size, and the rows a drafter will read come with taps.
bool BatchPort::read_chunk(Live& l, bool beside, std::string& err) {
    const int64_t left = (l.share > l.read ? l.share : l.chunks) - l.read;
    size_t n = 0;
    for (const auto& o : live_) n += here(*o);
    int64_t plain = will_draft(n) ? std::clamp<int64_t>(l.n - 1 - l.read - kTapRows, 0, left) : left;
    if (plain < kBesideRows && plain < left) plain = 0;       // no short chunk before those with taps
    const int most = std::min(plain ? c_.prompt_rows : c_.prompt_rows / 2, beside ? kBesideRows : c_.prompt_rows);
    const int rows = prompt_piece(plain ? plain : left, most);
    const int64_t done = l.read - l.cached;                   // of the rows the pictures count
    if (!l.pictures->ready(done, done + rows, l.err)) {       // a picture that cannot be encoded is its request's own fault
        l.ended = l.failed = true;
        return true;
    }
    std::vector<PromptRows> here;                             // of the pictures, what lies in this chunk
    for (const PromptRows& p : l.pictures->rows()) {
        const int64_t from = std::max<int64_t>(p.at, done), to = std::min<int64_t>(int64_t{p.at} + p.rows, done + rows);
        if (from < to) here.push_back({static_cast<int>(from - done), static_cast<int>(to - from), p.x + (from - p.at) * kWidth});
    }
    parked_->before(seat_[static_cast<size_t>(l.slot)].held, l.read + rows);
    if (!batch_->chunk(l.slot, l.job.prompt.data(), l.read, rows, !plain, here, err)) return false;
    l.read += rows;
    l.reached = std::max(l.reached, l.read);
    chunk_ = batch_->queued();
    if (!plain) drafted_ = chunk_;
    ++stats_.chunks;
    return true;
}

// Whole windows and single rows depend on nothing, shares on the drafts they are shared by. What the replies leave of the window goes to prompts, in the order they came.
std::vector<Share> BatchPort::name(const std::vector<Live*>& run) {
    std::vector<int> rows = plan_.drafts ? whole(run, plan_.rows) : std::vector<int>(run.size(), 1);
    if (rows.size() < run.size()) {
        std::vector<Chances> c;
        for (Live* l : run) c.push_back(copies(*l, l->chances.most) ? l->repeats->chances(l->chances.most) : l->chances);
        rows = share_rows(c, plan_.rows);
    }
    const RowPlan after = !contexts_ || run.empty() || plan_.drafts ? plan_ : plan(run, most_);
    int draft = contexts_ && !run.empty() && after.drafts ? after.block : 0;
    std::vector<Share> who;
    int left = batch_->open_rows(), runs = run_rows_ == 1 ? left : (left + 1) / 2;                                    // the graph has so many runs of rows
    for (size_t i = 0; i < run.size(); ++i) {
        Live& l = *run[i];
        Share s;
        const int copy = l.wide ? l.wide : draft ? copies(l, std::min(rows[i], l.chances.most)) : 0;
        if (copy) {                                           // alone, the drafter's pass waits until the copy breaks off
            rows[i] = copy + 1;
            l.copying = live_.size() == 1 && c_.costs.window[1] != 0;
            if (l.copying) draft = 0;
            else l.chances = l.repeats->chances(l.chances.most);                                                     // the next window is planned before anybody knows its drafts: the copy goes on, as a rule
            s.given = l.repeats->token();
            s.joins = true;
            ++stats_.copies;
            stats_.copied += static_cast<uint64_t>(copy);
        }
        l.wide = 0;
        s.slot = l.slot;
        s.rows = rows[i];
        s.keep = std::min(rows[i], copy ? rows[i] : l.chances.most);
        s.draft = draft;
        s.tree = !copy && ways_ && l.tree && rows[i] > kLeastRows;                                                   // the best tree of two rows is the path's
        stats_.trees += s.tree;
        who.push_back(s);
        l.reached = std::max(l.reached, l.pos + batch_->rows_in_flight(l.slot) + rows[i]);
        parked_->before(seat_[static_cast<size_t>(l.slot)].held, l.reached);
        const DraftOut* const d = l.fresh ? batch_->drafts(l.slot) : nullptr;
        if (copy) l.hopes.push_back({0, false, {}, l.repeats->match(), {s.given, s.given + copy}});
        else l.hopes.push_back({d && d->seq == l.drafts ? s.keep : 0, l.tree, l.said, 0, {}});
        l.hopes.back().drafts = rows[i] - 1;
        l.fresh = draft > 0;
        if (draft) l.block = draft;
        if (!draft && !copy) l.usual.lean(Chances{}, 0.02f);  // a poor passage passes
        left -= rows[i];
        runs -= (rows[i] + run_rows_ - 1) / run_rows_;
    }
    size_t reading = 0;
    for (const auto& l : live_) reading += unread(*l) > 0;
    const bool context = reading && will_draft(run.size() + reading);
    for (auto& l : live_) {
        const int n = l->read < l->chunks ? 0 : static_cast<int>(std::min<int64_t>({unread(*l), left, static_cast<int64_t>(runs) * run_rows_}));
        if (n < 1 || l->read + n > batch_->open_keys()) continue;
        Share s;
        s.slot = l->slot;
        s.rows = n;
        s.prompt = l->job.prompt.data();
        s.from = l->read;
        s.draft = context;
        who.push_back(s);
        l->read += n;
        l->reached = std::max(l->reached, l->read);
        parked_->before(seat_[static_cast<size_t>(l->slot)].held, l->reached);
        left -= n;
        runs -= (n + run_rows_ - 1) / run_rows_;
        stats_.riding += static_cast<uint64_t>(n);
    }
    if (draft || context || std::any_of(who.begin(), who.end(), [](const Share& s) { return s.joins; })) drafted_ = batch_->queued();                                   // the open window
    stats_.used += static_cast<uint64_t>(batch_->open_rows() - left);
    return who;
}

bool BatchPort::advance(std::string& err) {
    for (;;) {
        bool pending = false, others = false;                 // records that are not read yet; requests that answer
        for (auto& l : live_) {
            pending = pending || batch_->in_flight(l->slot);
            if (l->running && !l->ended && !batch_->trouble(l->slot).empty()) l->ended = l->failed = true, l->err = batch_->trouble(l->slot);
            others = others || (l->running && here(*l));
        }
        if (!batch_->open()) {                                // nothing waits on the card: the time for memory and prompts
            if (!move(err) || !start(err) || !weigh_contexts(err)) return false;
            const int ahead = static_cast<int>(batch_->queued() - batch_->done()), banks = batch_->banks();
            if (ahead > kAhead - 2 + banks) return true;
            divide();
            const std::vector<Live*> run = ready(kMaxContext + kSpareCells);
            Live* const copying = contexts_ && live_.size() == 1 && live_[0]->copying ? live_[0].get() : nullptr;
            if (copying && pending) return true;              // where its last window has left it decides how long the next one is
            for (auto& l : live_) l->wide = 0;
            if (copying && !run.empty()) copying->wide = copies_alone(*copying), copying->copying = copying->wide > 0;
            const int wide = run.size() == 1 ? run[0]->wide : 0;
            int64_t last = 0;
            for (const Live* l : run) last = std::max(last, l->pos + batch_->rows_in_flight(l->slot) + std::max(block_, wide + 1) - 1);
            RowPlan next = wide ? RowPlan{wide + 1, true, 0, kBlock} : plan(run, most_);
            const int room = std::max(run.empty() ? most_ : kLeastRoom, most_ - (next.drafts ? std::min(next.rows, kOwnRows) : next.rows));       // for rows of prompts
            int64_t wanted = 0, prompts = 0;                  // rows short prompts would like, and how many they are
            Live* book = nullptr;                             // the first prompt that is read in chunks
            for (auto& l : live_) {
                const int64_t todo = unread(*l);
                if (!todo) continue;
                if (l->read < l->chunks) { book = book ? book : l.get(); continue; }
                last = std::max(last, l->read + std::min<int64_t>(todo, room) - 1);
                wanted += todo;
                ++prompts;
            }
            others = others || wanted;
            const bool soon = book && !others && ahead > banks;                                                      // the queue is long enough: its next chunk comes when an item has ended
            if (soon || (book && others && (chunk_ || Clock::now() < rest_until_))) book = nullptr;
            if (!book && run.empty() && !wanted) {            // nothing to queue
                if (!batch_->under_way() || soon) return true;
                if (!batch_->finish(err)) return false;
                continue;
            }
            if (batch_->under_way() == banks || (!book && batch_->windows_under_way() >= shares_)) {
                if (!batch_->finish(err)) return false;
                continue;
            }
            if (book) {
                if (!read_chunk(*book, others, err)) return false;
                continue;
            }
            const int guests = static_cast<int>(std::min<int64_t>(wanted, room));
            if (next.rows + guests > most_) next = plan(run, most_ - guests);       // the replies give way: their least likely drafts, or the newest ones sit out
            plan_ = next;
            if (next.drafts && !wide && !draft_anew(run, next.block, err)) return false;
            const int rows = std::clamp(round_rows(next.rows + guests), kRowStep, most_);
            run_rows_ = next.drafts || next.rows + guests / kRunRows + prompts <= (rows + 1) / 2 ? kRunRows : 1;
            ways_ = plan_.drafts && std::any_of(live_.begin(), live_.end(), [](const auto& l) { return l->running && l->tree && !l->ended; });
            if (!batch_->queue(rows, run_rows_, ways_, last, err)) return false;
            ++stats_.windows;
            stats_.whole += shares_ < banks && run.size() > 1;
            stats_.rows += static_cast<uint64_t>(rows);
            stats_.drafted += plan_.drafts;
            stats_.block += plan_.drafts ? static_cast<uint64_t>(plan_.block) : 0;
            plain_ = plan_.drafts ? std::min(plain_, 0) : plain_ + !run.empty();
        }

        if (batch_->open_seconds() > kPatience) {             // the host was away for long: the card gives this window up at any moment, so nobody runs in it
            if (!batch_->run({}, err)) return false;
            for (auto& l : live_) l->fresh = false;
            continue;
        }
        std::vector<Live*> run = ready(batch_->open_keys());
        if (run.empty() && pending) return true;              // the records may bring somebody back
        if (plan_.drafts && std::any_of(run.begin(), run.end(), [](const Live* l) { return l->repeats && !l->wide; })) {
            if (pending) return true;                         // what a reply may repeat depends on its last token
            for (Live* l : run)                               // and whether that is better than the drafter's drafts on what these are
                if (const DraftOut* d = l->fresh ? batch_->drafts(l->slot) : nullptr; l->fresh && l->repeats->offer() && (!d || d->seq != l->drafts)) return true;
        }
        const int each = plan_.drafts ? kLeastRows : 1;
        if (static_cast<int>(run.size()) * each > plan_.rows) run.resize(static_cast<size_t>(plan_.rows / each));     // the oldest ones; the next window is wider
        if (plan_.drafts && whole(run, plan_.rows).size() < run.size()) {
            if (pending) return true;
            for (const Live* l : run)
                if (const DraftOut* d = l->fresh ? batch_->drafts(l->slot) : nullptr; l->fresh && (!d || d->seq != l->drafts)) return true;
            ++stats_.waits;
        }
        if (!batch_->run(name(run), err)) return false;
        // Under a grammar the host has waited for the window's end, so there is never a queue that is long enough to stop here: the records come first.
        if (std::any_of(run.begin(), run.end(), [](const Live* l) { return l->job.guard && !l->job.guard->lazy(); })) return true;
    }
}

bool BatchPort::step(std::vector<JobEnd>& finished) {
    if (live_.empty()) {
        collect();                                            // the last windows of requests that have ended
        return false;
    }
    const auto until = Clock::now() + std::chrono::milliseconds(20);
    std::string err;
    for (;;) {
        const auto now = Clock::now();
        const bool ask = now - checked_ > std::chrono::milliseconds(10);
        if (ask) checked_ = now, mind_cards();
        bool ok = ask ? batch_->healthy(err) : batch_->in_time(err);
        const bool any = ok && collect();
        try {
            ok = ok && advance(err);
        } catch (const std::exception& e) {                   // a call of the drafter's that the card has refused: the requests fail, not the engine
            err = e.what(), ok = false;
        }
        if (!ok) fail_all(err);
        batch_->submit();
        deliver();
        leave(finished);
        if (!finished.empty() || live_.empty() || Clock::now() > until) break;
        if (!any) _mm_pause();
    }
    while (live_.empty() && batch_->under_way())              // nobody is left: what is on the cards comes to its end
        if (!(batch_->open() ? batch_->run({}, err) : batch_->finish(err))) break;
    return true;
}

bool BatchPort::take_texts(std::string& err) {
    if (!live_.empty()) { err = "the engine is busy"; return false; }
    if (!path_) { err = "a text is read in chunks for its vector, and this engine reads its prompts by windows"; return false; }
    if (!activity_.working() && !after_.go_on(scrub_.get())) { err = after_.lost(); return false; }
    activity_.work();
    if (const auto now = Clock::now(); now - checked_ > std::chrono::milliseconds(10)) checked_ = now, mind_cards(), make_way();
    collect();
    return true;
}

bool BatchPort::back_text(size_t slot, int64_t rows, bool drop, std::string& err) {
    KvCache& kv = batch_->kv(static_cast<int>(slot));
    Book& b = book_[slot];
    const int64_t positions = std::min(rows + lead_, c_.context + kSpareCells);
    Pieces want{}, own{};                                     // the drafter does not read it
    own[0] = drafter_ ? drafter_->held(static_cast<int>(slot)) : 0;
    for (size_t i = 0; i < cards_.size(); ++i) want[i] = own[i] + KvCache::pieces(positions, cards_[i].first, cards_[i].last, c_.kv, ring_);
    const auto fits = [&] { return (want - b.held).within(room_now(book_, room_)); };
    while (!fits() && drop && drop_waiting()) {}
    if (!drop && !fits()) return false;
    const bool ok = kv.back(positions, err);
    for (size_t i = 0; i < cards_.size(); ++i) b.held[i] = own[i] + kv.pieces_on(i);
    seat_[slot].turn = 0;                                     // empty: the next text comes here too, and so does the next conversation that is new
    return ok;
}

bool BatchPort::embed_one(const std::vector<int32_t>& text, EmbedPooling pooling, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err) {
    if (!PromptPath::text_fits(text, c_.context, err) || !take_texts(err)) return false;
    int at = -1;
    for (Held::Start none; (at = seat_for({}, {}, none)) < 0; collect(), _mm_pause())            // the last windows of the requests before it still run
        if (!batch_->healthy(err)) return false;
    const size_t slot = static_cast<size_t>(at);
    keep(slot);
    seat_[slot].state = Seat::Taken;                          // while the others give memory
    const bool ok = back_text(slot, PromptPath::text_rows(text), true, err) && batch_->embed(at, text, pooling, go_on, out, err);
    seat_[slot].state = Seat::Free;
    return ok;
}

bool BatchPort::embed_all(const std::vector<std::vector<int32_t>>& texts, EmbedPooling pooling, const std::function<void(std::vector<float>&&)>& take, const std::function<bool(int)>& go_on, std::string& err) {
    for (size_t next = 0; next < texts.size();) {
        if (!go_on(0)) return true;
        std::vector<int> slots;                               // of the next texts, those that a chunk takes together
        std::vector<const std::vector<int32_t>*> some;
        std::vector<std::vector<float>> got;
        std::string none;                                     // what is wrong with a text is said when its turn comes, alone
        int64_t rows = 0;
        if (next + 1 < texts.size() && take_texts(none))
            for (size_t i = 0; i < seat_.size() && next + some.size() < texts.size(); ++i) {
                const std::vector<int32_t>& t = texts[next + some.size()];
                const int64_t n = PromptPath::text_rows(t);
                if (rows + n > c_.prompt_rows || !PromptPath::text_fits(t, c_.context, none)) break;
                if (seat_[i].state != Seat::Free || !seat_[i].held.tokens.empty() || !back_text(i, n, false, none)) continue;
                slots.push_back(static_cast<int>(i)), some.push_back(&t);
                rows += n;
            }
        if (some.size() > 1) {
            if (!batch_->embed(slots, some, pooling, got, err)) return false;
        } else {
            got.emplace_back();
            if (!embed_one(texts[next], pooling, go_on, got[0], err)) return err.empty();        // true: nobody wants the rest any more
        }
        next += got.size();
        for (std::vector<float>& v : got) take(std::move(v));
    }
    return true;
}

MemoryRow BatchPort::memory() const {
    MemoryRow m = memory_of(*model_);
    for (const Book& b : book_)
        for (size_t i = 0; i < m.cards.size(); ++i) m.cards[i].conversations += static_cast<uint64_t>(b.held[i]) * KvCache::kPiece;
    for (const auto& l : live_) m.conversations_ram += l->image.size();
    return m;
}

HealthRow BatchPort::health() const { return scrub_ ? health_of(*scrub_, passes_) : HealthRow{}; }

PortInfo BatchPort::info() const {
    PortInfo i;
    i.slots = batch_->slots();
    i.active = static_cast<int>(live_.size());
    Pieces waiting{};                                         // of conversations that only wait for a next turn
    for (int s = 0; s < batch_->slots(); ++s) {
        SlotRow r;
        r.id = s;
        for (const auto& l : live_)
            if (l->slot == s) r.busy = true, r.job = l->job.id, r.prompt_tokens = static_cast<int>(l->n), r.known_tokens = static_cast<int>(l->cached), r.read_tokens = static_cast<int>(l->running ? l->n : l->read), r.generated_tokens = l->emitted;
        i.slot_rows.push_back(r);
        if (seat_[static_cast<size_t>(s)].state != Seat::Taken) waiting = waiting.with(book_[static_cast<size_t>(s)].held, [](int64_t x, int64_t y) { return x + y; });
    }
    i.last_prefill_tps = prefill_tps_;
    i.last_decode_tps = decode_tps_;
    i.prefix_hits_memory = hits_;
    parked_->report(i);
    i.grammar_refusals = batch_->refusals();
    i.grammar_mask_seconds = batch_->mask_seconds();
    const Pieces now = room_now(book_, room_), promise = room_to_promise(book_, room_);
    const size_t card = static_cast<size_t>(std::min_element(now.begin(), now.begin() + static_cast<ptrdiff_t>(cards_.size())) - now.begin());                       // the fullest one
    i.kv_pool_free_slots = static_cast<int>(std::max<int64_t>(now[card], 0));
    i.kv_pool_reclaimable_slots = static_cast<int>(waiting[card]);
    i.kv_pool_promised_slots = static_cast<int>(now[card] + waiting[card] - promise[card]);
    return i;
}

}  // namespace bfuzed::muse
