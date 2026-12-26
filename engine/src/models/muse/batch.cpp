#include "models/muse/batch.hpp"

#include "dense/on_card.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <numeric>

namespace bfuzed::muse {
static_assert(kHostLimit * 1e9 + 2e8 < static_cast<double>(dense::Link::kPatience));

Batch::Slot::~Slot() {
    lp.release();
    if (state) cudaFree(state);
    if (ring) cudaFreeHost(ring);
}

Batch::~Batch() {
    std::string err;
    for (; !under_.empty(); under_.pop_front())
        if (!under_.front().chunk) w_->end(call(under_.front()), err);
    if (w_) w_->forget(reinterpret_cast<uint64_t>(this));     // waits for the cards
    slot_.clear();
    for (size_t i = 0; i < cards_.size(); ++i) {
        const dense::OnCard on(cards_[i].device);
        if (i < board_.size()) cudaFree(board_[i]);
        if (i < side_.size()) cudaStreamDestroy(side_[i]);
    }
    if (seats_) cudaFree(seats_);
    if (joint_) cudaFree(joint_);
    if (ring_) cudaFreeHost(ring_);
    for (const auto& cards : end_)
        for (cudaEvent_t e : cards) if (e) cudaEventDestroy(e);
}

std::unique_ptr<Batch> Batch::make(std::shared_ptr<Window> w, int slots, int64_t context, int ring, bool trees, std::string& err, KvForms kv) {
    std::unique_ptr<Batch> p(new Batch);
    Batch& b = *p;
    if (slots < 1 || slots > kMaxSlots) { err = std::to_string(slots) + " requests at once: 1 to " + std::to_string(kMaxSlots); return nullptr; }
    b.w_ = std::move(w);
    b.cards_ = b.w_->model().stages();
    b.trees_ = trees;
    const size_t mapped = kCompositions * sizeof(Composition) + 64;
    if (cudaHostAlloc(&b.ring_, mapped, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { b.ring_ = nullptr; err = "no memory for the conversations' records"; return nullptr; }
    std::fill_n(reinterpret_cast<uint8_t*>(b.ring_), mapped, uint8_t{0});
    b.late_ = reinterpret_cast<uint32_t*>(b.ring_ + kCompositions);
    for (int i = 0; i < slots; ++i) {
        b.slot_.push_back(std::make_unique<Slot>());
        Slot& x = *b.slot_.back();
        if (!x.kv.open(context, b.cards_, err, kv, ring)) return nullptr;
        if (cudaHostAlloc(&x.ring, kRecords * sizeof(rt::AcceptOut), cudaHostAllocMapped) != cudaSuccess) { err = "no memory for a conversation's records"; return nullptr; }
    }
    for (size_t c = 0; c < b.cards_.size(); ++c) {
        const dense::OnCard on(b.cards_[c].device);
        const auto board = std::make_unique<Board>();         // zeros but for the caches, whose addresses never change
        for (size_t i = 0; i < b.slot_.size(); ++i) {
            board->record[i].base[0] = b.slot_[i]->kv.ring(c), board->record[i].base[1] = b.slot_[i]->kv.rows(c);
            std::fill_n(board->same[i], dense::kMaxRows, static_cast<int32_t>(i));
            std::fill_n(board->record[i].tree.parent, kTreeRows, -1);     // before its first drafts a window may see a slot's tree: one that goes on from nowhere
        }
        Board* at = nullptr;
        cudaStream_t side = nullptr;
        if (cudaMalloc(&at, sizeof(Board)) == cudaSuccess) b.board_.push_back(at);
        if (cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) == cudaSuccess) b.side_.push_back(side);
        if (!at || !side || cudaMemcpy(at, board.get(), sizeof(Board), cudaMemcpyHostToDevice) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) { err = "no VRAM for the conversations' records"; return nullptr; }
        for (auto& cards : b.end_) cudaEventCreateWithFlags(&cards.emplace_back(nullptr), cudaEventDisableTiming);
    }
    if (cudaMalloc(&b.seats_, static_cast<size_t>(slots) * accept_seat_bytes()) != cudaSuccess) b.seats_ = nullptr;
    if (cudaMalloc(&b.joint_, accept_joint_bytes()) != cudaSuccess) b.joint_ = nullptr;
    if (!b.seats_ || !b.joint_) { err = "no VRAM for the conversations' records"; return nullptr; }
    return b.w_->check(err) ? std::move(p) : nullptr;
}

std::vector<DraftPlace> Batch::places() const {
    std::vector<DraftPlace> p;
    SlotRecord* const r = board_[0]->record;
    for (int i = 0; i < slots(); ++i) p.push_back({&r[i].anchor, &r[i].pos, &r[i].draft, &r[i].draw, trees_ ? &r[i].tree : nullptr});
    return p;
}

bool Batch::healthy(std::string& err) const { return in_time(err) && w_->healthy(err); }

bool Batch::in_time(std::string& err) const {
    const uint32_t w = *static_cast<const volatile uint32_t*>(late_);         // a window that gave up waiting: no harm if nobody was to run in it
    if (w && ring_[(w - 1) % kCompositions].seq == w && ring_[(w - 1) % kCompositions].n) { err = "window " + std::to_string(w) + " waited too long for the host"; return false; }
    return true;
}

void Batch::submit() {
    if (!sent_) cudaStreamQuery(w_->stream()), sent_ = true;
}

uint32_t Batch::number() {
    while (items_ - done() >= kItems - 1 && ended_ != done_)  // else an event would stand for two items
        for (cudaEvent_t e : end_[(done_ + 1) % kItems]) cudaEventSynchronize(e);
    began_[++items_ % kItems] = Clock::now();
    return items_;
}

void Batch::end(uint32_t item, bool main) {
    for (size_t c = main ? 0 : 1; c < (main ? 1 : cards_.size()); ++c) {
        const dense::OnCard on(cards_[c].device);
        cudaEventRecord(end_[item % kItems][c], w_->stream_on(cards_[c].device));
    }
    if (main) ended_ = item;
}

double Batch::open_seconds() {
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    const Clock::time_point queued = began_[items_ % kItems];
    if (since(queued) < 0.1) return since(queued);            // nearly always, and the driver need not be asked
    done();                                                   // a window with parts of the model in RAM, or a chunk of a prompt, may well take longer
    return since(std::max(queued, busy_));
}

uint32_t Batch::done() {
    while (done_ != ended_) {
        const uint32_t i = (done_ + 1) % kItems;
        const Clock::time_point now = Clock::now();
        if (now - asked_ < std::chrono::microseconds(20)) break;                      // the caller asks in a loop
        if (std::any_of(end_[i].begin(), end_[i].end(), [](cudaEvent_t e) { return cudaEventQuery(e) == cudaErrorNotReady; })) {
            asked_ = now;
            if (!open_rows_ || done_ + 1 != items_) busy_ = now;
            break;
        }
        ms_[i] = std::chrono::duration<double, std::milli>(now - std::max(seen_, began_[i])).count();
        seen_ = now;
        ++done_;
    }
    return done_;
}

// Every card reads the names of the rows itself and looks up its own caches; where a slot stands, and what its tree looks like, only the main one knows.
WindowCall Batch::call(const Under& u) {
    const auto stage = [this, rows = u.rows, run_rows = u.run_rows](Board* b, Segments* g, KvTable* table, int32_t* tokens, int32_t* pos, RowWay* way, cudaStream_t s) {
        launch_batch_stage({ring_, &b->turn, b->record, b->scrap, g, table, tokens, pos, late_, way}, rows, run_rows, s);
    };
    WindowCall c;
    c.rows = u.rows;
    c.bank = u.bank;
    c.last = u.last;
    c.kv = &slot_[0]->kv;
    c.run_rows = u.run_rows;
    c.ways = u.trees;
    c.stage = [=, this, bank = u.bank, trees = u.trees](int32_t* tokens, int32_t* pos, cudaStream_t s) { stage(board_[0], board_[0]->segments + bank, w_->table(), tokens, pos, trees ? w_->way() : nullptr, s); };
    c.table = [=, this](size_t card, KvTable* table, cudaStream_t s) { stage(board_[card], board_[card]->segments, table, board_[card]->spare[0], board_[card]->spare[1], nullptr, s); };
    c.bind = reinterpret_cast<uint64_t>(this);
    return c;
}

bool Batch::queue(int rows, int run_rows, bool trees, int64_t last, std::string& err) {
    if (open_rows_ || under_way() == banks()) { err = "a window waits for its rows or its end already"; return false; }
    ++windows_;
    under_.push_back({number(), rows, run_rows, static_cast<int>(windows_ % static_cast<uint32_t>(banks())), last, trees, {}});
    if (!w_->begin(call(under_.back()), err)) { under_.pop_back(); return false; }
    end(items_, false);
    open_rows_ = rows;
    open_keys_ = Window::keys_of(last);
    sent_ = false;
    return true;
}

void Batch::compose(const std::vector<Share>& who) {
    Composition& c = ring_[(windows_ - 1) % kCompositions];
    c.n = static_cast<int32_t>(who.size());
    int row = 0;
    for (size_t i = 0; i < who.size(); row += who[i++].rows) {
        c.slot[i] = static_cast<uint8_t>(who[i].slot);
        c.rows[i] = static_cast<uint8_t>(who[i].rows);
        c.from[i] = who[i].prompt ? static_cast<int32_t>(who[i].from) : who[i].given ? kFromHost : who[i].tree ? kFromTree : kFromPath;
        if (who[i].prompt) std::copy_n(who[i].prompt + who[i].from, who[i].rows, c.token + row);
        else if (who[i].given) std::copy_n(who[i].given, who[i].rows - 1, c.token + row + 1);
    }
    std::atomic_thread_fence(std::memory_order_release);
    *static_cast<volatile uint32_t*>(&c.seq) = windows_;
    open_rows_ = 0;
}

bool Batch::needs_no_guard(const Slot& x, int unread, int keep) const { return !x.guard || (x.guard->lazy() && (unread || x.guard->idle(keep))); }

bool Batch::accept(const Share& of, int row, int bank, std::string& err) {
    Slot& x = *slot_[static_cast<size_t>(of.slot)];
    SlotRecord& r = board_[0]->record[of.slot];
    rt::AcceptArgs a;
    a.logits = w_->logits() + static_cast<int64_t>(row) * kVocab;
    a.draft = board_[0]->segments[bank].token + row + 1;      // a path's: what its rows computed
    a.T = of.keep;
    a.sp = &x.sampling;
    a.state = x.state;
    a.d_out = &r.out;
    a.mapped_out = x.ring;
    a.s = w_->stream();
    const int unread = rows_in_flight(of.slot);
    x.rows[x.queued % kRecords] = std::min(of.keep, kTreeWay);
    a.seq = ++x.queued;
    a.lp = x.lp.top >= 0 ? &x.lp : nullptr;
    if (of.tree) {                                            // the rows it keeps move into place, cells and taps, before anything else reads them
        KeptWay* const kept = &board_[0]->kept[of.slot];
        accept_tree(a, &r.tree, kept);
        w_->keep_cells(kept, x.kv, bank, row);
        w_->keep(kept, bank, row, of.rows);
        return true;
    }
    if (needs_no_guard(x, unread, of.keep)) { rt::accept_plain(a); return true; }
    if (guarded_.run(*x.guard, a, [this](std::string& e) { return healthy(e); }, err)) return true;
    --x.queued;                                               // no record will come
    return false;
}

void Batch::draft(const std::vector<int>& slot, int block) {
    if (!d_ || slot.empty()) return;
    for (const int i : slot)                                  // the random bits of the rows that will check them
        if (const Slot& x = *slot_[static_cast<size_t>(i)]; x.state && x.sampling.temp > 0) rt::launch_accept_peek(x.state, board_[0]->record[i].draw.bits, kDrafts, w_->stream());
    d_->draft(slot.data(), static_cast<int>(slot.size()), block, w_->stream());
    for (const int i : slot) ++slot_[static_cast<size_t>(i)]->drafted;
}

bool Batch::run(const std::vector<Share>& who, std::string& err) {
    int rows = 0;
    for (const Share& x : who) rows += x.rows;
    if (!open_rows_ || rows > open_rows_) { err = std::to_string(rows) + " rows for a window of " + std::to_string(open_rows_); return false; }
    compose(who);
    Under& u = under_.back();
    u.who = who;
    for (const Share& x : who) ++slot_[static_cast<size_t>(x.slot)]->under, slot_[static_cast<size_t>(x.slot)]->last = u.item;
    return banks() > 1 || finish(err);
}

bool Batch::chunk(int slot, const int32_t* prompt, int64_t from, int rows, bool taps, const std::vector<PromptRows>& pictures, std::string& err) {
    if (open_rows_ || under_way() == banks()) { err = "a window waits for its rows or its end already"; return false; }
    Slot& x = *slot_[static_cast<size_t>(slot)];
    PromptChunk c;
    c.tokens = prompt + from;
    c.rows = rows;
    c.pos0 = from;
    c.picture = pictures.data();
    c.pictures = static_cast<int>(pictures.size());
    c.taps = taps && d_;
    if (!path_->chunk(c, x.kv, w_->stream(), err)) return false;
    x.last = number();
    end(x.last, false);
    ++x.under;
    under_.push_back({x.last, rows, 0, 0, 0, false, {Share{slot, rows, prompt, from, 0, c.taps}}, true});
    return banks() > 1 || finish(err);
}

bool Batch::embed(int slot, const std::vector<int32_t>& tokens, EmbedPooling pooling, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err) {
    if (open_rows_ || under_way()) { err = "a text is read while no request runs"; return false; }
    return path_->embed(tokens, pooling, kv(slot), w_->stream(), go_on, out, err);
}

bool Batch::embed(const std::vector<int>& slots, const std::vector<const std::vector<int32_t>*>& texts, EmbedPooling pooling, std::vector<std::vector<float>>& out, std::string& err) {
    if (open_rows_ || under_way()) { err = "a text is read while no request runs"; return false; }
    std::vector<const KvCache*> cells;
    for (const int i : slots) cells.push_back(&kv(i));
    return path_->embed(texts, pooling, cells, w_->stream(), out, err);
}

bool Batch::finish(std::string& err) try {
    const Under u = std::move(under_.front());
    under_.pop_front();
    for (const Share& x : u.who) --slot_[static_cast<size_t>(x.slot)]->under;
    const cudaStream_t s = w_->stream();
    if (!u.chunk && !w_->end(call(u), err)) return false;
    for (const Share& x : u.who)
        if (x.prompt && !x.from) forget_drafts(x.slot);
    if (u.chunk) {
        const int slot = u.who[0].slot, rows = path_->end_chunk(s);
        for (int r = 0; r < rows; r += dense::kMaxRows) d_->append(path_->taps() + static_cast<int64_t>(r) * kTapWidth, path_->positions() + r, board_[0]->same[slot], std::min(dense::kMaxRows, rows - r), false, s);
    } else if (!u.who.empty()) {
        const Segments* const g = board_[0]->segments + u.bank;
        AcceptJoint joint;                                    // the choice of tokens for all requests that need nothing of their own for it
        joint.logits = w_->logits();
        joint.seats = seats_;
        joint.scratch = joint_;
        joint.token = g->token;
        joint.of = g->of, joint.place = g->place, joint.request = g->slot;
        joint.rows = u.rows, joint.shares = static_cast<int>(u.who.size());
        std::vector<int> drafting;
        bool own = false, context = false, tree = false;      // context: rows join the drafter's although no drafts follow
        int row = 0, block = 0;
        for (size_t i = 0; i < u.who.size(); row += u.who[i++].rows) {
            const Share& x = u.who[i];
            if (x.prompt) { context = context || x.draft; continue; }
            own = true;
            Slot& slot = *slot_[static_cast<size_t>(x.slot)];
            std::string why;
            tree = tree || x.tree;
            context = context || x.joins;
            if (!x.tree && slot.joins && needs_no_guard(slot, rows_in_flight(x.slot), x.keep)) {
                joint.share_in |= uint64_t{1} << i;
                joint.row_in |= (~uint64_t{0} >> (64 - x.keep)) << row;
                joint.row[i] = static_cast<uint8_t>(row), joint.keep[i] = static_cast<uint8_t>(x.keep);
                slot.rows[slot.queued++ % kRecords] = x.keep;
            } else if (!accept(x, row, u.bank, why)) {
                if (!healthy(err)) return false;
                slot.trouble = why;
                continue;
            }
            if (x.draft) drafting.push_back(x.slot), block = x.draft;
        }
        if (joint.share_in) launch_accept_joint(joint, s);
        if (own) launch_batch_advance(g, board_[0]->record, s);
        if (d_ && (context || !drafting.empty())) d_->append(w_->taps(u.bank), w_->positions(u.bank), g->of, u.rows, true, s);
        draft(drafting, block);
        if (tree) end(u.item, false);                         // the later cards have moved cells since
    }
    end(u.item, true);
    sent_ = false;
    submit();
    return w_->check(err);
} catch (const std::exception& e) {                           // a call of the drafter's that the card has refused
    err = e.what();
    return false;
}

bool Batch::begin(int slot, const Request& r, std::string& err) {
    Slot& x = *slot_[static_cast<size_t>(slot)];
    if (r.n_stop > rt::kAccMaxStop) { err = "more than " + std::to_string(rt::kAccMaxStop) + " stop tokens"; return false; }
    x.sampling = r.sampling;
    x.guard = r.guard;
    x.trouble.clear();
    if ((x.guard && !guarded_.init(err)) || !x.lp.ensure(r.logprob_top, kRecords, err)) return false;
    const size_t need = rt::accept_state_bytes(x.sampling);
    if (need > x.state_bytes) {
        if (x.state) cudaFree(x.state);
        x.state_bytes = 0;
        if (cudaMalloc(&x.state, need) != cudaSuccess) { x.state = nullptr; err = "no VRAM for the sampling state"; return false; }
        x.state_bytes = need;
    }
    const cudaStream_t side = side_[0];
    rt::accept_state_init(x.state, x.sampling, side);
    if (x.sampling.has_penalties()) rt::accept_state_set_history(x.state, r.prompt, static_cast<size_t>(r.n_prompt), static_cast<size_t>(r.n_prompt), side, &x.sampling);
    rt::accept_state_set_limits(x.state, r.stop, r.n_stop, r.max_new, kRecords, side);
    SlotRecord& on_card = board_[0]->record[slot];
    x.joins = x.lp.top < 0 && accept_joins(x.sampling);
    accept_seat(seats_ + static_cast<size_t>(slot) * accept_seat_bytes(), x.sampling, x.state, &on_card.out, x.ring, side);
    if (cudaStreamSynchronize(side) != cudaSuccess) return w_->check(err);
    std::fill_n(x.ring, kRecords, rt::AcceptOut{});
    x.queued = x.read = 0;
    launch_slot_start(static_cast<int32_t>(r.n_prompt - 1), r.prompt[r.n_prompt - 1], std::max(x.sampling.temp, 0.f), x.sampling.top_p > 0 ? x.sampling.top_p : 1.f, board_[0]->record + slot, w_->stream());
    if (r.n_prompt == 1) forget_drafts(slot);
    return w_->check(err);
}

bool Batch::first_drafts(const std::vector<int>& slots, int block, std::string& err) {
    if (!d_ || slots.empty()) return true;
    for (const int i : slots)                                 // they read the whole prompt's context
        while (under_way(i))
            if (!finish(err)) return false;
    const bool alone = under_.empty();                        // else they belong to the newest item, whose end is not queued yet
    const uint32_t item = alone ? number() : items_;
    draft(slots, block);
    for (const int i : slots) slot_[static_cast<size_t>(i)]->last = item;
    if (alone) end(item, false), end(item, true);
    cudaStreamQuery(w_->stream());
    return w_->check(err);
}

bool Batch::measure(WindowCosts& c, int most_rows, std::string& err) try {
    const cudaStream_t s = w_->stream();
    cudaEvent_t e[3] = {};
    for (cudaEvent_t& x : e) cudaEventCreate(&x);
    const auto ms = [&](int i) { float t = 0; cudaEventElapsedTime(&t, e[i], e[i + 1]); return static_cast<double>(t); };
    // Over several cards: when each one's layers are done, from the same start for all. A card begins when the one before it has ended, so its part is the difference of the two.
    const size_t parts = banks() > 1 ? cards_.size() : 0;
    std::vector<std::array<cudaEvent_t, 2>> of(parts);
    const auto each = [&](auto&& f) {
        for (size_t i = 0; i < parts; ++i) {
            const dense::OnCard on(cards_[i].device);
            f(of[i], w_->stream_on(cards_[i].device));
        }
    };
    each([](auto& x, cudaStream_t) { for (cudaEvent_t& y : x) cudaEventCreate(&y); });
    bool ok = true;
    for (int round = 0; round < 3; ++round)                   // the first two capture the graphs
        for (int rows = kRowStep; rows <= most_rows && ok; rows += kRowStep) {
            cudaEventRecord(e[0], s);
            each([](auto& x, cudaStream_t on) { cudaEventRecord(x[0], on); });
            ok = queue(rows, round ? kRunRows : 1, round && trees_, 0, err);
            each([](auto& x, cudaStream_t on) { cudaEventRecord(x[1], on); });
            ok = ok && run({}, err) && (banks() == 1 || finish(err));
            cudaEventRecord(e[1], s);
            const int bank = static_cast<int>(windows_ % static_cast<uint32_t>(banks()));
            if (ok && d_) d_->append(w_->taps(bank), w_->positions(bank), board_[0]->segments[bank].of, rows, true, s);
            cudaEventRecord(e[2], s);
            ok = ok && (cudaStreamSynchronize(s) == cudaSuccess || w_->check(err));
            const size_t at = static_cast<size_t>(rows / kRowStep);
            c.window[at] = c.main[at] = ms(0);
            c.context = d_ ? ms(1) : 0;
            c.later[at] = 0;
            float before = 0;
            size_t card = 0;
            each([&](auto& x, cudaStream_t on) {
                float t = 0;
                cudaStreamSynchronize(on);
                cudaEventElapsedTime(&t, x[0], x[1]);
                const double part = card++ ? std::max(0.f, t - before) : 0;
                before = t;
                c.later[at] = std::max(c.later[at], part);
                c.main[at] = std::max(0.0, c.main[at] - part);
            });
        }
    for (int round = 0; round < 3; ++round)
        for (int rows = kRowStep; rows <= kPassRows && d_ && ok; rows += kRowStep) {
            const int block = rows % kBlock ? kRowStep : kBlock;
            if (rows / block > slots()) continue;             // no pass of these slots has so many
            std::vector<int> who(static_cast<size_t>(rows / block));
            std::iota(who.begin(), who.end(), 0);
            cudaEventRecord(e[0], s);
            draft(who, block);
            cudaEventRecord(e[1], s);
            ok = cudaStreamSynchronize(s) == cudaSuccess || w_->check(err);
            c.draft[static_cast<size_t>(rows / kRowStep)] = ms(0);
        }
    for (cudaEvent_t x : e) cudaEventDestroy(x);
    each([](auto& x, cudaStream_t) { for (cudaEvent_t y : x) cudaEventDestroy(y); });
    return ok;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

int Batch::rows_in_flight(int slot) const {
    const Slot& x = *slot_[static_cast<size_t>(slot)];
    int n = 0;
    for (uint32_t i = x.read; i != x.queued; ++i) n += x.rows[i % kRecords];
    return n;
}

bool Batch::next(int slot, Record& r) {
    Slot& x = *slot_[static_cast<size_t>(slot)];
    if (x.read == x.queued) return false;
    const rt::AcceptOut& rec = x.ring[x.read % kRecords];
    if (*static_cast<const volatile uint32_t*>(&rec.seq) != x.read + 1) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    r.out = rec;
    r.rows = x.rows[x.read % kRecords];
    ++x.read;
    r.logprobs = x.lp.top >= 0 ? x.lp.host_record(x.read) : nullptr;
    return true;
}

const DraftOut* Batch::drafts(int slot) const {
    const Slot& x = *slot_[static_cast<size_t>(slot)];
    const DraftOut* const h = d_ && x.drafted ? d_->host(slot) : nullptr;
    if (!h || *static_cast<const volatile uint32_t*>(&h->seq) != x.drafted || (trees_ && *static_cast<const volatile uint32_t*>(&h->tree_seq) != x.drafted)) return nullptr;
    std::atomic_thread_fence(std::memory_order_acquire);
    return h;
}

}  // namespace bfuzed::muse
