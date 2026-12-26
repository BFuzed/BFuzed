#pragma once
// How many requests decode at once in the server (pure host code, no CUDA).
//
// The rule (every build): every ready request runs in the batch, up to the slots. `--parallel auto` gives every slot (8); a request is admitted
// while the admission books let it fit (its state, KV and cold slabs: BatchPort::admit_check), and the requests past the slots or the memory
// wait in the queue, first come first served. A slot costs nothing idle: a request leases its state and KV from the pool. Every round runs
// every ready slot: each live slot gets a row before any slot gets draft rows, and no slot waits for another's turn. No request waits for the
// speed of the others: the speed choice stays inside the batch (drafted or plain rows).
// An explicit --parallel N is the same rule with N slots.
#include <algorithm>

namespace bfuzed {
// `asked` = --parallel (0 = auto), `max_slots` = the most slots a batch has (kBatchMaxSlots).
inline int parallel_slots(int asked, int max_slots) { return asked > 0 ? std::clamp(asked, 1, std::max(1, max_slots)) : std::max(1, max_slots); }

}  // namespace bfuzed

