#pragma once
// What is left of a text when everything that is not the program's own is taken out of it: for the copy of the log that a user may hand on.
#include <string>
#include <string_view>

namespace bfuzed {
// The text of a failure that the program has put together: our sentence, in which what is not ours stands in quotes, or in brackets behind the number of the system's error.
//   "the file 'F:\files\my own.bfuzed' cannot be opened (OS error 5)"        -> "the file '<file>' cannot be opened (OS error 5)"
//   "cannot write 'E:\somewhere\x' (error 5: Zugriff verweigert)"             -> "cannot write '<folder>' (error 5)"
// The names of the tensors of a model stay, they are the same for everybody. What looks like a path, an address or another language outside of quotes takes the rest of the text along.
std::string clean_reason(std::string_view why);

// A line that did not come through the console. The engine's own last words before it gives up ("win_qsa: T must be 1..8 (got 9)": its kernels write them past everything else) stay, all others are
// "<line of another program>".
std::string clean_unmarked(std::string_view line);

// A failure in which a part of the engine speaks about another one ("ExpertCache::load: ...", "window engine: ..."): nothing that a user can repair. In a terminal it is an "internal error"; the words themselves are
// for the log and a report.
bool is_internal(std::string_view why);

// What stands in the place of a text that is not ours, by what it looks like: "<file>" | "<folder>" | "<address>" | "<text>".
const char* kind_of_text(std::string_view text);

}  // namespace bfuzed
