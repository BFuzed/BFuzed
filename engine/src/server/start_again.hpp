#pragma once
// Starting the server anew: somebody wants it ("Restart"), or another version of the program has taken its place.
//
// The process that was started first stays, because a terminal, a service manager or Studio waits for it. When the server in it has ended, it starts the program at the top with the same words as its child, and waits.
// When that one is to be started anew it ends with kStartAgain, and the first process starts the next one: there are never more than these two. Each of them learns when the other one has gone: the first process ends
// with the exit code of the last server, and a server whose first process was ended from outside ends in order.
//
// A new version has a minute to say that it can be reached. One that ends before, or says nothing, gives its place back to the version before (server/versions.hpp), which is started instead.
//
// A server that belongs to Studio needs nobody who waits: the first process watches over a new version until that can be reached, and ends; Studio finds it there. When it is only to begin anew, Studio starts it.
#include <string>
#include <vector>

namespace bfuzed {
// When run_server() has come back with kStartAgain. The exit code of this process. `words`: its command line, without the program. `owned`: it belongs to Studio.
int start_again(const std::vector<std::string>& words, bool owned);

// ---- in the server that was started so ----

// A process waits for this one and starts the next: kStartAgain is enough. The first call, early in the life of the server, begins to watch that process.
bool has_first_process();
// The server can be reached.
void tell_first_process();

}  // namespace bfuzed
