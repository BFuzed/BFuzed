#pragma once
// Tells when the other side of a connection has gone while the connection's own thread waits for something else. One thread waits for all of them together; there is no clock in it, and while nobody is watched it
// sleeps for good.
#include <cstdint>
#include <functional>

namespace bfuzed::peer_watch {
// `gone` is called once, on the thread that watches: it has to be quick (it wakes somebody). A connection that is gone already: at once.
void add(uintptr_t socket, std::function<void()> gone);
// When this returns `gone` is not running and will not be called any more. (Called from within `gone` it only forgets the connection.)
void remove(uintptr_t socket);

}  // namespace bfuzed::peer_watch
