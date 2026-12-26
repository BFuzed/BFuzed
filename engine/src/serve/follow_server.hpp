#pragma once
// The engine's side of being started by a server: whose requests it takes, and when it is not wanted any more.
#include <string>

namespace bfuzed {
// Reads the key that every request will have to bring: the first line of the standard input (a command line could be read by every user of the computer). From then on this process ends in an orderly way as soon as
// the server lets go of it or is gone itself, also while the model loads (load_progress::give_up): a load that is cut off by force leaves the driver with reads and copies under way.
//   Windows: the environment variable BFUZED_LET_GO names two inherited handles in decimal, "<event>,<process>": the event is set when the engine is not wanted any more, the process is the server.
//   Linux:   the server closes its end of the standard input, or the system does when it ends.
// One thread waits for that; there is no clock. Without a server (somebody has started this engine by hand) the key is empty and nobody waits.
std::string follow_server();

}  // namespace bfuzed
