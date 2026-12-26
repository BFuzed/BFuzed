#pragma once
// How far a model has been read while an engine starts, for the server in front of it (server/engine_host.hpp): a line of the engine's talk every quarter of a second. An engine without a server says nothing.
#include <cstdint>
#include <string>

namespace bfuzed::load_progress {
void begin(const std::string& model_file);                    // the start: all of the file is going to be read, as far as anybody knows now
void less(uint64_t bytes);                                    // so much of it stays where it is
void read(uint64_t bytes);                                    // a piece has come from a drive (every reader of files says so)
void end();                                                   // the engine is ready, or it has failed
// A start that first writes a copy of the model goes through the file more than once: from now on what is read fills the bar from where the part before ended up to this share of it. The next begin() goes on from
// there, up to the end.
void up_to(double share);

// The parts of a start, for the log: from now on it is at `what` (a few words), and the part before has ended. What came before the first one is the start of the program itself. told() says all of them in one
// line, with their seconds, the short ones together; nothing without parts.
void step(const char* what);
void told();
bool go_on(const char* what, std::string& err);               // step(); false, with the words for it, when the start has been given up meanwhile

// Nobody wants this start any more. From now on until the end of the load no reader of files begins a read (given_up), and the loaders end as they do when a drive fails: what they hold is given back.
void give_up();
bool given_up();

// The line, and what the server reads in it: false: another line. `copy`: a copy of the model is written first, so this start takes longer than the model does otherwise.
bool parse(const std::string& line, uint64_t& read, uint64_t& of, bool& copy);

}  // namespace bfuzed::load_progress
