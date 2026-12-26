#pragma once
// Starts the HTTP front and runs the engine loop on the calling thread until the process ends.
#include <functional>
#include <string>

#include "engine.hpp"
#include "runtime/spec_stack.hpp"
#include "serve/api.hpp"
#include "tokenizer.hpp"

namespace bfuzed {
// parallel: requests decoded at once (1..8), 0 = what the engine chose during init (--parallel auto). finish: the end of the start (BFuzedEngine::finish), once the windows for several requests are made.
bool run_server(BFuzedEngine& engine, const BpeTokenizer& tok, SpecStack& decode, ServerOptions opt, int parallel, const std::function<bool(std::string&)>& finish, std::string& err);

}  // namespace bfuzed
