#pragma once
// A sentence with keys in a small window of its own, for the moments when the main window cannot be there yet. It looks like the main window without a page.
#include <string>
#include <vector>

#include "look.hpp"

namespace bfuzed::studio {
// Comes back when a key was pressed, with its number, or the window was closed: -1.
int ask(const std::string& title, const std::string& text, const std::vector<std::string>& keys, const Theme& t);

}  // namespace bfuzed::studio
