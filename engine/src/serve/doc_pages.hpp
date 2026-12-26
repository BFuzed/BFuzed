#pragma once
// The "pages" selection of a PDF document: "1-5,8" style page lists.
#include <cstddef>
#include <string>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
// Turns the client's `pages` value (null pointer or JSON null = all pages) into the chosen pages (1-based, ascending, no repeats) of a
// document with `total` pages. `read_attr` receives the normalised list ("1,3-4") when pages were named, else it stays empty.
// False with the whole client message in `err` for an unusable value, a page past the end or more than `max_pages` chosen pages.
bool select_pages(const Json* want, int total, const std::string& name, size_t max_pages, std::vector<int>& chosen, std::string& read_attr,
                  std::string& err);

// How a `pages` value is written in the cache key: None, 'text' (repr), the raw number, True / False, or JSON for a list / object.
std::string pages_key_text(const Json* want);

}  // namespace bfuzed
