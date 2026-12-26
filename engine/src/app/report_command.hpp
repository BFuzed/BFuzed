#pragma once
// Reports of a user's own will (server/reports.hpp) for whoever sits at a terminal and has no page: `bfuzed report 12` shows an error as it would be sent, asks, and sends it; `bfuzed --reports faults` answers
// what the interface asks in a small window. With a server that runs with this folder both are a word to it. Without one they do it themselves: a start that has failed can be told, too.
#include <string>
#include <vector>

namespace bfuzed::commands {
bool is_about_reports(const std::vector<std::string>& words); // --send-report, or --reports and nothing that starts something
// Exit codes: 0 done, 1 it said why not, 2 wrong words.
int about_reports(const std::vector<std::string>& words, const std::string& user_data);

// The words for a program that works in this terminal: where its errors go, so that the server and `bfuzed report` find them.
std::string logs_folder(const std::string& user_data);
// "off", "faults", "all", as it is kept.
std::string kept_choice(const std::string& user_data);

}  // namespace bfuzed::commands
