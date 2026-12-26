// BFuzed: the program that people start. The server lives here; what needs a card (one reply, a chat, the engine behind the server) is bfuzed-engine, a program of its own (app/engine_main.cpp).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "app/cli.hpp"
#include "app/commands.hpp"
#include "app/report_command.hpp"
#include "config/config_file.hpp"
#include "config/engine_config.hpp"
#include "config/option_table.hpp"
#include "platform/browser.hpp"
#include "platform/child.hpp"
#include "platform/firewall.hpp"
#include "product.hpp"
#include "server/library_line.hpp"
#include "server/reports_make.hpp"
#include "server/server.hpp"
#include "server/start_again.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/folders.hpp"
#include "util/run_log.hpp"

namespace {
using namespace bfuzed;

// `more`: what else can be tried when the model is not found
int in_the_terminal(std::vector<std::string> words, bool with_files, const std::string& more) {
    std::string err;
    if (int code = 2; with_files && !put_files(words, err, &code)) return cli::failed(err + (err.find("\ntry: ") == std::string::npos ? more : ""), code);         // the files of the level, wherever the library finds them
    if (with_files) {                                         // its errors lie where those of the server do, and are sent in the same way
        const std::string user_data = folders::user_data("");
        if (std::find(words.begin(), words.end(), "--logs-dir") == words.end()) words.insert(words.end(), {"--logs-dir", commands::logs_folder(user_data)});
        const std::string command = commands::kept_choice(user_data) == "off" ? report_command() : std::string();
#ifdef _WIN32
        _putenv_s("BFUZED_SEND_REPORT", command.c_str());
#else
        ::setenv("BFUZED_SEND_REPORT", command.c_str(), 1);
#endif
    }
    const int code = run_in_terminal(folders::engine_program(), words, err);
    return code >= 0 || err.empty() ? code : cli::failed("the engine cannot be started: " + err + "\ntry: unpack the archive again over this folder; models and settings stay");
}

int serve(config::EngineConfig& c, int argc, char** argv, const std::vector<std::string>& words) {
    std::string err;
    config::ConfigFile file;
    if (!c.config_path.empty()) {                             // its words stand before those of the command line, so these win
        if (!config::read_config_file(c.config_path, file, err)) return cli::failed(err, 2);
        std::vector<std::string> all = file.shared;
        all.insert(all.end(), words.begin(), words.end());
        std::vector<const char*> args = {argv[0]};
        for (const std::string& w : all) args.push_back(w.c_str());
        c = config::EngineConfig();
        if (!config::parse_args(static_cast<int>(args.size()), args.data(), c, err)) return cli::failed(err, 2);
    }
    (void)argc;
    console::set_verbose(c.log.verbose);
    if (!c.log.level.empty() && !c.log.verbose) console::set_level(c.log.level == "error" ? console::Level::Error : c.log.level == "warning" ? console::Level::Warning : console::Level::Info);
    if (!c.log.folder.empty()) runlog::set_folder(c.log.folder);
    runlog::set_fact("Command line", runlog::masked_command_line(words));
    fault::catch_crashes();
    if (c.log.record && !runlog::record("server", err, c.log.file)) return cli::failed(err);
    if (!config::validate_shared(c, err)) return cli::failed(err, 2);                                        // (what a single model does not take is left out for it, and said: config/user_settings.hpp)
    const bool second = has_first_process();
    const int code = run_server(c, words, file);
    return code == kStartAgain && !second ? start_again(words, c.server.owner != 0) : code;
}

}  // namespace

int main(int argc, char** argv) {
    console::begin();
    config::EngineConfig c;
    std::string err;
    const std::vector<std::string> typed(argv + 1, argv + argc), words = config::usual_words(typed);
    if (words.size() == 2 && words[0] == "--firewall") return firewall_command(words[1]);                   // started by our own page, with the rights of the administrator: this and nothing else
    if (const bool reports = commands::is_about_reports(words); reports || commands::is_one(words)) {
        const auto home = std::find(words.begin(), words.end(), "--home");
        if (!folders::choose_home(home != words.end() && home + 1 != words.end() ? home[1] : std::string(), err)) return cli::failed(err);
        return reports ? commands::about_reports(words, folders::user_data("")) : commands::run(words, folders::user_data(""));
    }
    if (!words.empty() && !words[0].empty() && words[0][0] != '-') {
        const std::string here = config::nearest_option(words[0]);
        return cli::failed("unknown command '" + words[0] + "'\ntry: " + (here.empty() ? "bfuzed --help" : here), 2);
    }
    if (!config::parse_args(argc, argv, c, err)) return cli::failed(err, 2);
    if (words.empty() && own_console()) c.mode = config::RunMode::Serve, c.server.open = true;                      // a double click
    if (c.show_version) return std::printf("%s %s\n", kProductName, kProductVersion), 0;
    if (c.show_help) {
        std::string help = c.show_help_json ? config::help_json() : config::usage_text(c.help_word);
        if (c.help_word == "all") help += commands::kHelp;
        std::stringstream lines(c.help_word.empty() || c.help_word == "all" || c.show_help_json ? "" : commands::kHelp);
        for (std::string line; std::getline(lines, line);)
            if (line.compare(0, 9, "  bfuzed ") == 0 && line.find(c.help_word) != std::string::npos) help += line + "\n";
        if (help.empty()) return std::printf("nothing about '%s'; every option: bfuzed --help all\n", c.help_word.c_str()), 1;
        std::fputs(help.c_str(), stdout);
        return 0;
    }
    if (c.mode != config::RunMode::Serve && !c.config_path.empty()) return cli::failed("--config is for the server\ntry: bfuzed serve --config <file>", 2);
    if (!folders::choose_home(c.server.home, err)) return cli::failed(err);
    if (c.mode == config::RunMode::Serve) return serve(c, argc, argv, words);
    const bool a_word = typed.size() > 1 && typed[0] == "run" && !typed[1].empty() && typed[1][0] != '-' && (typed.size() == 2 || typed[2].compare(0, 1, "-") == 0);
    return in_the_terminal(words, c.mode != config::RunMode::TokenizeOnly, a_word ? "\ntry: bfuzed run -p \"" + typed[1] + "\"" : "");               // (one word is the name of a model)
}
