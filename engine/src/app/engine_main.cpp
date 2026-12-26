// bfuzed-engine: everything that touches a card. The program for the model that was chosen: one reply, a chat, or the engine behind the server. People start `bfuzed`, which starts this one.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "app/cli.hpp"
#include "config/engine_config.hpp"
#include "config/option_table.hpp"
#include "lora/lora_report.hpp"
#include "memory/reports.hpp"
#include "models/muse/run.hpp"
#include "models/qwen/run.hpp"
#include "product.hpp"
#include "serve/follow_server.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/run_log.hpp"

int main(int argc, char** argv) {
    using namespace bfuzed;
    console::begin();
    // Not a start: what the computer has, and what a model would take on it. One line of JSON for each thing said.
    if (const std::string first = argc > 1 ? argv[1] : ""; first == "--cards" || first == "--check-computer") return report_computer(first, std::vector<std::string>(argv + 2, argv + argc));
    else if (first == "--plan") return report_plan(std::vector<std::string>(argv + 2, argv + argc));
    else if (first == "--check-lora") return lora::report_lora(std::vector<std::string>(argv + 2, argv + argc));
    if (std::find(argv + 1, argv + argc, std::string_view("--behind-server")) != argv + argc) console::speak_to_server();                                              // before anything can be wrong with the other words
    config::EngineConfig c;
    std::string err;
    if (!config::parse_args(argc, argv, c, err)) return cli::failed(err, 2);
    if (c.show_version) return std::printf("%s %s\n", kProductName, kProductVersion), 0;
    if (c.show_help) {
        std::fputs((c.show_help_json ? config::help_json() : config::usage_text(c.help_word)).c_str(), stdout);
        return 0;
    }
    // The log of this run (util/run_log.hpp). An engine behind the server says everything to that one, which keeps it.
    console::set_verbose(c.log.verbose);
    if (!c.log.level.empty() && !c.log.verbose) console::set_level(c.log.level == "error" ? console::Level::Error : c.log.level == "warning" ? console::Level::Warning : console::Level::Info);
    if (!c.log.folder.empty()) runlog::set_folder(c.log.folder);
    runlog::set_fact("Command line", runlog::masked_command_line(config::usual_words(std::vector<std::string>(argv + 1, argv + argc))));
    if (const char* const command = std::getenv("BFUZED_SEND_REPORT"); command && !c.server.behind_server) fault::offer_with(command);                               // `bfuzed` started this one, and sends
    fault::catch_crashes();
    if (c.log.record && !c.server.behind_server && !runlog::record(c.mode == config::RunMode::Serve ? "server" : c.mode == config::RunMode::Chat ? "chat" : "reply", err, c.log.file)) return cli::failed(err);
    if (c.server.behind_server) c.server.api_key = follow_server();
    const bool muse = config::file_arch(c.paths.model) == kArchMuseGlimmer30b;
    if (const std::string choice = config::model_choice_message(c.paths); !choice.empty() && (muse || c.mode != config::RunMode::TokenizeOnly)) return cli::failed(choice, 2);
    return muse ? muse::run(c) : qwen::run(c);
}
