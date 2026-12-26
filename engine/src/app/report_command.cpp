#include "app/report_command.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <memory>
#include <optional>

#include "config/user_settings.hpp"
#include "platform/helper.hpp"
#include "platform/port.hpp"
#include "serve/api_json.hpp"
#include "serve/relay.hpp"
#include "server/cards_module.hpp"
#include "server/library_line.hpp"
#include "server/library_parts.hpp"
#include "server/reports.hpp"
#include "server/reports_make.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/folders.hpp"
#include "util/json_out.hpp"
#include "util/run_log.hpp"

namespace bfuzed::commands {
namespace {
namespace fs = std::filesystem;

constexpr int kAnswer = 30000;                                // ms: the server may wait ten seconds for the receiver, and look at the card before
constexpr size_t kListed = 10;

int failed(const std::string& why, int code = 1) {
    console::problem("%s\n", why.c_str());
    return code;
}

fs::path path_of(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string text_of(const fs::path& p) {
    const std::u8string s = fs::path(p).make_preferred().u8string();
    return {s.begin(), s.end()};
}

std::string when_text(double t) {                             // "today 14:07", "25 December 14:07"
    const std::time_t at = static_cast<std::time_t>(t), now = std::time(nullptr);
    std::tm a{}, b{};
#ifdef _WIN32
    localtime_s(&a, &at), localtime_s(&b, &now);
#else
    localtime_r(&at, &a), localtime_r(&now, &b);
#endif
    char s[80];
    std::strftime(s, sizeof(s), a.tm_yday == b.tm_yday && a.tm_year == b.tm_year ? "today %H:%M" : "%d %B %H:%M", &a);
    return s[0] == '0' ? s + 1 : s;
}

// The copy of a report, UserData/reports/<day>_<kind>_<id>.txt. Empty: it is not there.
std::string copy_of(const std::string& user_data, const std::string& id) {
    std::error_code ec;
    const std::string end = "_" + id + ".txt";
    if (!id.empty())
        for (fs::directory_iterator it(path_of(user_data) / "reports", ec), none; !ec && it != none; it.increment(ec))
            if (const std::string name = text_of(it->path().filename()); name.size() > end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0) return text_of(it->path());
    return {};
}

// "It did not get through: there is no connection. BFuzed tries again tomorrow." -> "Not sent: there is no connection. BFuzed tries again tomorrow."
std::string not_sent(const std::string& why) {
    constexpr std::string_view kNot = "It did not get through: ";
    return why.compare(0, kNot.size(), kNot) == 0 ? "Not sent: " + why.substr(kNot.size()) : "Not sent. " + why;
}

// "bfuzed report <number>", "bfuzed --reports off", with the folder when this one is not the usual
std::string call(const std::string& words) {
    std::string s = report_command();
    return s.replace(s.find("report #"), 8, words);
}

// Whoever shows the report about an error and sends it: the server that runs with this folder, or this program by itself.
class Sender {
public:
    virtual ~Sender() = default;
    virtual std::string sent(const std::string& error) = 0;   // the id of its report, when it has gone; empty: it has not
    virtual bool show(const std::string& error, std::string& text, std::string& err) = 0;
    virtual bool send(const std::string& error, std::string& id, std::string& err) = 0;                    // exactly what show() has given. `err`: whole sentences
};

class ByServer : public Sender {
public:
    explicit ByServer(int port) : port_(port) {}
    std::string sent(const std::string& error) override {
        const Json j = ask("GET", "/v1/monitor?topics=errors").second;
        const Json *t = j.get("topics"), *e = t ? t->get("errors") : nullptr, *files = e ? e->get("files") : nullptr, *f = files ? files->get(error) : nullptr, *id = f ? f->get("sent") : nullptr;
        return id && id->is_str() ? id->s : "";
    }
    bool show(const std::string& error, std::string& text, std::string& err) override {
        EngineReply r;
        if (!engine_call(port_, "", "GET", "/v1/reports/preview?kind=fault&fault=" + error, "", kAnswer, r)) return err = kSilent, false;
        if (r.status != 200) return err = why(r), false;
        text = r.body;
        return true;
    }
    bool send(const std::string& error, std::string& id, std::string& err) override {
        const auto [r, j] = ask("POST", "/v1/reports/send", JsonObject()("fault", error).str());
        if (const Json* x = j.get("id"); x && x->is_str()) id = x->s;                                     // (its copy is found by it)
        if (r.status != 200) return err = not_sent(r.status ? why(r) : kSilent), false;
        return true;
    }
    // {"choice": ...} as the small window gives it, and the setting itself when it is taken back
    bool answer(const std::string& choice, std::string& err) {
        EngineReply r;
        if (choice == "off" && (r = ask("POST", "/v1/settings", "{\"set\":{\"reports\":\"off\"}}").first).status != 200) return err = r.status ? why(r) : kSilent, false;
        r = ask("POST", "/v1/reports/answer", JsonObject()("choice", choice == "off" ? "never" : choice).str()).first;
        if (r.status != 200) return err = r.status ? why(r) : kSilent, false;
        return true;
    }

private:
    static constexpr const char* kSilent = "The server does not answer.";
    std::pair<EngineReply, Json> ask(const std::string& method, const std::string& path, const std::string& body = {}) const {
        EngineReply r;
        Json j;
        std::string err;
        if (!engine_call(port_, "", method, path, body, kAnswer, r)) r = {};
        json_parse(r.body, j, err);
        return {r, j};
    }
    static std::string why(const EngineReply& r) {
        Json j;
        std::string err;
        json_parse(r.body, j, err);
        const Json *e = j.get("error"), *m = e ? e->get("message") : nullptr;
        return m && m->is_str() ? m->s : "The server answered with an error (" + std::to_string(r.status) + ").";
    }
    const int port_;
};

// "Qwen 4 35B BFuzed6.59", or "Qwen4-35B-A3B, BFuzed6.59" as an engine in the terminal says it: the id of the level. No folder is looked at.
std::string level_id(const std::string& model) {
    const auto plain = [](const std::string& s) {
        std::string r;
        for (const char c : s)
            if (c != ' ' && c != '-' && c != '_') r += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        return r;
    };
    const size_t at = model.rfind("BFuzed");
    if (at == std::string::npos) return {};
    const std::string level = model.substr(at, model.find(' ', at) - at), name = plain(model);
    const std::shared_ptr<const Catalog> all = shelf::complete(packaged_catalog());
    for (const CatalogFamily& f : all->families)
        for (const std::string& known : {plain(f.title), plain(f.name)})
            if (!known.empty() && name.compare(0, known.size(), known) == 0) return f.id + "/" + level;
    return {};
}

class ByItself : public Sender {
public:
    explicit ByItself(const std::string& user_data) : user_data_(user_data), reports_({user_data + "/reports.json", user_data + "/reports", {}, {}}) {
        std::string note;
        reports_.read(note);
        if (!note.empty()) console::warn("%s\n", note.c_str());
    }
    std::string sent(const std::string& error) override { return reports_.sent_for(error); }
    bool show(const std::string& error, std::string& text, std::string& err) override {
        if (reports_.copy(reports_.waiting_for(error), text)) return true;                                  // it was tried before: the same one goes again
        number_ = reports_.number(), day_ = error_day(error);
        if (day_.empty()) day_ = reports_.today();
        made_ = make_fault(number_, day_, error, facts());
        if (made_.text.empty()) return err = "The file of this error is damaged.", false;
        reports_.shown();
        text = made_.text;
        return true;
    }
    bool send(const std::string& error, std::string& id, std::string& err) override {
        id = reports_.waiting_for(error);
        std::string text = made_.text;
        if (!id.empty()) reports_.copy(id, text);
        else id = reports_.begin(ReportKind::Fault, day_, error, made_.about, number_, text, true, err);
        if (id.empty()) return false;
        const ReportOutcome o = outcome_of(post_report("/v1/report", text, true, {}));
        if (o.state == SentReport::Waiting) reports_.failed(), err = "Not sent: " + o.trouble + ". Try again later.";
        else reports_.ended(id, o.state), err = "Not sent. " + o.trouble;
        return o.state == SentReport::Sent;
    }

private:
    ReportFacts facts() const {
        ReportFacts f;
        std::error_code ec;
#ifdef _WIN32
        f.edition = fs::exists(path_of(folders::root()) / "BFuzed Studio.exe", ec) ? "windows-studio" : "windows";
#else
        f.edition = "linux";
#endif
        Cards all;
        if (const std::optional<std::string> said = ask_helper(folders::engine_program(), {"--cards"}, 10.0); said && read_cards(said->substr(0, said->find_first_of("\r\n")), all))
            for (const Card& k : all.cards)
                if (k.supported) f.cards.push_back({k.name, k.total, all.driver, k.link});
        f.logs = runlog::folder();
        f.level_of = level_id;
        f.set = [folder = user_data_](const std::string& family) {
            config::UserSettings settings(folder, {});
            std::vector<std::string> notes;
            settings.open(notes);
            return not_auto(settings.topic(config::family_of(family)));
        };
        return f;
    }

    const std::string user_data_;
    Reports reports_;
    std::string number_, day_;
    MadeReport made_;
};

void list(const std::vector<runlog::File>& errors, Sender& sender) {
    int shown = 0;
    for (const runlog::File& f : errors) {
        if (!f.number) continue;                              // (a file of an older version: the interface shows it)
        if (++shown > static_cast<int>(kListed)) break;
        const std::string about = f.title + (f.model.empty() ? "" : ", " + f.model), gone = sender.sent(f.name).empty() ? "" : "  (sent)";
        console::say("  %4u  %-18s  %s%s\n", f.number, when_text(f.time).c_str(), about.c_str(), gone.c_str());
    }
}

// `yes`: without a question; `ask`: with one although there is no terminal (a program that shows the text by itself writes the answer).
int send(const std::string& id, bool yes, bool ask, const std::string& user_data, int port) {
    std::unique_ptr<Sender> sender;
    if (port) sender = std::make_unique<ByServer>(port);
    else sender = std::make_unique<ByItself>(user_data);
    const std::vector<runlog::File> all = runlog::files(runlog::Kind::Errors);                               // the newest first
    const std::string error = id != "last" ? fault::find(id) : all.empty() ? std::string() : all[0].name;
    if (error.empty()) {
        std::error_code ec;
        if (const fs::path beside = path_of(folders::root()) / "UserData"; folders::home_is() == folders::HomeIs::OwnNoRight && fs::exists(beside, ec))
            return failed("The folder '" + text_of(beside) + "' belongs to another user.\ntry: run this as the user who runs the server");
        const bool some = std::any_of(all.begin(), all.end(), [](const runlog::File& f) { return f.number > 0; });
        if (!id.empty() && id != "last") console::problem("No error %s%s\n", id.c_str(), some ? "; the newest:" : ".");
        if (!some) return id.empty() || id == "last" ? (console::say("no errors on this computer\n"), id.empty() ? 0 : 1) : 1;
        if (id.empty()) console::say("newest errors:\n");
        list(all, *sender);
        console::say("to report one: %s\n", call("report <number>").c_str());
        return id.empty() ? 0 : 1;
    }
    if (const std::string gone = sender->sent(error); !gone.empty()) {
        const std::string copy = copy_of(user_data, gone);
        console::say("already sent%s%s\n", copy.empty() ? "" : ": ", copy.c_str());
        return 0;
    }

    std::string text, err, report;
    if (!sender->show(error, text, err)) return failed(err);
    std::fwrite(text.data(), 1, text.size(), stdout);
    if (text.back() != '\n') std::fputc('\n', stdout);
    std::fflush(stdout);
    if (!yes) {
        if (!ask && !console::interactive()) {
            console::say("\nnot sent; --yes sends it without asking\n");
            return 1;
        }
        console::say("\nThis is all that is sent. Send? [y/N] ");
        std::string line;
        if (!console::read_line(line) || (line != "y" && line != "Y" && line != "yes")) return console::say("not sent\n"), 1;
    }
    const bool gone = sender->send(error, report, err);
    if (yes) console::say("\n");
    if (!gone) return failed(err);
    const std::string copy = copy_of(user_data, report);
    console::say("sent%s%s\n", copy.empty() ? "" : "; a copy: ", copy.c_str());
    return 0;
}

int answer(const std::string& choice, const std::string& user_data, int port) {
    if (choice != "off" && choice != "faults" && choice != "all") return failed("--reports expects off, faults or all" + (choice.empty() ? "" : ", got '" + choice + "'"), 2);
    std::string err;
    if (port) {
        if (!ByServer(port).answer(choice, err)) return failed(err);
    } else {
        config::UserSettings settings(user_data, {});
        std::vector<std::string> notes;
        settings.open(notes);
        std::string said;
        config::UserSettings::Refused no;
        Json body;
        json_parse(JsonObject()("set", JsonObject()("reports", choice)).str(), body, err);
        if (!settings.change(body, said, no)) return failed(no.message);
        Reports reports({user_data + "/reports.json", user_data + "/reports", {}, {}});
        std::string note;
        reports.read(note);
        reports.chosen(choice);
        reports.answered(choice == "off" ? Reports::Answer::Never : Reports::Answer::Yes);
    }
    if (choice == "off") console::say("nothing is sent, and you are not asked again\n");
    else console::say("thank you: %s are sent from now on (%s: stop)\n", choice == "faults" ? "errors" : "speeds and errors", call("--reports off").c_str());
    return 0;
}

}  // namespace

bool is_about_reports(const std::vector<std::string>& words) {
    if (std::find(words.begin(), words.end(), "--send-report") != words.end()) return true;
    if (std::find(words.begin(), words.end(), "--reports") == words.end()) return false;
    for (size_t i = 0; i < words.size(); i += 2)              // nothing else than the choice, and the folder it is for
        if (words[i] != "--reports" && words[i] != "--home") return false;
    return true;
}

int about_reports(const std::vector<std::string>& words, const std::string& user_data) {
    std::string id, choice;
    bool yes = false, ask = false, one = false;
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        const bool more = i + 1 < words.size() && words[i + 1].compare(0, 2, "--") != 0;
        if (w == "--yes") yes = true;
        else if (w == "--ask") ask = true;
        else if (w == "--send-report") one = true, id = more ? words[++i] : "";
        else if (w == "--reports") choice = more ? words[++i] : "";
        else if (w == "--home") i += more;                    // (looked at before)
        else return failed("Unknown option " + w + "\ntry: " + call("report <number|last> [--yes]"), 2);
    }
    runlog::set_folder(logs_folder(user_data));
    const std::optional<RunningServer> there = running_server(user_data);
    const int port = there ? (there->port ? there->port : there->page_port) : 0;
    return one ? send(id, yes, ask, user_data, port) : answer(choice, user_data, port);
}

std::string logs_folder(const std::string& user_data) {
    config::UserSettings settings(user_data, {});
    std::vector<std::string> notes;
    settings.open(notes);
    const std::string chosen = settings.chosen("logs-dir", config::Qwen);
    return chosen.empty() ? folders::user_data("logs") : chosen;
}

std::string kept_choice(const std::string& user_data) {
    config::UserSettings settings(user_data, {});
    std::vector<std::string> notes;
    settings.open(notes);
    const std::string choice = settings.chosen("reports", config::Qwen);
    return choice.empty() ? "off" : choice;
}

}  // namespace bfuzed::commands
