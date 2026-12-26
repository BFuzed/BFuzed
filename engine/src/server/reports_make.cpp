#ifdef _WIN32
#include "platform/os.hpp"
#else
#include <gnu/libc-version.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include "server/reports_make.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <utility>

#include "memory/memory_now.hpp"
#include "platform/https.hpp"
#include "platform/processor.hpp"
#include "product.hpp"
#include "serve/api_json.hpp"
#include "server/logs_read.hpp"
#include "server/timers.hpp"
#include "util/clean_log.hpp"
#include "util/folders.hpp"
#include "util/gzip.hpp"
#include "util/run_log.hpp"
#include "util/whole_file.hpp"

namespace fs = std::filesystem;

namespace bfuzed {
namespace {
fs::path path_of(const std::string& s) { return {std::u8string(s.begin(), s.end())}; }
std::string utf8(const fs::path& p) { const std::u8string s = p.u8string(); return {s.begin(), s.end()}; }

std::string system_now() {                                    // "Windows 11 26100", "Linux 6.8, glibc 2.39"
#ifdef _WIN32
    struct Version { ULONG size, major, minor, build, platform; WCHAR text[128]; } v{};
    v.size = sizeof(v);
    using Get = LONG(WINAPI*)(Version*);
    const HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    const auto get = nt ? reinterpret_cast<Get>(reinterpret_cast<void*>(GetProcAddress(nt, "RtlGetVersion"))) : nullptr;
    if (!get || get(&v) != 0) return "Windows";
    return "Windows " + std::to_string(v.build >= 22000 ? 11 : v.major) + " " + std::to_string(v.build);
#else
    utsname u{};
    int major = 0, minor = 0, c_major = 0, c_minor = 0;
    if (::uname(&u) != 0 || std::sscanf(u.release, "%d.%d", &major, &minor) != 2) return "Linux";
    std::string s = "Linux " + std::to_string(major) + "." + std::to_string(minor);
    if (std::sscanf(gnu_get_libc_version(), "%d.%d", &c_major, &c_minor) == 2) s += ", glibc " + std::to_string(c_major) + "." + std::to_string(c_minor);
    return s;
#endif
}

// What has gone wrong and what the program was doing, by the title of an error, which is one of ours.
struct Known { const char* title; ReportFaultKind kind; const char* state; };                  // state: when nothing better is known
constexpr Known kKnown[] = {{"The engine stopped unexpectedly", ReportFaultKind::EngineEnded, "ready"}, {"BFuzed stopped unexpectedly", ReportFaultKind::Server, "server"}, {"Server error", ReportFaultKind::Server, "server"},
                            {"Port is taken", ReportFaultKind::Server, "server"}, {"Not enough VRAM", ReportFaultKind::OutOfVram, "loading"}, {"Not enough RAM", ReportFaultKind::OutOfRam, "loading"},
                            {"Damaged model file", ReportFaultKind::DamagedFile, "loading"}, {"Damaged weights in memory", ReportFaultKind::DamagedFile, "working"}, {"Model file not found", ReportFaultKind::LoadFailed, "loading"},
                            {"Model did not load", ReportFaultKind::LoadFailed, "loading"}, {"Drive error", ReportFaultKind::Drive, "working"}, {"GPU error", ReportFaultKind::EngineEnded, "working"},
                            {"Request failed", ReportFaultKind::RequestFailed, "working"}, {"Engine error", ReportFaultKind::EngineEnded, "ready"}, {"Update failed", ReportFaultKind::Server, "server"},
                            {"Download failed", ReportFaultKind::Server, "server"}, {"Damaged download", ReportFaultKind::DamagedFile, "server"}, {"Page error", ReportFaultKind::Page, "server"}};

std::vector<std::string> lines_of(std::string_view text) {
    std::vector<std::string> all;
    while (!text.empty()) {
        const size_t end = std::min(text.find('\n'), text.size());
        std::string_view line = text.substr(0, end);
        text.remove_prefix(std::min(end + 1, text.size()));
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        all.emplace_back(line);
    }
    return all;
}

void runs(ReportFault& r, const std::string& level, const ReportFacts& facts) {                                // with this level, and what is not Auto for it
    if (level.empty()) return;
    const std::string family = level.substr(0, level.find('/'));
    r.level = report_level(level);
    if (facts.set) r.settings = report_settings(config::family_of(family), facts.set(family));
}

}  // namespace

ReportHead report_head(const std::string& number, const std::string& day, const ReportFacts& facts) {
    const ProcessorFacts p = processor_facts();
    ReportHead h;
    h.number = number, h.day = day, h.version = kProductVersion, h.edition = facts.edition, h.system = system_now();
    h.cards = facts.cards, h.drive = facts.drive;
    h.cores = p.cores, h.vectors = p.vectors, h.ram = host_total_now();
    return h;
}

std::string error_day(const std::string& error) {
    const size_t at = error.find('_') + 1;
    const std::string day = at && error.size() > at + 10 && error[at + 10] == '_' ? error.substr(at, 10) : std::string();
    return day.size() == 10 && day[4] == '-' && day[7] == '-' ? day : std::string();
}

MadeReport make_fault(const std::string& number, const std::string& day, const std::string& error, const ReportFacts& facts) {
    std::string text, err, clean;
    ErrorFile f;
    if (!runlog::read(runlog::Kind::Errors, error, 0, text, err) || !read_error(text, f)) return {};
    ReportFault r;
    const auto known = std::find_if(std::begin(kKnown), std::end(kKnown), [&](const Known& k) { return f.title == k.title; });
    if (known != std::end(kKnown)) r.kind = known->kind, r.state = known->state, r.sentence = f.title + ".";
    else r.sentence = "An error without a name.";
    if (!f.requests.empty() && r.state != std::string("server")) r.state = "working";
    if (f.message.rfind("The engine stopped while it was starting", 0) == 0) r.state = "loading";
    if (facts.level_of && !f.model.empty()) runs(r, facts.level_of(f.model), facts);
    if (read_whole(facts.logs + "/clean/errors/" + error, clean, err) == FileRead::Yes) {
        std::vector<std::string> lines = lines_of(clean);
        if (!lines.empty() && !lines[0].empty()) r.sentence = lines[0];
        const size_t from = std::min<size_t>(2, lines.size());
        r.before.assign(lines.begin() + static_cast<std::ptrdiff_t>(std::max(from, lines.size() > kFaultLines ? lines.size() - kFaultLines : 0)), lines.end());
    }
    return {fault_text(report_head(number, day, facts), r), r.sentence};
}

std::string make_example(const std::string& number, const std::string& day, const std::string& level, const std::string& state, const ReportFacts& facts) {
    ReportFault r;
    r.kind = ReportFaultKind::EngineEnded, r.state = state, r.sentence = "The engine stopped unexpectedly.";
    runs(r, level, facts);
    for (const runlog::CleanLine& line : runlog::clean_before(wall_now(), kFaultLines)) r.before.push_back(runlog::clean_text(line));
    return fault_text(report_head(number, day, facts), r);
}

std::string make_summary(const std::string& number, const std::string& day, ReportDay figures, const ReportFacts& facts) {
    if (figures.levels.empty()) return {};
    figures.said = report_said(runlog::clean_day(day));
    return summary_text(report_head(number, day, facts), figures);
}

std::string make_log(const std::string& number, const std::string& day, const std::vector<std::string>& levels, const ReportFacts& facts) {
    const std::string lines = runlog::clean_day(day);
    if (lines.empty()) return {};
    const ReportHead head = report_head(number, day, facts);
    for (size_t most = kLogMost;; most /= 2) {
        std::string text = log_text(head, levels, lines, most);
        if (most <= 64 * 1024 || gzip(text).size() <= kLogPacked) return text;
    }
}

ReportAnswer post_report(const std::string& path, const std::string& body, bool packed, std::stop_token stop) {
    https::Sender sender;
    const std::stop_callback ends(stop, [&sender] { sender.cancel(); });
    https::Post p;
    p.path = path, p.type = packed ? "text/plain; charset=utf-8" : "application/json", p.encoding = packed ? "gzip" : "", p.body = packed ? gzip(body) : body;
    ReportAnswer a;
    const https::Answer r = sender.post(std::move(p), a.body);
    a.status = r.status;
    if (r.status == 0) {
        switch (r.trouble) {
            case https::Trouble::NoLibrary: a.trouble = "libcurl is missing on this computer"; break;
            case https::Trouble::Timeout: case https::Trouble::Broken: a.trouble = "there was no answer"; break;
            case https::Trouble::Certificate: a.trouble = "the connection is not safe"; break;
            default: a.trouble = "there is no connection";
        }
    }
    return a;
}

ReportOutcome outcome_of(const ReportAnswer& a) {
    Json j;
    std::string err;
    if (!json_parse(a.body, j, err)) j = Json();
    const auto words = [&j](const char* name) { const Json* v = j.get(name); return v && v->is_str() ? v->s : std::string(); };
    bool ok = false;
    json_bool(j.get("ok"), ok);
    if (a.status == 200 && ok) return {SentReport::Sent, "", words("want") == "log"};
    if (a.status == 200) return {SentReport::Waiting, "there was no answer", false};                        // somebody else has answered: a network that wants a sign-in first
    if (a.status == 0) return {SentReport::Waiting, a.trouble.empty() ? "there was no answer" : a.trouble, false};
    if (a.status >= 500 || a.status == 429 || a.status == 408) return {SentReport::Waiting, "no reports are taken at the moment", false};
    const std::string why = words("error");
    return {SentReport::Failed, "The report was refused" + (why.empty() ? " (" + std::to_string(a.status) + ")." : ": " + why), false};
}

Json not_auto(const std::string& topic) {
    Json j, all;
    std::string err;
    all.type = Json::Obj;
    if (!json_parse(topic, j, err)) return all;
    if (const Json* items = j.get("items"))
        for (const auto& [key, i] : items->o) {
            const Json *const v = i.get("value"), *const scope = i.get("scope");
            if (v && v->type != Json::Null && !(scope && scope->s == "studio")) all.o.emplace_back(key, *v);
        }
    return all;
}

bool seen_in_terminal() {
#ifdef _WIN32
    DWORD mode = 0;
    return GetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), &mode) != 0;
#else
    return ::isatty(STDERR_FILENO) != 0;
#endif
}

std::string report_command() {
    std::string home;
    if (folders::home_is() == folders::HomeIs::Asked) home = utf8(path_of(folders::home()).make_preferred());
    if (home.find(' ') != std::string::npos) home = "\"" + home + "\"";
    return "bfuzed report #" + (home.empty() ? "" : " --home " + home);
}

}  // namespace bfuzed
