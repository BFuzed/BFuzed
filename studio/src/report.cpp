#include "report.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include <utility>

#include "glance.hpp"
#include "grammar/json_value.hpp"
#include "hidden.hpp"
#include "util/folders.hpp"

namespace bfuzed::studio {
namespace {
namespace fs = std::filesystem;

constexpr ULONGLONG kAtMost_ms = 45000;                       // it looks at the card and waits ten seconds for the other side: whoever takes longer hangs
constexpr DWORD kStep_ms = 15;

fs::path path_of(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

Json read_json(const std::string& file) {
    std::ifstream f(path_of(file), std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json j;
    std::string err;
    if (text.empty() || !grammar::JsonReader::parse(text, j, err)) return {};
    return j;
}

// UserData/logs, or where the user wants the logs to be.
fs::path logs() {
    const Json all = read_json(folders::user_data("settings.json"));
    for (const char* const part : {"program", "computer"})
        if (const std::string chosen = text_at(at(&all, part), "logs-dir"); !chosen.empty()) return path_of(chosen);
    return path_of(folders::user_data("logs"));
}

bool drain(HANDLE pipe, std::string& to) {
    char piece[4096];
    DWORD there = 0, n = 0;
    const size_t before = to.size();
    while (PeekNamedPipe(pipe, nullptr, 0, nullptr, &there, nullptr) && there && ReadFile(pipe, piece, std::min<DWORD>(there, sizeof(piece)), &n, nullptr) && n) to.append(piece, n);
    return to.size() != before;
}

// The last line with something in it.
std::string last_line(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    const size_t at = s.find_last_of("\r\n");
    return at == std::string::npos ? s : s.substr(at + 1);
}

}  // namespace

std::string error_within(double seconds) {
    std::error_code ec;
    fs::file_time_type newest{};
    std::string name;
    for (fs::directory_iterator it(logs() / "errors", ec), end; !ec && it != end; it.increment(ec))
        if (const fs::file_time_type t = it->last_write_time(ec); !ec && it->path().extension() == ".log" && (name.empty() || t > newest)) newest = t, name = narrow(it->path().stem().wstring());
    if (name.empty() || std::chrono::duration<double>(fs::file_time_type::clock::now() - newest).count() > seconds) return {};
    const size_t at = name.rfind('_');                        // ..._2026-12-25_14-07-02_12: its number is the last part; a file of an older version ends with the time
    const std::string number = at == std::string::npos ? "" : name.substr(at + 1);
    return !number.empty() && std::all_of(number.begin(), number.end(), [](char c) { return c >= '0' && c <= '9'; }) ? number : "";
}

bool reports_are_known() {
    const Json j = read_json(folders::user_data("reports.json"));
    const Json* const seen = at(&j, "seen");
    return seen && seen->is(Json::Type::Bool) && seen->b;
}

struct Report::Talk {
    enum Answer { None, Yes, No };
    HWND window;
    unsigned which;
    std::wstring program;
    std::vector<std::wstring> words;
    Handle answered{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    std::atomic<Answer> answer{None};
};
struct Report::Word {
    bool asks = false, sent = false;
    std::string text;
};

void Report::begin(const std::wstring& program, const std::vector<std::wstring>& words) {
    drop();
    talk_ = std::make_shared<Talk>();
    talk_->window = window_, talk_->which = ++which_, talk_->program = program, talk_->words = words;
    std::thread(run, talk_).detach();
}

void Report::answer(bool yes) {
    if (!talk_) return;
    talk_->answer = yes ? Talk::Yes : Talk::No;
    SetEvent(talk_->answered.get());
    if (!yes) talk_.reset(), ++which_;
}

void Report::drop() { answer(false); }

void Report::on_word(WPARAM which, LPARAM word) {
    const std::unique_ptr<Word> w(reinterpret_cast<Word*>(word));
    if (which != which_ || !talk_) return;
    if (w->asks) return asks(w->text);
    talk_.reset();
    done(w->sent, w->text);
}

// On a thread of its own, for the few seconds that it takes; while somebody reads the text it only waits.
void Report::run(std::shared_ptr<Talk> t) {
    const auto say = [&t](Word w) {
        auto word = std::make_unique<Word>(std::move(w));
        if (PostMessageW(t->window, kReport, t->which, reinterpret_cast<LPARAM>(word.get()))) (void)word.release();
    };
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    const auto pipe = [&inherit](Handle& ours, Handle& theirs, bool we_read) {
        HANDLE r = nullptr, w = nullptr;
        if (!CreatePipe(&r, &w, &inherit, 1 << 16)) return false;
        ours = Handle(we_read ? r : w), theirs = Handle(we_read ? w : r);
        return SetHandleInformation(ours.get(), HANDLE_FLAG_INHERIT, 0) != FALSE;
    };
    Handle in, out, err, their_in, their_out, their_err;
    if (!pipe(in, their_in, false) || !pipe(out, their_out, true) || !pipe(err, their_err, true)) return say({.text = "Not sent: Windows gives no pipe: " + text_of_error(GetLastError())});
    DWORD pid = 0, error = 0, code = 1;
    const Handle process = start_hidden(t->program, t->words, their_in.get(), their_out.get(), their_err.get(), pid, error);
    if (!process) return say({.text = "Not sent: Windows did not let " + narrow(t->program.substr(t->program.find_last_of(L'\\') + 1)) + " start: " + text_of_error(error)});
    their_in.reset(), their_out.reset(), their_err.reset();

    std::string text, said;
    bool asked = false;
    for (ULONGLONG until = GetTickCount64() + kAtMost_ms;;) {
        const bool over = WaitForSingleObject(process.get(), kStep_ms) == WAIT_OBJECT_0;              // (looked at before the pipes: nothing it said last is lost)
        drain(out.get(), text), drain(err.get(), said);
        if (over) break;
        if (t->answer == Talk::No) return;                    // its question is answered by the end of the pipe: no
        if (!asked && said.size() > 6 && said.compare(said.size() - 6, 6, "[y/N] ") == 0) {
            asked = true;
            drain(out.get(), text);                           // the text was written before the question
            say({.asks = true, .text = text});
            const HANDLE either[] = {process.get(), t->answered.get()};
            WaitForMultipleObjects(2, either, FALSE, INFINITE);
            if (t->answer != Talk::Yes) return;
            DWORD n = 0;
            WriteFile(in.get(), "y\n", 2, &n, nullptr);
            until = GetTickCount64() + kAtMost_ms;
        }
        if (GetTickCount64() > until) {
            TerminateProcess(process.get(), 1);
            return say({.text = "Not sent: the program that sends it does not answer."});
        }
    }
    GetExitCodeProcess(process.get(), &code);
    say({.sent = code == 0, .text = code == 0 ? "" : last_line(said)});
}

}  // namespace bfuzed::studio
