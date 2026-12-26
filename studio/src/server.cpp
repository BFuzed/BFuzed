#include "server.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "grammar/json_value.hpp"
#include "hidden.hpp"
#include "platform/port.hpp"

namespace bfuzed::studio {
namespace {
int number(const grammar::JsonValue& j, const char* key) {
    const grammar::JsonValue* const v = j.get(key);
    return v ? static_cast<int>(v->as_int()) : 0;
}
std::string text(const grammar::JsonValue& j, const char* key) {
    const grammar::JsonValue* const v = j.get(key);
    return v && v->is(grammar::JsonValue::Type::String) ? v->s : "";
}

}  // namespace

bool Server::find(const std::string& user_data) {
    const std::optional<RunningServer> other = running_server(user_data);
    if (!other || !other->pid || !(other->page_port || other->port)) return false;
    Handle p(OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, other->pid));
    if (!p) return false;
    forget();
    process_ = std::move(p);
    pid_ = other->pid;
    since_ = GetTickCount64();
    ours_ = other->owner == GetCurrentProcessId();            // after an update: the new one was started for us by the one before
    told_ = true;
    gone_.start(process_.get(), window_, kServerGone, ++which_);
    Door d;
    d.port = other->page_port ? other->page_port : other->port;
    d.address = "http://127.0.0.1:" + std::to_string(d.port) + "/";
    d.owner = other->owner;
    if (d.owner && d.owner != GetCurrentProcessId()) {
        const Handle o(OpenProcess(SYNCHRONIZE, FALSE, d.owner));
        d.orphan = !o || WaitForSingleObject(o.get(), 0) == WAIT_OBJECT_0;
    }
    if (ready) ready(d);
    return true;
}

bool Server::start(const std::wstring& program, const std::vector<std::wstring>& words, std::string& err) {
    forget();
    if (GetFileAttributesW(program.c_str()) == INVALID_FILE_ATTRIBUTES) {
        err = narrow(program.substr(program.find_last_of(L'\\') + 1)) + " is missing. It belongs beside BFuzed Studio.exe.";
        return false;
    }
    // what it says comes through a pipe that the system reads for us; only its end of it is handed to the new process
    const std::wstring name = L"\\\\.\\pipe\\BFuzed.Studio." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(GetTickCount64());
    pipe_ = Handle(CreateNamedPipeW(name.c_str(), PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 0, 1 << 16, 0, nullptr));
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    Handle theirs(CreateFileW(name.c_str(), GENERIC_WRITE | FILE_READ_ATTRIBUTES, 0, &inherit, OPEN_EXISTING, 0, nullptr)), nothing(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr));
    heard_ = Handle(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!pipe_ || !theirs || !nothing || !heard_) {
        err = "Windows gives no pipe to the server: " + text_of_error(GetLastError());
        return false;
    }
    std::vector<std::wstring> all = {L"--serve", L"--owner", std::to_wstring(GetCurrentProcessId())};
    all.insert(all.end(), words.begin(), words.end());
    DWORD error = 0;
    process_ = start_hidden(program, all, nothing.get(), theirs.get(), theirs.get(), pid_, error);
    if (!process_) {
        pipe_.reset();
        err = "Windows did not let " + narrow(program.substr(program.find_last_of(L'\\') + 1)) + " start: " + text_of_error(error);
        return false;
    }
    since_ = GetTickCount64();
    ours_ = true;
    told_ = false;
    rest_.clear();
    last_.clear();
    gone_.start(process_.get(), window_, kServerGone, ++which_);
    read_on();
    return true;
}

void Server::read_on() {
    ResetEvent(heard_.get());
    reading_ = {};
    reading_.hEvent = heard_.get();
    if (!ReadFile(pipe_.get(), piece_, sizeof(piece_), nullptr, &reading_) && GetLastError() != ERROR_IO_PENDING) return pipe_.reset();     // it has closed its end
    says_.start(heard_.get(), window_, kPipe, 0);
}

void Server::on_pipe() {
    if (!pipe_) return;
    DWORD n = 0;
    if (!GetOverlappedResult(pipe_.get(), &reading_, &n, FALSE)) {
        if (GetLastError() != ERROR_IO_INCOMPLETE) pipe_.reset();
        return;
    }
    rest_.append(piece_, n);
    for (size_t eol; (eol = rest_.find('\n')) != std::string::npos;) {
        std::string line = rest_.substr(0, eol);
        rest_.erase(0, eol + 1);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        grammar::JsonValue j;
        std::string err;
        if (told_ || line[0] != '{' || !grammar::JsonReader::parse(line, j, err) || !j.contains("listening")) {
            last_ = line;
            continue;
        }
        told_ = true;                                         // {"listening": 8816, "door": "http://127.0.0.1:50123/?door=<token>"}
        Door d;
        d.address = text(j, "door");
        d.cookie = text(j, "cookie");
        if (const size_t at = d.address.find("?door="); at != std::string::npos) {                // the token belongs into no address and no history
            if (d.cookie.empty()) d.cookie = "bfuzed-door=" + d.address.substr(at + 6);
            d.address.resize(at);
        }
        const size_t colon = d.address.rfind(':');
        d.port = d.address.size() > 7 && colon != std::string::npos && colon > 6 ? std::atoi(d.address.c_str() + colon + 1) : number(j, "listening");
        if (d.address.empty()) d.address = "http://127.0.0.1:" + std::to_string(d.port) + "/";
        if (j.contains("error")) d.trouble = line;
        if (ready) ready(d);
    }
    if (pipe_) read_on();
}

void Server::on_gone(WPARAM which) {
    if (which != which_ || !process_) return;
    for (int i = 0; i < 64 && pipe_ && WaitForSingleObject(heard_.get(), 0) == WAIT_OBJECT_0; ++i) on_pipe();        // its last words may still be on their way
    if (which != which_) return;                              // somebody who heard them has started it again
    End e;
    GetExitCodeProcess(process_.get(), &e.code);
    e.lived = static_cast<double>(GetTickCount64() - since_) / 1000;
    e.never_ready = !told_;
    e.ours = ours_;
    e.last = last_;
    forget();
    if (ended) ended(e);
}

void Server::forget() {
    ++which_;
    gone_.stop();
    if (pipe_) CancelIoEx(pipe_.get(), &reading_);
    says_.stop();
    pipe_.reset();
    heard_.reset();
    process_.reset();
    pid_ = 0;
    ours_ = false;
}

void Server::end_by_force() {
    if (process_ && ours_) {
        Handle p(OpenProcess(PROCESS_TERMINATE, FALSE, pid_));
        if (p) TerminateProcess(p.get(), 1);                  // its engine sees that and ends in order
    }
}

}  // namespace bfuzed::studio
