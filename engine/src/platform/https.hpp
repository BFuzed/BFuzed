#pragma once
// https with what the system brings: WinHTTP on Windows, libcurl on Linux (loaded when it is needed, never a requirement of the program). Only what is needed: for downloads GET of a whole file or of a part of it,
// one after the other on a connection that stays open, and for reports one small POST (Sender). The certificate is always checked, the system's proxy is used, a redirect is followed only to where the host may
// lead.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bfuzed::https {
// A host that may be asked, and the domains (with everything below them) that it may send us on to. It may always lead to itself.
struct Host {
    std::string name;                                         // "huggingface.co"
    std::vector<std::string> leads_to;                        // "hf.co"
    bool plain = false;                                       // http as well: for a server of the tests on this computer, never for any other
};
// Where everything comes from. Whoever makes the downloads, the catalogue and the updates hands it in.
struct Sources {
    std::string hub = "https://huggingface.co";               // the files of the models
    std::string releases = "https://github.com";              // the versions of the program
    std::string raw = "https://raw.githubusercontent.com";    // the catalogue
    std::vector<Host> hosts = {{"huggingface.co", {"huggingface.co", "hf.co"}}, {"github.com", {"github.com", "githubusercontent.com"}}, {"raw.githubusercontent.com", {}}};
};
Sources sources();                                            // these.

enum class Trouble {
    None,
    Cancelled,
    Address,                                                  // no https address, a host that may not be asked, a redirect that leads elsewhere
    NoLibrary,                                                // Linux: no libcurl
    Resolve,                                                  // the name of the host is not known: most of the time no connection at all
    Connect,
    Timeout,                                                  // not a word for the time that was given
    Broken,                                                   // the connection ended in the middle
    Certificate,
    Proxy,
    TooMuch,                                                  // more bytes than were allowed
    Refused,                                                  // the receiver (Sink) did not take them
    Other,
};

struct Request {
    std::string url;
    std::string led_from;                                     // the address that led to url earlier: the rules of its host hold. Empty: url is a first address
    uint64_t from = 0, to = 0;                                // the bytes [from, to) of the file; to == 0: the whole of it
    uint64_t most = 0;                                        // bytes that are taken at the most; 0: to - from
    bool follow = true;                                       // redirects; false: the answer is the redirect itself, `location` says where to
};

struct Answer {
    int status = 0;                                           // of HTTP; 0: none came
    std::string url;                                          // the last address that was asked
    std::string location;                                     // of a redirect that was not followed
    uint64_t length = 0;                                      // Content-Length, 0 when it is not told
    uint64_t from = 0, total = 0;                             // Content-Range: where the bytes begin, and the size of the file (0: not told)
    std::string etag;
    std::string linked_etag;                                  // of the hub: SHA-256 of a large file, before it is fetched
    uint64_t linked_size = 0;
    std::string commit;                                       // of the hub: the version the address led to
    double retry_after = -1.0;                                // seconds; -1: not told
    Trouble trouble = Trouble::None;
    std::string detail;                                       // the words of the system
    bool ok() const { return trouble == Trouble::None && status >= 200 && status < 300; }
};

// Takes the bytes of an answer as they come. False from any of them ends the request (Trouble::Refused). `lead` and `begin` may be empty.
struct Sink {
    std::function<bool(const Answer&)> lead;                  // the head of an answer that leads elsewhere (`location`), before it is followed
    std::function<bool(const Answer&)> begin;                 // the head of the one that brings something
    std::function<bool(const uint8_t* data, size_t n)> take;
};

struct Limits {
    int connect_ms = 15000;
    int silence_ms = 20000;                                   // so long without a byte: Trouble::Timeout
};

bool available(Answer& why);                                  // false: the library that does it is missing (Linux without libcurl); `detail` is the command that installs it
bool may_ask(const std::vector<Host>& hosts, const std::string& url);                          // as a first address

// The system's side: one for the program, shared by all connections.
class Session {
public:
    Session(std::string agent, std::vector<Host> hosts, Limits limits = {});
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    bool ready(Answer& why) const;                            // false: there is no library (Linux)
    struct Impl;
    Impl& impl() const { return *p_; }

private:
    std::unique_ptr<Impl> p_;
};

// One connection: one request at a time.
class Connection {
public:
    explicit Connection(Session& s);
    ~Connection();
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    Answer get(const Request& r, const Sink& sink);
    // From another thread: ends what is under way at once, and every later request until allow().
    void cancel();
    void allow();
    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

// A small text (a list, a catalogue) of at most `most` bytes. The body is in `body` when the answer is ok(). It waits for the server: cancel() on the connection ends that.
Answer get_text(Connection& c, const std::string& url, uint64_t most, std::string& body);

// ---- sending ----

// Who takes the reports that a user wants to send. Nobody else can be sent anything: the hosts of the downloads are not in here, and this one leads nowhere.
struct Receiver {
    std::string url = "https://reports.bfuzed.com";
    Host host = {"reports.bfuzed.com", {}};
};
Receiver receiver();                                          // this one.

struct Post {
    std::string path;                                         // at the receiver: "/v1/report"
    std::string type;                                         // "text/plain; charset=utf-8"
    std::string encoding;                                     // "gzip"; empty: the body is as it is
    std::string body;                                         // 1.2 MB at the most
};

// Sends one small body and takes the short answer. The head says what the request needs and the name of the program, nothing else. A line is opened for each and closed behind it: at rest there is nothing.
class Sender {
public:
    explicit Sender(Receiver to = receiver(), int most_ms = 10000);                           // most_ms: for all of it, from the name of the host to the last byte of the answer
    ~Sender();
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;

    // Waits for the answer: what the server says is in `text`, 16 KB at the most, also when it refuses (Answer::status). One at a time.
    Answer post(Post p, std::string& text);
    // From another thread: post() returns at once, whatever the system is doing, and so does every later one. A program that ends waits for nothing.
    void cancel();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

struct Url {
    bool secure = false;
    std::string host;                                         // in lower case; an IPv6 address without its brackets
    int port = 0;
    std::string path;                                         // with the question behind it; at least "/"
};
bool split_url(std::string_view text, Url& u);
std::string join_url(const std::string& base, const std::string& location);                       // where a redirect leads; "" when it is no address
std::string encode_path(std::string_view path);               // a file name in an address: "a b.bin" -> "a%20b.bin"; '/' stays

}  // namespace bfuzed::https
