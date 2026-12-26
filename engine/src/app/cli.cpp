#include "app/cli.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <random>

#include "outwriter.hpp"
#include "product.hpp"
#include "serve/shutdown_signal.hpp"
#include "server/model_names.hpp"
#include "util/clean_text.hpp"
#include "util/console.hpp"
#include "util/fault.hpp"
#include "util/run_log.hpp"

namespace bfuzed::cli {
using console::grouped;

namespace {
std::string g_model;                                          // what has been loaded, or is; empty: nothing yet

std::string gb(uint64_t bytes) {                              // as cards and systems count memory
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f", static_cast<double>(bytes) / 1073741824.0);
    return b;
}
}

void loading(const char* model, uint32_t level) {
    g_model = std::string(model) + ", " + level_name(level);
    runlog::set_fact("Model", g_model);
    // Behind a server that one says it to whoever sits there.
    if (console::behind_server()) console::detail("%s %s: loading %s ...\n", kProductName, kProductVersion, console::ours(g_model));
    else console::say("loading %s\n", console::ours(names::of_level(names::of_model(std::string_view(model) == kMuseModelAlias ? "muse-30b" : "qwen4-35b", ""), level_name(level))));
}

void ready(const Ready& r) {
    std::string s;
    if (console::behind_server()) {
        s = gb(r.card_bytes) + " GB in VRAM" + (r.ram_bytes >= 50000000 ? ", " + gb(r.ram_bytes) + " GB in RAM" : "");
        if (!r.more.empty()) s += ", " + r.more;
        if (r.context) s += ", context " + grouped(r.context) + " tokens";
        s += r.drafter.empty() ? ", no draft model" : ", draft model " + r.drafter;
        return console::detail("Ready in %.1f s: %s.\n", r.seconds, console::ours(s));
    }
    if (r.context) s = "context " + grouped(r.context) + ", ";
    s += "VRAM " + gb(r.card_held ? r.card_held : r.card_bytes) + (r.card_total ? " of " + gb(r.card_total) : "") + " GB";
    if (r.ram_bytes >= 50000000) s += ", RAM " + gb(r.ram_bytes) + " GB";
    if (!r.more.empty()) s += ", " + r.more;
    s += r.drafter.empty() ? ", no draft" : r.drafter.compare(0, 4, "none") == 0 ? ", no draft" + r.drafter.substr(4) : ", draft " + r.drafter;
    console::say("ready in %.1f s: %s\n", r.seconds, console::ours(s));
}

// Hands on what ends with a whole character; the first bytes of a cut one wait for the rest of it.
void ReplyView::put(std::string& text, bool err) {
    text.insert(0, cut_);
    size_t whole = text.size();
    for (size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const unsigned char c = static_cast<unsigned char>(text[text.size() - back]);
        if ((c & 0xC0) == 0x80) continue;                     // not the first byte of a character
        if (back < (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : c >= 0xC0 ? 2u : 1u)) whole = text.size() - back;
        break;
    }
    cut_ = text.substr(whole);
    text.resize(whole);
    (err ? outw::write_err : outw::write)(text);
    any_ = true;
}

void ReplyView::plain(const std::string& text) {
    std::string t = text;
    if (!t.empty()) put(t, false);
}

void ReplyView::show(int kind, const std::string& text) {
    if (text.empty()) return;
    std::string t = text;
    if (kind_ != kind) {                                      // a new part starts without the blank lines the model puts there
        t.erase(0, std::min(t.find_first_not_of("\r\n"), t.size()));
        if (t.empty()) return;
        if (kind == 1 || kind_ == 1) outw::write_err(std::string(kind_ ? "\n\n" : "") + (kind == 1 ? "[thinking]\n" : "[answer]\n"));
        kind_ = kind;
        cut_.clear();
    }
    put(t, kind == 1);
}

void ReplyView::finish() {
    if (any_) (kind_ == 1 ? outw::write_err : outw::write)(cut_ + "\n");
    cut_.clear();
    any_ = false;
    outw::drain();
}

void speed(int prompt_tokens, int known, double prompt_tps, int reply_tokens, double reply_tps) {
    console::say("\n%s\n", console::ours(console::speed_text(prompt_tokens, known, prompt_tps, reply_tokens, reply_tps)));
}

void chat(const std::function<void()>& reset, const std::function<void(const std::string& message)>& turn) {
    console::say("\nA chat: write a message and press Enter. /reset starts a new conversation, exit leaves.\n");
    for (std::string line;;) {
        console::say("\n> ");
        if (!console::read_line(line) || line == "exit" || line == "quit" || line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            reset();
            console::say("A new conversation.\n");
        } else if (line.find_first_not_of(" \t") != std::string::npos) {
            turn(line);
        }
    }
    if (!console::interactive()) console::say("\n");
}

namespace {
// The text of a failure as everybody gets it. A fault of the engine says so in front of its own words; what can be done about one stands in a line of its own behind "Options: ", put there where the text does not say it.
std::string told(const std::string& why) {
    if (why.find("\nOptions: ") != std::string::npos) return why;
    const auto has = [&](std::initializer_list<const char*> pieces) { return std::any_of(pieces.begin(), pieces.end(), [&](const char* p) { return why.find(p) != std::string::npos; }); };
    // Which layer and which checksum is for the log.
    if (has({"is damaged", "damaged header", "(corrupted file", "is corrupted"}) && !has({"--lora", "adapter", "source pack"}))
        return std::string(has({"drafter's file"}) ? "the draft model's file" : "the model file") + " is damaged\nOptions: download it again";
    if (has({"out of memory", "cudaMalloc", "cudaHostAlloc", "allocation failed", "cannot allocate"})) return why + "\nOptions: close other GPU programs | a shorter --ctx-size | --kv int8 | a smaller level";
    if (has({"reader: ", "DirectFile: ", "OS error"})) return why + "\nOptions: check the drive | download the model again";
    return is_internal(why) ? "internal error: " + why : why;
}

std::string with_commas(std::string list) {                   // "a | b | c": "a, b, or c"
    std::vector<std::string> one(1);
    for (size_t at; (at = list.find(" | ")) != std::string::npos; list.erase(0, at + 3)) one.back() = list.substr(0, at), one.emplace_back();
    one.back() = list;
    std::string s = one[0];
    for (size_t i = 1; i < one.size(); ++i) s += (i + 1 < one.size() ? ", " : one.size() > 2 ? ", or " : " or ") + one[i];
    return s;
}

}  // namespace

int failed(const std::string& why, int code) {
    outw::drain();
    if (console::behind_server() && shutdown_requested()) {  // it has not failed: nobody wants it any more
        console::detail("The start of the engine was stopped.\n");
        return code;
    }
    const console::Together one_piece;
    const std::string text = told(why);
    if (text.find(why) == std::string::npos) console::detail("%s\n", console::reason(why));                 // all of it, where it is told in other words
    const size_t more = text.find("\nOptions: ");
    if (console::behind_server()) {                           // that one shows it in its own form
        console::problem("Error: %s\n", console::reason(text));
    } else if (more == std::string::npos && is_internal(why)) {
        console::detail("%s\n", console::reason(text));
        console::problem("Error: internal error\n");
    } else {
        console::problem("Error: %s\n", console::reason(text.substr(0, more)));
        if (more != std::string::npos) console::say("try: %s\n", console::ours(with_commas(text.substr(more + 10))));
    }
    // A failure once the engine had something to do gets a file of its own; behind the server that one makes it. A question that is too long is no failure of the engine.
    if (code == 1 && !g_model.empty() && !console::behind_server() && why.compare(0, 11, "the prompt ") != 0)
        fault::offered(fault::write({fault::title_of(why), why, g_model, ""}));
    return code;
}

void not_used(const std::vector<std::string>& given, std::initializer_list<const char*> others, const char* whose) {
    std::string list;
    for (const std::string& a : given)
        for (const char* other : others)
            if (a == other) list += (list.empty() ? "" : ", ") + a;
    if (!list.empty()) console::warn("%s: only for %s, no effect here\n", console::ours(list), whose);
}

uint64_t new_seed() { return (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}(); }

}  // namespace bfuzed::cli
