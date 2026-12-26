#include "server/load_help.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

#include "util/json_out.hpp"

namespace bfuzed {
namespace {
constexpr size_t kShort = 120;                                // letters: a sentence of the engine that is no longer than that is said as it is

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// "11.8 GB" behind these words; empty: they are not there.
std::string size_after(const std::string& s, const char* words) {
    size_t at = s.find(words);
    if (at == std::string::npos) return {};
    at += std::char_traits<char>::length(words);
    size_t end = at;
    while (end < s.size() && (std::isdigit(static_cast<unsigned char>(s[end])) || s[end] == '.')) ++end;
    return end > at && end + 3 <= s.size() && s[end] == ' ' && s[end + 2] == 'B' ? s.substr(at, end + 3 - at) : std::string();
}

std::string first_sentence(const std::string& s) {
    size_t end = s.find('\n');
    if (end == std::string::npos) end = s.size();
    for (size_t at = s.find(". "); at != std::string::npos && at < end; at = s.find(". ", at + 1))
        if (at + 2 < s.size() && std::isupper(static_cast<unsigned char>(s[at + 2]))) { end = at + 1; break; }
    return s.substr(0, end);
}

std::string whole_sentence(std::string s) {                   // begins and ends like one
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.pop_back();
    if (!s.empty() && s[0] != '-') s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    if (!s.empty() && s.back() != '.' && s.back() != '!' && s.back() != '?') s += ".";
    return s;
}

// "9.2 of 31.8 GB": the unit once, when it is the same.
std::string of_all(const std::string& part, const std::string& all) {
    if (all.empty()) return part;
    const size_t unit = part.rfind(' ');
    return (unit != std::string::npos && all.size() > part.size() - unit && all.compare(all.size() - (part.size() - unit), std::string::npos, part, unit) == 0 ? part.substr(0, unit) : part) + " of " + all;
}

JsonObject call(const std::string& text, const char* path, const JsonObject& body) { return JsonObject()("what", "call")("text", text)("path", path)("body", body); }

}  // namespace

std::string ways_text(const std::string& options) {
    std::vector<std::string> ways;
    for (size_t at = 0; at < options.size();) {
        const size_t end = std::min(options.find('|', at), options.size());
        std::string one = options.substr(at, end - at);
        while (!one.empty() && std::strchr(" .\r\n", one.back())) one.pop_back();
        one.erase(0, std::min(one.find_first_not_of(" \n"), one.size()));
        if (!one.empty()) ways.push_back(std::move(one));
        at = end + 1;
    }
    std::string s;
    for (size_t i = 0; i < ways.size(); ++i) s += (i == 0 ? "" : i + 1 < ways.size() ? ", " : ways.size() == 2 ? " or " : ", or ") + ways[i];
    return s;
}

LoadHelp load_help(const LoadTrouble& t) {
    const std::string& m = t.message;
    JsonArray keys;
    const auto load = [&](const std::string& text, const std::string& id, const JsonObject* set = nullptr) {
        JsonObject body;
        body("model", id);
        if (set) body("set", *set);
        keys(call(text, "/v1/load", body("wait", false)));
    };
    const auto use_auto = [&](const std::vector<std::string>& which) {                       // these settings on Auto, and the model once more
        JsonObject set;
        for (const std::string& key : which) set(key, nullptr);
        load("Use Auto", t.id, &set);
    };
    const auto with_auto = [&](std::initializer_list<const char*> those) {
        std::vector<std::string> r;
        for (const char* key : those) if (std::find(t.custom.begin(), t.custom.end(), key) != t.custom.end()) r.push_back(key);
        return r;
    };
    const auto less_memory = [&](std::initializer_list<const char*> settings) {              // the first of the two that is there
        if (const std::vector<std::string> own = with_auto(settings); !own.empty()) use_auto(own);
        else if (!t.smaller.empty()) load("Load " + t.smaller_name, t.smaller);
    };
    const auto fetch = [&](const char* text, bool repair) {
        JsonObject body;
        body("model", t.id);
        if (repair) body("repair", true);
        body("load_after", true);                             // the load that was wanted
        keys(call(text, "/v1/downloads/add", body));
    };
    const auto program = [&](double least) {
        if (!t.holder || t.holder->second < least) return std::string();
        char b[32];
        std::snprintf(b, sizeof(b), " uses %.1f GB.", t.holder->second);
        return " " + t.holder->first + b;
    };
    const auto said = [&](std::string text, std::string line = {}) { return LoadHelp{std::move(text), keys.str(), std::move(line)}; };

    const bool vram = has(m, "Not enough GPU memory to start") || m.compare(0, 6, "--vram") == 0, ram = has(m, "Not enough free RAM to start") || m.compare(0, 5, "--ram") == 0;
    const std::string allowed = size_after(m, "--vram allows "), asked = size_after(m, "--vram asks for "), needed = size_after(m, "needs at least "), taken = size_after(m, "the buffers take ");
    if (vram && !allowed.empty()) {
        use_auto({"vram"});
        return said("The VRAM limit is " + allowed + ", " + (needed.empty() ? taken : needed) + " are needed.", "needs " + (needed.empty() ? taken : needed) + " of VRAM, --vram allows " + allowed);
    }
    if (vram && !asked.empty()) {
        use_auto({"vram"});
        return said("The VRAM limit is " + asked + ", " + size_after(m, "the card has ") + " are free.", "--vram asks for " + asked + ", " + of_all(size_after(m, "the card has "), size_after(m, " free of ")) + " free");
    }
    if (vram && !needed.empty() && has(m, "the card has ")) {
        less_memory({"max-seq", "kv", "vram", "parallel"});
        return said(needed + " of VRAM are needed, " + size_after(m, "the card has ") + " are free." + program(1.0), "needs " + needed + " of VRAM, " + of_all(size_after(m, "the card has "), size_after(m, " free of ")) + " free");
    }
    if (const std::string only = size_after(m, "start: only "); vram && !only.empty()) return said("Only " + only + " of VRAM are free." + program(0.1), "only " + only + " of VRAM free");
    if (const std::string limit = size_after(m, "--ram allows "); ram && !limit.empty()) {
        use_auto({"ram"});
        return said("The RAM limit is " + limit + ", " + size_after(m, "needs about ") + " are needed.", "needs " + size_after(m, "needs about ") + " of RAM, --ram allows " + limit);
    }
    if (const std::string limit = size_after(m, "--ram asks for "); ram && !limit.empty()) {
        use_auto({"ram"});
        return said("The RAM limit is " + limit + ", " + size_after(m, "but only ") + " are free.", "--ram asks for " + limit + ", " + size_after(m, "but only ") + " free");
    }
    if (const std::string about = size_after(m, "needs about "); ram && !about.empty()) {
        const std::string free = !size_after(m, "but only ").empty() ? size_after(m, "but only ") : size_after(m, "but ");
        less_memory({"ram-reserve", "max-seq", "kv", "ram"});
        return said(about + " of RAM are needed" + (free.empty() ? "." : ", " + free + " are free."), "needs " + about + " of RAM" + (free.empty() ? "" : ", " + free + " free"));
    }
    if (const std::string only = size_after(m, "start: only "); ram && !only.empty()) return less_memory({"ram-reserve"}), said("Only " + only + " of RAM are free.", "only " + only + " of RAM free");
    if (has(m, "drafter's file") || has(m, "draft model's file")) {
        const bool damaged = has(m, "damaged");
        if (damaged) fetch("Repair", true);
        const JsonObject none = JsonObject()("spec", "none");
        load("Load without it", t.id, &none);
        return said(damaged ? "The draft model is damaged." : "The draft model cannot be used: " + whole_sentence(first_sentence(m)));
    }
    if (has(m, "is damaged")) return fetch("Repair", true), said(t.level + " is damaged.");
    if (has(m, "is not complete")) return fetch("Download the rest", false), said("The file of " + t.level + " is not complete.");
    if (has(m, "no read of the model file completed")) return said("The drive of the model does not answer: nothing was read for 2 minutes.");
    if (has(m, "out of memory") || has(m, "cudaMalloc")) {
        less_memory({"max-seq", "kv", "vram", "parallel"});
        return said("VRAM ran out while the model was loading." + program(1.0));
    }
    if (m.compare(0, 6, "--lora") == 0 || has(m, "adapter")) {
        const JsonObject none = JsonObject()("lora", nullptr);
        load("Load without it", t.id, &none);
    }
    const std::string first = first_sentence(m);
    return said(first.empty() ? "The engine could not load it." : first.size() <= kShort ? whole_sentence(first) : "The engine could not load it.");
}

}  // namespace bfuzed
