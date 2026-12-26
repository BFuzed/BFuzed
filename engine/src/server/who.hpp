#pragma once
// Where a request comes from, and whether a web page has sent it, as far as the request and its connection tell. Nothing is decided here: server/access.hpp does that.
//
// Two things make this more than a look at the address. A tunnel or a proxy on this computer passes on what others ask, and then everybody seems to sit here. And a browser sends what any page of the internet
// tells it to: under the page's name, or under a name of the page's own that leads to this computer (DNS rebinding).
#include <string>
#include <string_view>
#include <vector>

#include "serve/http_types.hpp"

namespace bfuzed {
enum class Place {
    Here,                                                     // a person or a program at this computer
    Inside,                                                   // a program in a container on this computer: one like any other, only that nobody sits there
    Through,                                                  // it comes out of a tunnel or a proxy on this computer, from wherever
    Device,                                                   // another device, by the network
};

enum class Page {
    None,                                                     // no page: a program, a script; or somebody who opens an address
    Own,                                                      // our interface
    Local,                                                    // a page of this computer, on another port
    App,                                                      // a browser extension, or a program that is made of pages: no website can have an origin like theirs
    Site,                                                     // from elsewhere
};

struct Known {                                                // the names of this computer, in lower case
    std::vector<std::string> names;                           // "study-pc", "study-pc.local", "study-pc.fritz.box"
    std::vector<std::string> addresses;                       // "192.168.1.20", "fd00::20"
    std::vector<std::string> outside;                         // the names under which the user has put it on the internet
};

struct Sight {
    Place place = Place::Here;
    std::string address;                                      // Device: his; Through: the one that the proxy names, empty when it names none
    std::string sign;                                         // Through: by what it is known: the header, or "host"
    std::string host;                                         // the name we were asked by, without the port
    bool by_our_name = true;                                  // it is an address or a name of this computer; false: a name that anybody may have made lead here
    Page page = Page::None;
    std::string origin;                                       // Local, App, Site: "https://chat.example.org"; empty: a browser that does not say it
};

inline constexpr const char* kBehindProxy = "behind a proxy";
// `all_through`: a proxy stands in front that says nothing of itself, so every request of this computer may be somebody else's (its sign: kBehindProxy).
Sight look_at(const HttpRequest& req, const Known& us, bool all_through = false);

// "study-pc:8816" -> "study-pc", "[::1]:8816" -> "::1"; lower case, addresses in their usual spelling. Empty: it is none.
std::string host_of(std::string_view host_header);

// Websites as the user has written them down. "https://Chat.Example.org/" -> "https://chat.example.org", "chat.example.org" -> "https://chat.example.org"; "http://nas:3000", "chrome-extension://abc" stay.
// Empty: that is no origin.
std::string clean_origin(std::string_view written);
bool is_listed(const std::vector<std::string>& websites, const std::string& origin);        // "https://*.example.org" is all below it

// Programs by the name of their file: whose requests do they bring?
enum class Passes {
    Nothing,                                                  // its own. Also sshd: whoever has signed in to this computer is at this computer
    Forwards,                                                 // those of others, from outside: ngrok, cloudflared, ssh, nginx ...
    Mixes,                                                    // those of this computer's programs and perhaps those of others: a proxy such as clash or squid
    Containers,                                               // those of containers on this computer
};
Passes passes_on(std::string_view program);

}  // namespace bfuzed
