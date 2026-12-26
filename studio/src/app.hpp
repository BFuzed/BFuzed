#pragma once
// BFuzed Studio: what is there (tray, main window, mini window, menu), what the server says, and what follows from it. Everything happens on one thread, when a message comes; nothing runs by the clock.
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "games.hpp"
#include "glance.hpp"
#include "keys.hpp"
#include "link.hpp"
#include "menu.hpp"
#include "menu_words.hpp"
#include "mini.hpp"
#include "notice.hpp"
#include "options.hpp"
#include "places.hpp"
#include "report.hpp"
#include "server.hpp"
#include "tray.hpp"
#include "window.hpp"

namespace bfuzed::studio {
struct Started {                                              // the words of the command line
    enum Show { Window, Tray, Mini } show = Window;
    bool with_windows = false;                                // Windows has started it: the settings say how it opens
    std::string at;                                           // a place in the interface: "#models"
    DWORD after = 0;                                          // the process of the Studio before an update, which waits for this one
    Handle alone;                                             // held until other starts can find this one
    std::wstring server;                                      // another program as the server
    std::vector<std::wstring> server_words;                   // go on to it: --home, --port
};

class App {
public:
    App(HINSTANCE inst, Started how);
    ~App();
    int run();

private:
    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l);
    LRESULT on(UINT m, WPARAM w, LPARAM l);
    void on_timer(UINT_PTR which);
    void load_at_rest();

    // the server
    std::wstring program() const;                             // bfuzed.exe
    void begin_server();
    void on_ready(const Server::Door& d);
    void on_ended(const Server::End& e);
    void listen();                                            // to the topics that somebody looks at now
    void on_event(const std::string& name, const std::string& data);
    void on_lost();
    void hand_over();
    void changed();                                           // the picture of the engine: tray, menu, windows
    void call(const std::string& path, const std::string& json, std::function<void(const Link::Answer&)> done = {});             // without `done` a refusal is told to the user
    void refused(const Link::Answer& a);

    // our own settings, which the server keeps
    void set(const std::string& key, const std::string& json_value);
    void say_settings();
    void decide(const std::string& program, const std::string& what);                                 // "pause", "nothing"
    void apply_options();
    void say_status();                                        // what only Studio knows, for the page

    // what one can do
    void act(const Item& i);
    void open(const std::string& place);
    void on_window_closed();
    void open_menu(POINT at, const RECT* keep_free, bool from_mini);
    void ask(const std::string& why, std::vector<Item> ways);
    void ask_or_do(const std::string& path, const std::string& body);                                 // it would end running requests: when they have finished, now, or not at all
    void show_mini(bool yes);
    void show_in_mini(bool beat = false);                     // what there is now; beat: with the pulse of the server
    void quit(const char* when);                              // "idle", "now"; null: asks when something runs
    void leave();
    void end_of_session();
    void in_browser();

    // the page
    void open_view();
    void wait_for_page();
    Panel::Says without_server();                             // why there is none, and the ways on
    void send_error();                                        // the one it has left behind
    void show_trouble(View::Trouble t);
    void on_page(const Json& j, const std::vector<std::wstring>& files);
    void pick(const Json& j);

    // the computer
    void theme();
    void switch_theme();                                      // the key in the mini window: to the other one of the two
    void say_theme();                                         // what was chosen here, as long as the server does not know it
    void on_shortcut();
    void on_game(const Games::Program& p);
    void on_games_over(const std::vector<Games::Program>& ran);
    void on_heavy(const Games::Program& p);
    void tell_game(const std::string& until);                 // that it was paused for it: once for each game. Empty: it still runs
    void remember(const Games::Program& p);
    void release_downloads();
    void notices();

    HINSTANCE inst_;
    Started how_;
    HWND host_ = nullptr;
    UINT taskbar_made_ = 0;
    Places places_;
    Options options_;
    Glance glance_;
    Figures figures_;
    Around around_;
    std::unique_ptr<Link> link_;
    std::unique_ptr<Tray> tray_;
    std::unique_ptr<Menu> menu_;
    std::unique_ptr<Notices> notices_;
    std::unique_ptr<Shortcut> shortcut_;
    std::unique_ptr<Games> games_;
    std::unique_ptr<Window> window_;
    std::unique_ptr<Mini> mini_;
    std::unique_ptr<Server> server_;
    std::unique_ptr<Report> report_;
    struct Sending {
        enum Is { Rests, Begun, Asks, Goes, Sent, Failed } is = Rests;
        std::string error;                                    // its number; empty: there is nothing to send
        std::string text, why;
    } sending_;
    Server::Door door_;
    std::string program_address_;                             // for programs: "http://127.0.0.1:8816"
    std::string server_version_;
    std::string topics_;                                      // that are listened to
    bool connected_ = false, leaving_ = false, asking_ = false, tip_ = false;                         // asking: the menu holds a question; tip: the pointer is on the icon
    int starts_ = 0;                                          // of the server, in a row, that came to nothing
    std::string last_words_;                                  // of its log
    std::string status_;                                      // what was said last to the server
    std::map<std::string, std::string> unsaid_;               // settings that were changed here and that it has not confirmed yet
    std::set<std::string> told_;                              // notices
    POINT menu_at_{};
    bool paused_by_us_ = false, was_paused_ = false, downloads_held_ = false;                       // for a game
    double game_since_ = 0;
    Games::Program game_;                                     // the one it is paused for
    std::string chosen_theme_;                                // here, and the server has not said it back yet
    MiniForm rest_of_ = MiniForm::Small;
    Rest rest_;                                               // the readings in the mini window, while nothing runs
    Figures last_known_;                                      // before the server ended, and when that was
    double last_known_at_ = 0;
    ULONGLONG ran_ = 0;                                       // when a request ran last, for the mini window
    ULONGLONG signed_in_at_ = 0, busy_before_ = 0, all_before_ = 0;
    const Theme* theme_ = nullptr;                            // what was put on last
    HWND dressed_ = nullptr;
};

}  // namespace bfuzed::studio
