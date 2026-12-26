#include "options.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>

namespace bfuzed::studio {
namespace {
bool yes(const Json& j, const char* key, bool otherwise) {
    const Json* const v = at(&j, key);
    if (!v) return otherwise;
    if (v->is(Json::Type::Bool)) return v->b;
    return v->is(Json::Type::String) ? v->s == "on" || v->s == "true" : otherwise;
}
std::string word(const Json& j, const char* key, const char* otherwise) {
    const Json* const v = at(&j, key);
    return v && v->is(Json::Type::String) ? v->s : otherwise;
}
int whole(const Json& j, const char* key, int otherwise) {
    const Json* const v = at(&j, key);
    return !v ? otherwise : v->is(Json::Type::Number) ? static_cast<int>(v->as_int()) : v->is(Json::Type::String) ? std::atoi(v->s.c_str()) : otherwise;
}

}  // namespace

void Options::take(const Json& j) {
    const Options d;                                          // the defaults
    autostart = yes(j, "autostart", d.autostart);
    autostart_show = word(j, "autostart-show", d.autostart_show.c_str());
    autostart_load = word(j, "autostart-load", d.autostart_load.c_str());
    close_quits = word(j, "on-close", "tray") == "quit";
    click_opens_mini = word(j, "tray-click", "window") == "mini";
    on_game = word(j, "on-game", d.on_game.c_str());
    game_reload = yes(j, "game-reload", d.game_reload);
    game_downloads = yes(j, "game-downloads", d.game_downloads);
    shortcut = word(j, "shortcut", "");
    shortcut_sound = yes(j, "shortcut-sound", d.shortcut_sound);
    programs.clear();
    if (const Json* const p = at(&j, "programs"); p && p->is(Json::Type::Object))
        for (const auto& [name, v] : p->members)
            if (v.is(Json::Type::String)) programs[name] = v.s;
    mini = yes(j, "mini", d.mini);
    mini_size = word(j, "mini-size", d.mini_size.c_str());
    mini_top = yes(j, "mini-top", d.mini_top);
    mini_opacity = whole(j, "mini-opacity", d.mini_opacity);
    mini_steps_aside = yes(j, "mini-fullscreen", d.mini_steps_aside);
    mini_snap = yes(j, "mini-snap", d.mini_snap);
    mini_through = yes(j, "mini-through", d.mini_through);
    mini_beside_window = word(j, "mini-main", "one") == "both";
    notify_game = yes(j, "notify-game", d.notify_game);
    notify_shortcut = yes(j, "notify-shortcut", d.notify_shortcut);
}

Options read_options(const std::string& file) {
    Options o;
    std::ifstream f(std::filesystem::path(std::u8string(file.begin(), file.end())), std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json j;
    std::string err;
    if (!text.empty() && grammar::JsonReader::parse(text, j, err)) o.take(at(&j, "values") ? *at(&j, "values") : j);
    return o;
}

}  // namespace bfuzed::studio
