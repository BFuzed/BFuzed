#pragma once
// The topic "glance": in one small object everything that the tray, the title of a hidden tab and notifications need, so that they never have to follow the large topics. It is put together from the others, and only
// while somebody wants it.
//
// And what the state of the engine is worth a word about: the notes of the page (weights that are damaged, a model that is read from the disk, programs that take turns), and the notifications when a model did not
// load or the engine has stopped.
#include <deque>
#include <functional>
#include <mutex>
#include <string>

#include "server/board.hpp"
#include "server/engine_host.hpp"
#include "server/levels.hpp"
#include "server/notes.hpp"
#include "server/routes.hpp"
#include "server/timers.hpp"

namespace bfuzed {
class Glance : public Module {
public:
    Glance(Board& board, Timers& timers, Notes& notes, const Levels& levels);

    // ---- what others know; each may be missing. Set while the server is put together ----
    std::function<std::string(const std::string& key)> remembered;                         // what the interface has kept: "theme"
    std::function<bool(const std::string& key)> is_on;                                      // a switch of the settings: "notify-download"
    std::function<std::string()> studio;                      // JSON: the settings of Studio that differ from their defaults
    std::function<double(const std::string& level)> speed;    // tokens a second that were measured here; 0: none
    std::function<std::string(const std::string& message)> weights_failed;                  // writes it down as an error of the model that is loaded: the name of its file

    void look();                                              // the engine is in another state (Keeper::Told::changed): notes and notifications
    void touched();                                           // a setting is different now
    void engine_says(const Json& report);                     // {"health": ...}, {"memory": ...}
    void engine_gone(const EngineEnd& e, bool loading);
    void error_file(const std::string& name);                 // about the last end of that kind
    void interrupted(const std::string& model);               // the last run ended while this one was loading, and nothing is loaded by itself this time

    void start() override;

private:
    void put();                                               // the topic
    void tell_of_crash();
    std::string file_of_damage(double weights, const std::string& message);
    std::string notices() const;                              // those that the user wants to be told of

    Board& board_;
    Timers& timers_;
    Notes& notes_;
    const Levels& levels_;
    std::mutex put_mu_, look_mu_;
    // of the engine, as it was at the last look
    std::string state_ = "unloaded", model_;
    double since_ = 0.0;
    std::mutex crash_mu_;                                     // of the two below
    struct { double at = 0.0; int cut_off = 0; std::string file; } crash_;                                  // the last one that nobody wanted; at 0: none that is worth a word
    double damaged_ = 0.0;                                    // weights in memory that could not be repaired, as they were last told of,
    std::string damaged_file_;                                // and the file of that error
    Timers::Id forget_ = 0;
    std::deque<double> turns_;                                // when a request changed the model, in the last ten minutes
};

}  // namespace bfuzed
