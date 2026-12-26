#pragma once
// What is wrong, what waits for the user, and what is new: a sentence each, with keys that do something about it. Whoever finds out puts his note here and takes it back when it is over; the page shows the
// gravest first, the tray brings those that are worth a notification.
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "server/board.hpp"
#include "server/routes.hpp"

namespace bfuzed {
struct Note {
    enum class Rank { Broken, Harm, Slow, Waits, News };
    struct Key {                                              // one of the three
        enum What { Go, Call, Copy } what = Go;
        std::string text;                                     // on the key: "Change port"
        std::string to;                                       // Go: a place of the page, "#api/port"; Call: a route, "/v1/load"; Copy: the text
        std::string body;                                     // Call: JSON
    };
    Rank rank = Rank::News;
    std::string kind;                                         // a fixed word: "port_taken"
    std::string text;
    std::vector<Key> keys;
    bool can_hide = false;                                    // the user may put it away
    bool notify = false;                                      // worth a notification of the system
    std::string error;                                        // the error it speaks of, by the name of its file (LogsModule), so that it can be sent from here
};
JsonArray to_json(const std::vector<Note::Key>& keys);

class Notes : public Module {
public:
    explicit Notes(Board& board) : board_(board) {}
    void put(const std::string& id, Note note);               // the same again changes nothing, also when it has been put away
    void take(const std::string& id);                         // it is over
    // For a notification alone, no note of the page: something that is done. It can be fetched for ten minutes. `silent`: told to the page only, for what the user has just done himself.
    void tell(const std::string& id, const std::string& text, const std::string& to, std::vector<Note::Key> keys = {}, bool silent = false);
    std::string notices() const;                              // of the last ten minutes, as JSON by id (topic "glance")
    std::vector<Route> routes() override;
    void start() override { show(); }

private:
    struct Entry { Note note; double at = 0.0; bool hidden = false; };
    struct Notice { std::string text, to; std::vector<Note::Key> keys; bool silent = false; double at = 0.0; };
    void show();

    Board& board_;
    mutable std::mutex mu_;
    std::map<std::string, Entry> list_;
    std::map<std::string, Notice> notices_;
};

}  // namespace bfuzed
