#pragma once
// The engine: a program of its own behind the server (bfuzed-engine), one for each load. When it has ended, its VRAM and RAM are free for certain. It tells by itself what is going on, as reports on its standard
// error (the forms: serve/reporter.hpp); what it says besides goes into the log. Nobody looks at it on a clock.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "chat_format.hpp"

namespace bfuzed {
// How an engine has ended.
struct EngineEnd {
    bool wanted = false;                                      // it was let go of
    bool said_why = false;                                    // `why` are its own words for the user ("3.1 GB of VRAM are missing."): the same start would end the same way
    std::string why;                                          // else what the system says of it: "access violation (0xC0000005)"
    std::string ways;                                         // what can be done about it, as it says that for a terminal: "a shorter --ctx-size | --kv int8"
    std::string last_line;                                    // what it said last
    int cut_off = 0;                                          // requests that ran then; the keeper knows
};

class Engine {
public:
    struct Spec {
        std::string program;                                  // folders::engine_program()
        std::vector<std::string> words;                       // of its command line: files and settings (Levels::start)
    };
    // Both come on the thread that reads what the engine says, one after the other, and no lock of the engine is held. `ended` is the last word, and comes exactly once for every engine whose start() said yes.
    struct Heard {
        std::function<void(const Json& report)> report;       // {"loading": ...}, {"listens": ...}, {"work": ...}, ...
        std::function<void(const EngineEnd& end)> ended;
    };
    struct Reply { int status = 0; std::string body; };

    virtual ~Engine() = default;                              // ends it, by force if it has to be; not from within Heard
    virtual bool start(std::string& err) = 0;                 // the program runs; whether it becomes ready is told by its reports. False: it could not be started
    // It is not wanted any more: it writes its conversations to the drive and ends; one that is still loading gives up first. Returns at once. One that hangs is ended by force after a while.
    virtual void let_go(bool hangs = false) = 0;              // hangs: it has not obeyed before, and is given less time
    virtual int port() const = 0;                             // where it listens on this computer; 0: not yet
    virtual long long pid() const { return 0; }               // its process; 0: it has none
    virtual const std::string& key() const = 0;               // what it wants to see with every request
    virtual bool ask(const std::string& path, const std::string& json, int timeout_ms, Reply& r) = 0;      // POST; false: no answer
};

// One call to an engine that listens on this port of this computer.
bool ask_engine_at(int port, const std::string& key, const std::string& path, const std::string& json, int timeout_ms, Engine::Reply& r);

using EngineMaker = std::function<std::unique_ptr<Engine>(Engine::Spec, Engine::Heard)>;
std::unique_ptr<Engine> make_engine(Engine::Spec spec, Engine::Heard heard);

}  // namespace bfuzed
