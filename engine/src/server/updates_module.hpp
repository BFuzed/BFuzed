#pragma once
// The catalogue of the models and the updates of the program as a part of the server: where their files lie, and what they have to do with the other parts.
//
// It starts before a model is loaded, because whoever has gone back to the version before gets his settings of then back first; and it stops after the engine and before those who keep the settings, because it makes a
// restore point of them.
#include <vector>

#include "platform/https.hpp"
#include "server/catalog_keeper.hpp"
#include "server/routes.hpp"
#include "server/updates.hpp"

namespace bfuzed {
class Backup;
class DownloadsModule;
class LibraryModule;
class Life;
class SettingsModule;

class UpdatesModule : public Module {
public:
    UpdatesModule(Board& board, Notes& notes, Timers& timers, Downloads& downloads, const https::Sources& sources);

    CatalogKeeper& catalog() { return catalog_; }             // there from the beginning: catalog().get()
    void touched() { updates_.show_catalog(); }               // what this computer knows of the levels is different now: a speed was measured
    Updates& updates() { return updates_; }

    // ---- while the server is put together ----
    void use(DownloadsModule& downloads);                     // hears of the download of a new version, and tells what the models consist of
    void use(LibraryModule& library);                         // gets every new catalogue, and knows the memory that a model would find
    void use(SettingsModule& settings);                       // "Look for updates"
    void use(Backup& backup);                                 // restore points
    void use(Life& life);                                     // ends the server for the new version

    std::vector<Route> routes() override { return updates_.routes(); }
    void start() override { updates_.start(); }
    void stop() override { updates_.stop(); }

    // The first thing that a server does, before anything of it is made: a change of the version that waits for this start is made, and one that was cut off is brought to its end. True: the program at the top is another
    // one now, and has to be started in place of this one.
    static bool another_version();
    void listens() { updates_.listens(); }                    // the server can be reached
    void change() { updates_.change(); }                      // everything has ended, and the program is to be started again

private:
    Board& board_;
    CatalogKeeper catalog_;
    Updates updates_;
};

}  // namespace bfuzed
