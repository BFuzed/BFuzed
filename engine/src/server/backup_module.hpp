#pragma once
// Backup, restore, restore points and "Reset everything" (server/backup.hpp) as a part of the server.
#include <string>
#include <vector>

#include "server/backup.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class BackupModule : public Module {
public:
    // `on_first_day`: the parts that "Reset everything" sets back when it does not name others.
    BackupModule(BackupOptions opt, std::vector<std::string> on_first_day) : backup_(std::move(opt)), first_day_(std::move(on_first_day)) {}
    Backup& backup() { return backup_; }                      // whoever keeps something adds his part, before start()
    std::vector<Route> routes() override;                     // /v1/backup, /file, /look, /restore, /back; /v1/reset

private:
    Backup backup_;
    const std::vector<std::string> first_day_;
};

}  // namespace bfuzed
