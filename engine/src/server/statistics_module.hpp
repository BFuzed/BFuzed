#pragma once
// The statistics as a part of the server: what the page asks and changes, and their part of a backup.
#include <functional>
#include <string>
#include <vector>

#include "server/backup.hpp"
#include "server/routes.hpp"
#include "server/statistics.hpp"

namespace bfuzed {
class StatisticsModule : public Module {
public:
    StatisticsModule(Timers& timers, const std::string& folder);

    // Whoever knows of requests and loads tells it here; whoever shows the name of a client asks shown().
    Statistics& statistics() { return s_; }
    // `f`: a client is called something else from now on. While the server is put together.
    void on_renamed(std::function<void()> f) { renamed_.push_back(std::move(f)); }
    BackupPart& backup() { return part_; }

    std::vector<Route> routes() override;                     // /v1/statistics, /export, /clear, /undo; /v1/clients/rename
    void start() override;
    void stop() override { s_.write(); }

private:
    class Part : public BackupPart {
    public:
        explicit Part(Statistics& s) : s_(s) {}
        std::string key() const override { return "statistics"; }
        std::string title() const override { return "Statistics"; }
        int version() const override { return 1; }
        bool by_choice() const override { return true; }
        Json give() const override { return s_.give(); }
        Fit fit(const Json& data, int version) const override;
        bool take(const Json& data, int version, std::string& err) override;

    private:
        Statistics& s_;
    };

    Statistics s_;
    Part part_{s_};
    std::vector<std::function<void()>> renamed_;
};

}  // namespace bfuzed
