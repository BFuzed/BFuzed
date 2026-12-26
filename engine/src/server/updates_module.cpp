#include "server/updates_module.hpp"

#include <filesystem>

#include "product.hpp"
#include "server/backup.hpp"
#include "server/downloads_module.hpp"
#include "server/library_module.hpp"
#include "server/life.hpp"
#include "server/settings_module.hpp"
#include "util/console.hpp"
#include "util/folders.hpp"

namespace bfuzed {
namespace {
namespace fs = std::filesystem;

CatalogKeeper::Options catalog_options() {
    CatalogKeeper::Options o;
    o.packaged = folders::part("catalog/catalog.json"), o.fetched = folders::user_data("cache/catalog/catalog.json");
    o.version = kProductVersion;
#ifdef _WIN32
    o.system = "windows";
#else
    o.system = "linux";
#endif
    return o;
}

UpdatesOptions updates_options(const https::Sources& sources) {
    UpdatesOptions o;
    o.sources = sources;
    o.agent = std::string(kProductName) + "/" + kProductVersion;
    o.root = folders::root(), o.own = kProductVersion;
    o.state = folders::user_data("updates.json"), o.edited = folders::user_data("edited");
    std::error_code ec;
    const std::string list = folders::part("package.json");
    if (folders::home_is() == folders::HomeIs::OwnSystem || folders::home_is() == folders::HomeIs::OwnNoRight) o.cannot = kNotOurFolder;
    else if (!fs::is_regular_file(fs::path(std::u8string(list.begin(), list.end())), ec)) o.cannot = "This BFuzed was built from its source. Build the new version in the same way, or download a package.";
    return o;
}

}  // namespace

UpdatesModule::UpdatesModule(Board& board, Notes& notes, Timers& timers, Downloads& downloads, const https::Sources& sources)
    : board_(board), catalog_(catalog_options()), updates_(updates_options(sources), board, notes, timers, downloads, catalog_) {}

void UpdatesModule::use(DownloadsModule& downloads) {
    downloads.catalog = [this] { return catalog_.get(); };
    downloads.hear([this](const DownloadEvent& e) { updates_.heard(e); });
}

void UpdatesModule::use(LibraryModule& library) {
    library.set_catalog(catalog_.get());
    updates_.hooks.catalog = [&library](std::shared_ptr<const Catalog> c) { library.set_catalog(std::move(c)); };
    catalog_.computer.room = [&library] { return library.room ? library.room() : std::optional<Room>(); };
    library.refreshed = [this] { updates_.look(); };
    board_.on_change({"library"}, [this] { updates_.show_catalog(); });                    // what fits here is another matter now
}

void UpdatesModule::use(SettingsModule& settings) {
    const auto follow = [this, &settings] { updates_.automatic(settings.values().on("look-for-updates")); };
    follow();
    settings.on_change(follow);
}

void UpdatesModule::use(Backup& backup) {
    updates_.hooks.restore_point = [&backup](const std::string& text) {
        std::string name, err;
        if (!backup.make_point("update", text, {}, name, err)) console::warn("no restore point before the update: %s\n", console::reason(err));
        return name;
    };
    updates_.hooks.restore = [&backup](const std::string& name) {
        std::string before, err;
        if (!backup.back_to(name, {}, before, err)) console::warn("settings of the earlier version not restored: %s\n", console::reason(err));
    };
}

void UpdatesModule::use(Life& life) {
    updates_.hooks.restart = [&life](Updates::Restart when) {
        if (when == Updates::Restart::Not) life.not_yet();
        else life.end(Life::End::Update, when == Updates::Restart::Now ? When::Now : When::Idle);
    };
}

bool UpdatesModule::another_version() { return Versions(folders::root(), kProductVersion).at_start() == Versions::Start::StartAgain; }

}  // namespace bfuzed
