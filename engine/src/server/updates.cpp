#include "server/updates.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <system_error>

#include "platform/file_facts.hpp"
#include "product.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"
#include "util/whole_file.hpp"

namespace bfuzed {
namespace fs = std::filesystem;

namespace {
constexpr uint64_t kMostText = 4u << 20;                      // of a catalogue, of the note about a release
constexpr uint64_t kSpare = 300ull << 20;                     // room that stays free on the drive besides what a new version takes
constexpr double kDay = 24 * 3600.0, kWeek = 7 * kDay;
constexpr const char* kId = "update";                         // of the download, of the note
constexpr const char* kTooOld = "This version cannot bring it in by itself. Download the new one and unpack it over this folder: your models and settings stay.";
constexpr const char* kNotTogether = "The new version could not be put together. Nothing was changed.";
constexpr const char* kUnderWay = "A change of the version is under way already.";

fs::path path_of(std::string_view text) { return fs::path(std::u8string(text.begin(), text.end())); }

std::string shown(const std::string& version) {               // "1.3.0" is told as 1.3
    return version.size() > 4 && version.ends_with(".0") && std::count(version.begin(), version.end(), '.') == 2 ? version.substr(0, version.size() - 2) : version;
}

std::string size_text(uint64_t bytes) {
    const double mb = static_cast<double>(bytes) / 1e6;
    return mb >= 1000.0 ? json_text(mb / 1000.0, 1) + " GB" : json_text(std::ceil(mb), 0) + " MB";
}

std::vector<std::string> texts(const Json* v) {
    std::vector<std::string> all;
    if (v && v->type == Json::Arr)
        for (const Json& x : v->a)
            if (x.is_str()) all.push_back(x.s);
    return all;
}

std::string text_of(const Json& j, const char* key) {
    const Json* v = j.get(key);
    return v && v->is_str() ? v->s : std::string();
}

double number_of(const Json& j, const char* key) {
    const Json* v = j.get(key);
    return v && v->type == Json::Num ? std::strtod(v->s.c_str(), nullptr) : 0.0;
}

uint64_t bytes_of(const Json* j, const char* key) { return j ? static_cast<uint64_t>(std::max(0.0, number_of(*j, key))) : 0; }

}  // namespace

// The catalogue is there from now on: others build on it before anything starts.
Updates::Updates(UpdatesOptions opt, Board& board, Notes& notes, Timers& timers, Downloads& downloads, CatalogKeeper& catalog)
    : opt_(std::move(opt)), board_(board), notes_(notes), timers_(timers), downloads_(downloads), catalog_(catalog), versions_(opt_.root, opt_.own) {
    load();
    catalog_.open(kept_.withdrawn, kept_.known);
    kept_.known = catalog_.known();
}

Updates::~Updates() { stop(); }

// ---- what is remembered ----

void Updates::load() {
    std::string note;
    const Json j = read_own_json(opt_.state, note);
    if (j.type != Json::Obj) return;
    kept_.looked = number_of(j, "looked"), kept_.answered = number_of(j, "answered"), kept_.later = number_of(j, "later");
    kept_.skip = text_of(j, "skip"), kept_.updated_from = text_of(j, "updated_from"), kept_.point = text_of(j, "point");
    if (const Json* v = j.get("restore")) kept_.restore = v->b;
    kept_.withdrawn = texts(j.get("withdrawn_keys"));
    for (std::string& s : texts(j.get("known"))) kept_.known.insert(std::move(s));
}

void Updates::save() {
    std::string text, err;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        text = JsonObject()("version", 1)("looked", kept_.looked, 0)("answered", kept_.answered, 0)("later", kept_.later, 0)("skip", kept_.skip)("updated_from", kept_.updated_from)("point", kept_.point)("restore", kept_.restore)(
                   "withdrawn_keys", kept_.withdrawn)("known", std::vector<std::string>(kept_.known.begin(), kept_.known.end())).str();
    }
    if (!write_whole(opt_.state, text + "\n", err)) console::warn("state of the updates not saved: %s\n", console::reason(err));
}

// ---- its thread ----

void Updates::begin(std::function<void()> work) {
    const std::lock_guard<std::mutex> lock(work_mu_);
    if (stop_) return;
    jobs_.push_back(std::move(work));
    if (working_) return;
    if (work_.joinable()) work_.join();                       // the last one has ended
    working_ = true;
    work_ = std::thread([this] {
        std::unique_lock<std::mutex> l(work_mu_);
        while (!jobs_.empty() && !stop_) {
            const std::function<void()> f = std::move(jobs_.front());
            jobs_.pop_front();
            l.unlock();
            f();
            l.lock();
        }
        working_ = false;
    });
}

void Updates::start() {
    started_ = rule_now();
    const VersionChange c = versions_.change();
    std::vector<std::string> withdrawn;
    std::string point;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        withdrawn = kept_.withdrawn;
        previous_ = versions_.previous();
        if (c.step == VersionChange::Trying && c.to == opt_.own && kept_.restore) point = kept_.point, kept_.restore = false;
    }
    if (!point.empty()) {                                     // once, also when this version needs another try
        save();
        if (hooks.restore) hooks.restore(point);
    }
    std::string err;
    if (c.step == VersionChange::Back || c.step == VersionChange::Refused) {                   // the new version did not come up, or the files at the top could not be changed: this one is here again
        versions_.note(VersionChange(), err);
        const bool started = c.step == VersionChange::Back;
        const std::string text = "BFuzed " + shown(c.to) + (started ? " did not start. " : " could not be put in place. ") + shown(opt_.own) + " is running again, with everything as it was.";
        const console::Together with_its_file;
        console::warn("BFuzed %s %s, %s is running again: %s\n", console::ours(shown(c.to)), started ? "did not start" : "not installed", console::ours(shown(opt_.own)), console::reason(c.why));
        const std::string error = hooks.fault ? hooks.fault(text, c.why) : "";
        {
            const std::lock_guard<std::mutex> lock(mu_);
            state_ = State::Failed, failed_ = Failure{c.to, started ? "start" : "place", text, c.why, error};
            if (started) kept_.skip = c.to;                   // not offered again until there is a newer one
            kept_.restore = false;
        }
        Note n;
        n.rank = Note::Rank::Waits;
        n.kind = "update_failed";
        n.text = text;
        n.keys = {{Note::Key::Go, "Show the error", "#settings/about?show=error", ""}, {Note::Key::Copy, "Copy for a report", text + "\n" + c.why, ""}};
        n.error = error;
        n.can_hide = true, n.notify = true;
        notes_.put("update_failed", std::move(n));
    } else if (c.step == VersionChange::Fetching || c.step == VersionChange::Ready) {          // what was begun goes on
        const bool ready = c.step == VersionChange::Ready;
        std::string file;
        auto f = std::make_unique<Found>();
        if (read_whole(versions_.folder(c.to) + (ready ? "/package.json" : ".new/list.json"), file, err) == FileRead::Yes && read_package_list(file, withdrawn, f->list, err)) {
            f->version = f->list.version, f->date = f->list.date, f->news = f->list.news, f->page = opt_.sources.releases + "/" + opt_.project + "/releases/tag/v" + f->version;
            f->name = c.package;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                found_ = std::move(f);
                state_ = ready ? State::Ready : State::Fetching;
                when_ = c.at_start ? "next start" : "idle";
            }
            const std::optional<DownloadStatus> d = downloads_.status(kId);
            if (!ready && d && d->state == DownloadState::Done) begin([this] { put_together_now(); });
            else if (!ready && d && d->state == DownloadState::Failed) {                       // "Try again" goes on where it is
                const std::lock_guard<std::mutex> lock(mu_);
                state_ = State::Failed, failed_ = Failure{c.to, "download", d->text, d->detail, d->note == kId ? "" : d->note};
            } else if (!ready && !d && !c.package.empty()) begin([this] { fetch_now(); });
            else if (!ready && !d) {                          // it came from the drive, and nobody knows from where: it is offered again
                versions_.note(VersionChange(), err);
                const std::lock_guard<std::mutex> lock(mu_);
                state_ = State::None;
                found_.reset();
            } else if (!ready) follow();
        } else {
            versions_.note(VersionChange(), err);
        }
    }
    save();
    show();
    show_catalog();
    next_look(opt_.first_look);
}

void Updates::listens() {
    const VersionChange c = versions_.change();
    if (versions_.came_up()) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            kept_.updated_from = c.from;
            previous_ = versions_.previous();
        }
        save();
        console::say("updated to BFuzed %s (was %s)\n", console::ours(opt_.own), console::ours(c.from));
        notes_.tell("updated", "BFuzed " + shown(opt_.own) + " is running.", "#settings/about?show=news", {{Note::Key::Go, "What's new", "#settings/about?show=news", ""}});
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        std::error_code ec;
        const fs::path edited = path_of(opt_.edited) / kept_.updated_from;
        if (!kept_.updated_from.empty() && fs::is_directory(edited, ec)) {
            edited_ = 0;
            edited_in_ = fs::path(edited).make_preferred().string();
            for (fs::recursive_directory_iterator it(edited, ec), end; !ec && it != end; it.increment(ec)) edited_ += it->is_regular_file(ec);
        }
    }
    show();
    if (const VersionChange now = versions_.change(); now.step == VersionChange::None) begin([this] { versions_.clear_away(opt_.edited); });
}

void Updates::stop() {
    {
        const std::lock_guard<std::mutex> lock(work_mu_);
        if (stop_) return;
        stop_ = true;
        if (line_) line_->cancel();
    }
    if (work_.joinable()) work_.join();
    std::string target;
    bool back;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (Timers::Id* const id : {&look_id_, &tell_id_, &follow_id_}) timers_.cancel(*id);
        target = target_, back = going_back_;
    }
    // those that keep the settings are still there: the settings as they are now, for the way back
    if (!target.empty() && hooks.restore_point) {
        const std::string point = hooks.restore_point(back ? "Before going back to " + shown(target) : "Before the update to " + shown(target));
        const std::lock_guard<std::mutex> lock(mu_);
        if (!point.empty() && !back) kept_.point = point;     // whoever goes back wants the one of then
    }
    save();
}

bool Updates::change() {
    std::string target;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        target = target_;
    }
    if (target.empty()) return false;
    versions_.keep_edited(opt_.own, opt_.edited + "/" + opt_.own);
    std::string err;
    if (!versions_.put_in_place(target, err)) {
        console::warn("BFuzed %s not installed: %s\n", console::ours(target), console::reason(err));
        VersionChange c = versions_.change();                 // told at the next start
        c.step = VersionChange::Refused, c.from = opt_.own, c.to = target, c.why = err;
        versions_.note(c, err);
        return false;
    }
    return true;
}

// ---- looking ----

void Updates::next_look(double seconds) {
    const std::lock_guard<std::mutex> lock(mu_);
    timers_.cancel(look_id_);
    if (automatic_) look_id_ = timers_.after(seconds, [this] { look(); });
}

void Updates::automatic(bool on) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (automatic_ == on) return;
        automatic_ = on;
    }
    next_look(1.0);
}

void Updates::look(std::function<void(const std::string&)> done) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (done) waiting_.push_back(std::move(done));
        if (looking_) return;                                 // the end of that one is told
        looking_ = true;
    }
    begin([this] { look_now(); });
}

bool Updates::fetch(https::Session& net, const https::Request& r, std::string& body, https::Answer& a) {
    https::Connection c(net);
    {
        const std::lock_guard<std::mutex> lock(work_mu_);
        if (stop_) return false;
        line_ = &c;
    }
    body.clear();
    if (r.to == 0) a = https::get_text(c, r.url, kMostText, body);
    else {
        https::Sink sink;
        sink.take = [&body](const uint8_t* data, size_t n) { body.append(reinterpret_cast<const char*>(data), n); return true; };
        a = c.get(r, sink);
    }
    const std::lock_guard<std::mutex> lock(work_mu_);
    line_ = nullptr;
    return a.ok() && !stop_;
}

// Why nothing came, for the topic: a fixed word and a sentence. 404 is no trouble: nothing has been published there.
void Updates::trouble(const https::Answer& a) {
    std::string kind, text;
    switch (a.trouble) {
        case https::Trouble::None:
            if (a.status == 404) return;
            kind = "server", text = "The server has a problem (HTTP " + std::to_string(a.status) + "). BFuzed looks again by itself.";
            break;
        case https::Trouble::Cancelled: return;
        case https::Trouble::NoLibrary: kind = "library", text = "BFuzed needs libcurl to look for updates: sudo apt install libcurl4"; break;
        case https::Trouble::Certificate: kind = "blocked", text = "The server could not prove its identity. Check the date and time of this computer."; break;
        case https::Trouble::Proxy: kind = "blocked", text = "The proxy did not let the request through."; break;
        case https::Trouble::Resolve:
        case https::Trouble::Connect:
        case https::Trouble::Timeout:
        case https::Trouble::Broken: kind = "offline", text = "No connection to the internet."; break;
        default: kind = "server", text = "What came back could not be read."; break;
    }
    const std::lock_guard<std::mutex> lock(mu_);
    if (trouble_kind_.empty()) trouble_kind_ = kind, trouble_ = text, trouble_detail_ = a.detail;
}

// Something came, and it is not what the project has signed. Without any signature it is most likely the sign-in page of a network.
void Updates::not_genuine(Signature s, const std::string& err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!trouble_kind_.empty()) return;
    const bool page = s == Signature::None;
    trouble_kind_ = page ? "blocked" : "unsigned", trouble_detail_ = err;
    trouble_ = page ? "Something else came back than what was asked for. Does this network want you to sign in?" : "The file from the server is not genuine. Nothing was changed.";
}

void Updates::withdraw(const std::string& by, const std::vector<std::string>& keys) {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const std::string& k : keys)
        if (may_withdraw(by, k) && std::find(kept_.withdrawn.begin(), kept_.withdrawn.end(), k) == kept_.withdrawn.end()) kept_.withdrawn.push_back(k);
}

void Updates::look_now() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        trouble_kind_.clear(), trouble_.clear(), trouble_detail_.clear();
    }
    bool answered = false;
    {
        https::Session net(opt_.agent, opt_.sources.hosts);
        answered = look_for_catalog(net);
        answered = look_for_version(net) && answered;
    }
    std::vector<std::function<void(const std::string&)>> waiting;
    std::string text;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const double now = wall_now();
        kept_.looked = now;
        if (answered) kept_.answered = now;
        waiting.swap(waiting_);
        looking_ = false;
        text = !trouble_.empty() ? trouble_ : state_ == State::Available && found_ ? "BFuzed " + shown(found_->version) + " is available." : "BFuzed " + shown(opt_.own) + " is the newest version.";
    }
    if (stop_) return;
    save();
    show();
    show_catalog();
    tell();
    next_look(rule_time(opt_.every));
    for (const auto& f : waiting) f(text);
}

// True: somebody has answered, with something of ours or with nothing at all.
bool Updates::look_for_catalog(https::Session& net) {
    const std::shared_ptr<const Catalog> now = catalog_.get();
    std::vector<std::string> withdrawn;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        withdrawn = kept_.withdrawn;
    }
    const std::vector<std::string> places = {now->moved_to.empty() ? opt_.sources.raw + "/" + opt_.project + "/main/catalog/catalog.json" : now->moved_to, opt_.sources.releases + "/" + opt_.project + "/releases/latest/download/catalog.json"};
    bool answered = false;
    for (const std::string& url : places) {
        std::string body, err;
        https::Request r;
        r.url = url;
        https::Answer a;
        if (!fetch(net, r, body, a)) {
            if (stop_) return false;
            answered = answered || a.status == 404;
            trouble(a);
            continue;
        }
        Signature s;
        const CatalogKeeper::Offer o = catalog_.offer(body, withdrawn, s, err);
        if (o == CatalogKeeper::Offer::Refused) { not_genuine(s, err); continue; }
        const std::shared_ptr<const Catalog> c = catalog_.get();
        if (o == CatalogKeeper::Offer::Taken) {
            console::detail("catalog of %s: %d models\n", console::ours(c->date), static_cast<int>(c->families.size()));
            withdraw(c->key, c->withdrawn_keys);
            if (hooks.catalog) hooks.catalog(c);
        }
        const std::lock_guard<std::mutex> lock(mu_);
        trouble_kind_.clear(), trouble_.clear(), trouble_detail_.clear();                      // one of the two was enough
        return true;
    }
    return answered;
}

bool Updates::look_for_version(https::Session& net) {
    std::vector<std::string> withdrawn;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        withdrawn = kept_.withdrawn;
        if (state_ != State::None && state_ != State::Available && state_ != State::Failed) return true;       // one is under way already
    }
    const std::string releases = opt_.sources.releases + "/" + opt_.project + "/releases";
    std::string body, err;
    https::Request r;
    r.url = releases + "/latest/download/release.json";
    https::Answer a;
    if (!fetch(net, r, body, a)) { trouble(a); return a.status == 404; }
    SignedText t;
    if (const Signature s = read_signed(body, kSignedRelease, withdrawn, t); s != Signature::Good) { not_genuine(s, words(s)); return false; }
    Json j;
    if (!json_parse(t.text, j, err) || j.type != Json::Obj) return false;
    withdraw(t.key, texts(j.get("withdrawn_keys")));
    auto f = std::make_unique<Found>();
    f->version = text_of(j, "version"), f->date = text_of(j, "date"), f->page = text_of(j, "page"), f->news = texts(j.get("news"));
    if (f->version.empty() || compare_versions(f->version, opt_.own) <= 0) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (state_ == State::Available) state_ = State::None, found_.reset();
        return true;
    }
    if (f->page.rfind(opt_.sources.releases + "/", 0) != 0) f->page = releases;
    // the package that this folder is made of, and its list
    std::error_code ec;
    const std::string edition = this_system() == "linux-x64" ? "linux" : fs::exists(path_of(opt_.root) / "BFuzed Studio.exe", ec) ? "studio" : "windows";
    const Json* mine = nullptr;
    if (const Json* all = j.get("packages"); all && all->type == Json::Arr)
        for (const Json& p : all->a)
            if (text_of(p, "id") == edition) mine = &p;
    const Json* list = mine ? mine->get("list") : nullptr;
    const ListPlace place{bytes_of(list, "at"), bytes_of(list, "packed"), bytes_of(list, "bytes")};
    f->name = mine ? text_of(*mine, "name") : "";
    if (number_of(j, "format") > 1 || !place.packed || place.packed > kMostText || place.bytes > kMostText || !safe_name(f->name)) f->cannot = kTooOld;
    else {
        r.url = releases + "/download/v" + f->version + "/" + https::encode_path(f->name);
        r.from = place.at, r.to = place.at + place.packed;
        std::string file;
        if (!fetch(net, r, body, a)) { trouble(a); return false; }
        if (!unpack_list(body, place, file, err) || !read_package_list(file, withdrawn, f->list, err) || f->list.version != f->version || f->list.system != this_system() || f->list.edition != edition) {
            not_genuine(Signature::Wrong, err.empty() ? "The package belongs to something else." : err);
            return false;
        }
        const std::string why = lacks(f->list);
        if (compare_versions(opt_.own, f->list.from) < 0) f->cannot = kTooOld;
        else if (!why.empty()) f->cannot = why;
        const Known known = versions_.contents(Versions::Read::No);
        for (const std::string& id : parts_needed(f->list, known)) f->to_fetch += f->list.part(id)->bytes;
    }
    const std::lock_guard<std::mutex> lock(mu_);
    if (!found_ || found_->version != f->version) console::say("BFuzed %s is available, see Settings, About\n", console::ours(shown(f->version)));
    if (state_ != State::Failed || !failed_ || f->version != failed_->version) state_ = State::Available, failed_.reset();
    found_ = std::move(f);
    from_file_.clear();
    return true;
}

// ---- bringing it in ----

bool Updates::may_change(std::string& why) const {
    if (!opt_.cannot.empty()) { why = opt_.cannot; return false; }
    return true;
}

std::string Updates::get(const std::string& when) {
    std::string version, name, err;
    PackageList l;
    bool local;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!found_ || (state_ != State::Available && state_ != State::Failed)) return state_ == State::None ? "BFuzed " + shown(opt_.own) + " is the newest version." : "";
        if (!found_->cannot.empty()) return found_->cannot;
        version = found_->version, name = found_->name, l = found_->list;
        when_ = when;
        local = !from_file_.empty();
    }
    if (!may_change(err)) return err;
    if (versions_.complete(version, true, err)) {             // it lies here from an earlier attempt
        begin([this] { put_together_now(); });
        return "";
    }
    const Known known = versions_.contents(Versions::Read::No);
    uint64_t fetch_bytes = 0;
    for (const std::string& id : parts_needed(l, known)) fetch_bytes += local ? 0 : l.part(id)->bytes;
    std::error_code ec;
    const uint64_t need = fetch_bytes + unpacked_bytes(l, known) + kSpare;
    const fs::space_info room = fs::space(path_of(opt_.root), ec);
    const std::string drive = path_of(opt_.root).root_name().string();
    if (!ec && room.available < need) return size_text(need) + " are needed" + (drive.empty() ? "" : " on " + drive) + ", " + size_text(room.available) + " are free.";
    const std::string fresh = versions_.folder(version) + ".new";
    fs::create_directories(path_of(fresh) / "parts", ec);
    if (ec || !write_whole(fresh + "/list.json", l.file, err)) return kNotOurFolder;
    VersionChange c;
    c.step = VersionChange::Fetching, c.from = opt_.own, c.to = version, c.package = local ? "" : name;
    if (!versions_.note(c, err)) return err;
    set_state(local ? State::Checking : State::Fetching);
    begin([this, local] { local ? put_together_now() : fetch_now(); });
    return "";
}

// Which parts have to come is certain only when the files that lie here have been read: that takes a moment, so it is not done at every look.
void Updates::fetch_now() {
    PackageList l;
    std::string name;
    const auto wanted = [this] {
        const std::lock_guard<std::mutex> lock(mu_);
        return found_ && state_ == State::Fetching;           // it may have been cancelled meanwhile
    };
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!found_) return;
        l = found_->list, name = found_->name;
    }
    const std::vector<std::string> ids = parts_needed(l, versions_.contents(Versions::Read::Anew));
    if (stop_ || !wanted()) return;                           // stopped: the next start goes on
    if (ids.empty()) {
        set_state(State::Checking);
        return put_together_now();
    }
    Wanted w;
    w.id = kId, w.title = "BFuzed " + shown(l.version), w.note = kId;
    for (const std::string& id : ids) {
        const PackagePart* p = l.part(id);
        WantedFile f;
        f.urls = {opt_.sources.releases + "/" + opt_.project + "/releases/download/v" + l.version + "/" + https::encode_path(name)};
        f.folder = versions_.folder(l.version) + ".new/parts", f.name = id, f.from = p->at, f.bytes = p->bytes, f.sha256 = p->sha256, f.role = "part", f.replace = true;
        w.files.push_back(std::move(f));
    }
    DownloadProblem why;
    if (downloads_.add(w, why)) follow();
    else fail("download", why.text, why.detail, is_fault(why.reason));
}

void Updates::set_state(State s) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        state_ = s;
        if (s != State::Failed) failed_.reset();
    }
    show();
    tell();
}

void Updates::follow() {
    const std::lock_guard<std::mutex> lock(mu_);
    timers_.cancel(follow_id_);
    follow_id_ = timers_.after(1.0, [this] {
        bool on;
        {
            const std::lock_guard<std::mutex> l(mu_);
            on = state_ == State::Fetching;
        }
        if (!on) return;
        show();
        follow();
    });
}

void Updates::heard(const DownloadEvent& e) {
    if (e.id != kId) return;
    State s;
    bool broke_off;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        s = state_;
        broke_off = s == State::Failed && failed_ && failed_->fault == "download";
    }
    if (s != State::Fetching && !broke_off) return;
    const std::optional<DownloadStatus> d = downloads_.status(kId);
    if (!d) cancel();                                         // the user has thrown it away
    else if (d->state == DownloadState::Done) {
        set_state(State::Checking);
        begin([this] { put_together_now(); });
    } else if (d->state == DownloadState::Failed) {           // the download stays: "Try again" goes on where it is
        std::string error = d->note == kId ? "" : d->note;    // its note keeps the name of the error also for the next start
        if (e.kind == DownloadEvent::Failed) {
            error = hooks.fault && is_fault(d->reason) ? hooks.fault(d->text, d->detail) : "";
            downloads_.set_note(kId, error.empty() ? kId : error);
        }
        const std::lock_guard<std::mutex> lock(mu_);
        state_ = State::Failed, failed_ = Failure{found_ ? found_->version : "", "download", d->text, d->detail, error};
    } else if (broke_off) {                                   // it was told to go on in the list of the downloads
        set_state(State::Fetching);
        follow();
    }
    show();
}

void Updates::cancel() {
    std::string err;
    versions_.note(VersionChange(), err);
    bool waited;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        waited = state_ == State::Waiting;
        state_ = found_ ? State::Available : State::None;
        failed_.reset();
        target_.clear(), when_.clear();
        going_back_ = false;
        from_file_.clear();
    }
    if (waited && hooks.restart) hooks.restart(Restart::Not);
    downloads_.discard(kId);
    begin([this] {
        downloads_.discard(kId);                              // fetch_now() may have been about to begin it
        versions_.clear_away(opt_.edited);
    });
    show();
    tell();
}

void Updates::fail(const std::string& fault, const std::string& message, const std::string& detail, bool ours) {
    std::string err;
    versions_.note(VersionChange(), err);
    const console::Together with_its_file;
    console::warn("update failed: %s\n", console::reason(message));
    console::detail("  %s: %s\n", console::ours(fault), console::reason(detail));
    const std::string error = ours && hooks.fault ? hooks.fault(message, detail) : "";
    {
        const std::lock_guard<std::mutex> lock(mu_);
        state_ = State::Failed, failed_ = Failure{found_ ? found_->version : "", fault, message, detail, error};
    }
    show();
}

void Updates::put_together_now() {
    PackageList l;
    std::string file, err;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!found_) return;
        l = found_->list, file = from_file_;
        state_ = State::Checking, checking_ = 0.0;
    }
    show();
    const std::string folder = versions_.folder(l.version), fresh = folder + ".new";
    std::error_code ec;
    if (!versions_.complete(l.version, true, err)) {
        const Known known = versions_.contents(Versions::Read::Once);
        std::map<std::string, PartPlace> parts;
        for (const PackagePart& p : l.parts) parts[p.id] = file.empty() ? PartPlace{fresh + "/parts/" + p.id, 0} : PartPlace{file, p.at};
        const bool ok = put_together(l, known, parts, fresh, [this](double share) {
            bool step;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                step = share - checking_ >= 0.05;
                if (step) checking_ = share;
            }
            if (step) show();
            return !stop_.load();
        }, err);
        if (stop_) return;                                    // the next start goes on
        if (!ok) return fail("files", kNotTogether, err);
        for (const PackagePart& p : l.parts) fs::remove(path_of(fresh) / "parts" / p.id, ec);
        fs::remove(path_of(fresh) / "parts", ec);
        fs::remove(path_of(fresh) / "list.json", ec);
        fs::remove(path_of(fresh) / "list.json.old", ec);
        if (fs::exists(path_of(folder), ec)) fs::rename(path_of(folder), path_of(folder + ".old"), ec);          // half of one, from another time
        fs::rename(path_of(fresh), path_of(folder), ec);
        if (ec) return fail("files", kNotTogether, "'" + folder + "' cannot be written: " + files::system_error(ec));
        if (!versions_.complete(l.version, false, err)) return fail("files", kNotTogether, err);
    }
    VersionChange c;
    c.step = VersionChange::Ready, c.from = opt_.own, c.to = l.version, c.at_start = true;     // whatever comes between, the next start brings it
    if (!versions_.note(c, err)) return fail("files", kNotTogether, err);
    downloads_.discard(kId);
    std::string when;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        state_ = State::Ready;
        when = when_;
    }
    show();
    if (when != "next start") apply(when);
}

void Updates::apply(const std::string& when) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if ((state_ != State::Ready && state_ != State::Waiting) || !found_) return;
        state_ = State::Waiting;
        target_ = found_->version, going_back_ = false;
        when_ = when;
        kept_.restore = false;
    }
    show();
    if (hooks.restart) hooks.restart(when == "now" ? Restart::Now : Restart::WhenIdle);
}

// It is there and takes over at the next start, whenever that is; or, on the way back to the version before: nothing changes.
void Updates::not_now() {
    bool waited;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        waited = state_ == State::Waiting;
        if (waited && going_back_) {
            state_ = found_ ? State::Available : State::None;
            kept_.restore = false;
            if (kept_.skip == opt_.own) kept_.skip.clear();
        } else state_ = State::Ready;
        when_ = state_ == State::Ready ? "next start" : "";
        target_.clear();
        going_back_ = false;
    }
    if (waited && hooks.restart) hooks.restart(Restart::Not);
    save();
    show();
}

// ---- what the page sees ----

void Updates::tell() {
    bool there = false;
    std::string version;
    double wait = 0.0;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        there = state_ == State::Available && found_ && found_->version != kept_.skip && wall_now() >= kept_.later;
        if (there) version = found_->version;
        wait = started_ + rule_time(opt_.quiet) - rule_now();
    }
    if (!there) return notes_.take(kId);
    if (wait > 0.0) {                                         // nobody is told of something new in the first minute
        const std::lock_guard<std::mutex> lock(mu_);
        timers_.cancel(tell_id_);
        tell_id_ = timers_.after(wait, [this] { tell(); });
        return;
    }
    Note n;
    n.rank = Note::Rank::News;
    n.kind = "update";
    n.text = "BFuzed " + shown(version) + " is available.";
    n.keys = {{Note::Key::Go, "What's new", "#settings/about?show=news", ""}, {Note::Key::Call, "Later", "/v1/update/later", "{}"}};
    notes_.put(kId, std::move(n));
}

void Updates::show() {
    static constexpr const char* kWords[] = {"none", "available", "fetching", "checking", "ready", "waiting", "failed"};
    std::string why;
    const bool can = may_change(why);
    const std::optional<DownloadStatus> d = downloads_.status(kId);
    JsonObject o;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const std::string cannot = !can ? why : found_ ? found_->cannot : "";
        std::optional<double> percent;
        std::string text;                                     // what holds the download up
        if (state_ == State::Checking) percent = std::floor(checking_ * 100.0);
        if (state_ == State::Fetching && d) {
            percent = d->bytes ? std::floor(100.0 * static_cast<double>(d->done) / static_cast<double>(d->bytes)) : 0.0;
            if (d->state != DownloadState::Running && d->state != DownloadState::Checking) text = d->text;
        }
        o("state", kWords[static_cast<int>(state_)])("own", opt_.own)("version", text_or_null(found_ ? found_->version : ""))("date", text_or_null(found_ ? found_->date : ""))("news", found_ ? found_->news : std::vector<std::string>())(
            "page", text_or_null(found_ ? found_->page : opt_.sources.releases + "/" + opt_.project + "/releases"))("bytes", found_ ? std::optional<uint64_t>(from_file_.empty() ? found_->to_fetch : 0) : std::nullopt)("percent", percent)(
            "text", text_or_null(text))("when", text_or_null(when_))("next", text_or_null(state_ == State::Waiting ? target_ : state_ == State::Ready && found_ ? found_->version : ""))("can", cannot.empty())("why_not", text_or_null(cannot))(
            "skipped", found_ && found_->version == kept_.skip)("quiet_until", wall_now() < kept_.later ? std::optional<double>(kept_.later) : std::nullopt)("previous", text_or_null(previous_))(
            "looked", kept_.looked > 0.0 ? std::optional<double>(kept_.looked) : std::nullopt)(
            "trouble", trouble_.empty() ? Raw{"null"} : Raw{JsonObject()("kind", trouble_kind_)("text", trouble_)("detail", text_or_null(trouble_detail_)).str()})(
            "failed", !failed_ ? Raw{"null"} : Raw{JsonObject()("version", text_or_null(failed_->version))("fault", failed_->fault)("message", failed_->message)("detail", text_or_null(failed_->detail))("error", text_or_null(failed_->error)).str()})(
            "updated_from", text_or_null(kept_.updated_from))("edited", edited_ ? Raw{JsonObject()("files", edited_)("folder", edited_in_).str()} : Raw{"null"});
    }
    board_.put("update", o.str());
}

void Updates::show_catalog() {
    const std::shared_ptr<const Catalog> c = catalog_.get();
    JsonObject o;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        // the catalogue that is here is good enough for a while: without a connection nothing is said for a week
        const bool tell = !trouble_.empty() && (trouble_kind_ != "offline" || wall_now() - kept_.answered > kWeek);
        o("date", text_or_null(c->date))("serial", c->serial)("looked", kept_.answered > 0.0 ? std::optional<double>(kept_.answered) : std::nullopt)(
            "trouble", tell ? Raw{JsonObject()("kind", trouble_kind_)("text", trouble_).str()} : Raw{"null"})("newer_needed", c->left_out);
    }
    o("models", Raw{catalog_.models()});
    board_.put("catalog", o.str());
}

std::vector<Route> Updates::routes() {
    const auto when_of = [](const Asked& a) { const std::string w = a.text("when"); return w == "now" || w == "next start" ? w : std::string("idle"); };
    const auto answer = [this](Asked& a, const std::string& err) {
        if (!err.empty()) return a.refuse(409, "cannot_update", err);
        a.reply(board_.get("update"));
    };
    return {
        {"POST", "/v1/update/look", Right::Manage, [this](Asked& a) { look(); a.reply(JsonObject()("state", "looking"), 202); }},
        {"POST", "/v1/catalog/look", Right::Manage, [this](Asked& a) { look(); a.reply(JsonObject()("state", "looking"), 202); }},
        {"POST", "/v1/catalog/seen", Right::Manage, [this](Asked& a) {
            if (catalog_.seen(a.text("model"))) {
                {
                    const std::lock_guard<std::mutex> lock(mu_);
                    kept_.known = catalog_.known();
                }
                save();
                show_catalog();
            }
            a.reply("{}");
        }},
        {"POST", "/v1/update/get", Right::Manage, [this, when_of, answer](Asked& a) { answer(a, get(when_of(a))); }},
        {"POST", "/v1/update/apply", Right::Manage, [this, when_of, answer](Asked& a) {
            const std::string when = when_of(a);
            bool ready;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                ready = state_ == State::Ready || state_ == State::Waiting;
            }
            if (!ready) return answer(a, "The new version is not here yet.");
            if (when != "next start") apply(when);
            else not_now();
            answer(a, "");
        }},
        {"POST", "/v1/update/cancel", Right::Manage, [this, answer](Asked& a) { cancel(); answer(a, ""); }},
        {"POST", "/v1/update/later", Right::Manage, [this, answer](Asked& a) {
            bool here;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                here = state_ == State::Ready || state_ == State::Waiting;
                if (!here) kept_.later = wall_now() + rule_time(kWeek);
            }
            if (here) not_now();
            else {
                save();
                show();
                tell();
            }
            answer(a, "");
        }},
        {"POST", "/v1/update/skip", Right::Manage, [this, answer](Asked& a) {
            {
                const std::lock_guard<std::mutex> lock(mu_);
                kept_.skip = a.text("version").empty() && found_ ? found_->version : a.text("version");
            }
            save();
            show();
            tell();
            answer(a, "");
        }},
        {"POST", "/v1/update/back", Right::Manage, [this, when_of, answer](Asked& a) {
            const std::string to = versions_.previous();
            std::string err;
            if (to.empty()) return answer(a, "There is no version to go back to.");
            if (!may_change(err)) return answer(a, err);
            {
                const std::lock_guard<std::mutex> lock(mu_);
                if (state_ == State::Checking || state_ == State::Waiting) return answer(a, kUnderWay);
                target_ = to, going_back_ = true;
                state_ = State::Waiting;
                kept_.skip = opt_.own;                        // the one that he leaves is not offered again
                kept_.restore = !kept_.point.empty();
            }
            save();
            show();
            if (hooks.restart) hooks.restart(when_of(a) == "now" ? Restart::Now : Restart::WhenIdle);
            answer(a, "");
        }},
        {"POST", "/v1/update/file", Right::Manage, [this, when_of, answer](Asked& a) { answer(a, from_file(a.text("path"), when_of(a))); }},
        {"GET", "/v1/update/news", Right::Manage, [this](Asked& a) {
            PackageList l;
            std::string file, err;
            if (read_whole(versions_.folder(opt_.own) + "/package.json", file, err) == FileRead::Yes) read_package_list(file, {}, l, err);
            {
                const std::lock_guard<std::mutex> lock(mu_);
                kept_.updated_from.clear();                   // he has seen it
            }
            save();
            show();
            JsonArray all;
            for (const VersionNews& v : l.history) all(JsonObject()("version", v.version)("date", text_or_null(v.date))("news", v.news)("page", opt_.sources.releases + "/" + opt_.project + "/releases/tag/v" + v.version));
            a.reply(JsonObject()("versions", all));
        }},
    };
}

// A package that the user has brought along.
std::string Updates::from_file(const std::string& path, const std::string& when) {
    std::vector<std::string> withdrawn;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        withdrawn = kept_.withdrawn;
        if (state_ == State::Checking || state_ == State::Waiting) return kUnderWay;
    }
    auto f = std::make_unique<Found>();
    std::string err;
    if (!open_package(path, withdrawn, f->list, err)) {       // the words about a signature go on after a colon, and speak of the internet when there is none
        if (err.rfind("what ", 0) == 0) err = "it is not signed by BFuzed.";
        return (err.rfind("it", 0) == 0 ? "This package cannot be used: " : "") + err;
    }
    const PackageList& l = f->list;
    if (l.system != this_system()) return "This package is for " + std::string(l.system == "linux-x64" ? "Linux." : "Windows.");
    std::error_code ec;
    if (l.edition == "windows" && fs::exists(path_of(opt_.root) / "BFuzed Studio.exe", ec)) return "This is the package without BFuzed Studio. Take BFuzed-Studio-" + l.version + "-windows-x64.zip.";
    if (compare_versions(l.version, opt_.own) <= 0) return "BFuzed " + shown(l.version) + " is not newer than this one (" + shown(opt_.own) + ").";
    if (compare_versions(opt_.own, l.from) < 0) return kTooOld;
    if (std::string why = lacks(l); !why.empty()) return why;
    f->version = l.version, f->date = l.date, f->news = l.news, f->page = opt_.sources.releases + "/" + opt_.project + "/releases/tag/v" + l.version;
    f->name = path_of(path).filename().string();
    downloads_.discard(kId);                                  // the same version may be on its way
    {
        const std::lock_guard<std::mutex> lock(mu_);
        found_ = std::move(f);
        from_file_ = path;
        state_ = State::Available, failed_.reset();
    }
    return get(when);
}

}  // namespace bfuzed
