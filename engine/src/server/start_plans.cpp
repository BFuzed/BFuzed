#include "server/start_plans.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "platform/helper.hpp"
#include "util/console.hpp"

namespace bfuzed {
namespace {
constexpr double kLongest = 8.0;                              // seconds: a drive that sleeps has to turn first

const Json* at(const Json* j, const char* key) { return j ? j->get(key) : nullptr; }
double number(const Json* j) { return j && j->type == Json::Num ? std::strtod(j->s.c_str(), nullptr) : 0; }

}  // namespace

std::string StartPlan::text() const {
    const int percent = static_cast<int>(std::lround(outside * 100));
    return percent > 0 ? std::to_string(percent) + " % of the model then lies in RAM." : std::string();
}

StartPlan read_plan(const std::string& json) {
    StartPlan p;
    Json j;
    std::string err;
    const size_t begin = json.rfind("{\"model\"");            // (what a library has printed before it is none of ours)
    if (begin == std::string::npos || !json_parse(json.substr(begin, json.find_first_of("\r\n", begin) - begin), j, err)) return p;
    p.known = true;
    const Json* const fits = j.get("fits");
    p.fits = !fits || fits->type != Json::Bool || fits->b;
    if (const Json* why = j.get("why"); why && why->type == Json::Str) p.why = why->s;
    if (const Json* by = at(j.get("short"), "by"); by && by->type == Json::Str) p.by = by->s;
    if (const Json* of = at(j.get("short"), "of"); of && of->type == Json::Str) p.of = of->s;
    if (const Json* cards = j.get("cards"); cards && cards->type == Json::Arr)
        for (const Json& c : cards->a) p.vram += number(c.get("weights")) + number(c.get("conversations")) + number(c.get("buffers"));
    p.ram = number(at(j.get("ram"), "weights")) + number(at(j.get("ram"), "engine"));
    if (const Json* in = j.get("in_vram"); in && in->type == Json::Num) p.outside = std::clamp(1 - number(in), 0.0, 1.0);
    p.longest = number(at(j.get("longest"), "fits"));
    p.vram_least = number(at(j.get("vram"), "least")), p.vram_most = number(at(j.get("vram"), "most")), p.ram_most = number(at(j.get("ram_limit"), "most"));
    if (const Json* autos = j.get("auto"); autos && autos->type == Json::Obj) p.autos = *autos;
    return p;
}

StartPlans::~StartPlans() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        over_ = true, next_ = {};
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

StartPlan StartPlans::ask(const std::vector<std::string>& words, long long instead_of) const {
    std::vector<std::string> all = {"--plan"};
    all.insert(all.end(), words.begin(), words.end());
    if (instead_of > 0) all.insert(all.end(), {"--instead-of", std::to_string(instead_of)});
    const std::optional<std::string> said = ask_helper(program_, all, kLongest);
    const StartPlan p = said ? read_plan(*said) : StartPlan();
    if (!p.known) console::detail("The engine did not say what a start would take (%s, %zu bytes): %s\n", said ? "no plan in its answer" : "no answer", said ? said->size() : 0, said ? said->substr(0, 300).c_str() : "");
    return p;
}

void StartPlans::later(std::function<void()> f) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (over_) return;
    next_ = std::move(f);
    if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
    wake_.notify_all();
}

void StartPlans::run() {
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
        wake_.wait(lock, [this] { return over_ || next_; });
        if (over_) return;
        const std::function<void()> f = std::exchange(next_, {});
        lock.unlock();
        f();
        lock.lock();
    }
}

}  // namespace bfuzed
