#pragma once
// The way back for whoever has edited the page so that it does not run any more. The program brings the files of the page twice: web/ is shown and may be edited, original/web/ is never touched. Under an address that
// stays the same (/original) the server sends a small page of its own, which uses nothing of web/: it names the files that differ, and one press puts the original ones back. What was edited is kept.
#include <mutex>
#include <string>
#include <vector>

#include "server/routes.hpp"

namespace bfuzed {
class OriginalPage : public Module {
public:
    // `web`: the folder that is shown. `original`: the same files as they came. `edited`: where those go that somebody has changed, in a folder of their own each time. `version`: of the program.
    OriginalPage(std::string web, std::string original, std::string edited, std::string version)
        : web_(std::move(web)), original_(std::move(original)), edited_(std::move(edited)), version_(std::move(version)) {}
    std::vector<Route> routes() override;                     // GET and POST /original

    struct Differs { std::string name; bool missing = false; };
    bool there() const;                                       // the program has brought the second copy
    std::vector<Differs> differ() const;                      // files of the page that are not as they came
    // Keeps what was changed in `kept` and puts the original files back: `n` of them. False with `err`, a sentence for the user; nothing is lost then, and what is back already stays.
    bool put_back(size_t& n, std::string& kept, std::string& err);

private:
    const std::string web_, original_, edited_, version_;
    std::mutex one_;                                          // one at a time
};

}  // namespace bfuzed
