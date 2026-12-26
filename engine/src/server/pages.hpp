#pragma once
// The files of the page and the documents, as they lie in their folders: read at each visit, so that an edit is seen after a reload. A browser that has a file already is told that it is still the same.
#include <string>

#include "server/routes.hpp"

namespace bfuzed {
class Pages : public Module {
public:
    // `licenses`: the folder in which THIRD_PARTY_LICENSES.md lies.
    Pages(std::string web, std::string docs, std::string licenses) : web_(std::move(web)), docs_(std::move(docs)), licenses_(std::move(licenses)) {}
    std::vector<Route> routes() override;

private:
    void file(Asked& a, const std::string& folder, const std::string& name) const;

    const std::string web_, docs_, licenses_;
};

}  // namespace bfuzed
