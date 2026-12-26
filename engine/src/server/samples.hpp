#pragma once
// Development only: while a part of the server is being built, its topics and answers come from example files, so that everything around it can be built and tried.
#include <string>

#include "server/board.hpp"
#include "server/routes.hpp"

namespace bfuzed {
class Samples {
public:
    explicit Samples(Board& board);                           // after all others: it takes only the topics that nobody makes
    explicit operator bool() const { return !folder_.empty(); }
    bool answer(Asked& a) const;                              // for Routes::otherwise: GET /v1/a/b is a_b.json, and {"throws": "why"} in it an error of ours; false: there is none
    void fill();                                              // topics that nobody has put yet

private:
    std::string read(const std::string& name) const;

    Board& board_;
    std::string folder_;
};

}  // namespace bfuzed
