#pragma once
// What the mini window says in every state of the engine, and what its one key does. How it looks is mini_look's.
#include <map>
#include <string>

#include "glance.hpp"
#include "menu.hpp"
#include "menu_words.hpp"
#include "mini_look.hpp"

namespace bfuzed::studio {
// While nothing runs the readings tremble: 2 %, 3 %, 2 %. That is no news. What is shown then stands still until the reading is a whole step away from it; while something runs every figure is the true one.
class Rest {
public:
    void begin(bool calm) { calm_ = calm; }
    // in steps of `by`; it moves when it is `least` away
    double of(const std::string& what, double v, double by, double least);

private:
    bool calm_ = false;
    std::map<std::string, double> shown_;
};

struct MiniWords {
    MiniSays says;
    Act act = Act::None;                                      // of the key
    std::string with;
    std::wstring summary;                                     // all of it in a sentence, for screen readers
};
// Only what this form shows. `as_of`: there is no server, and the figures are the last ones that were known, from this time; 0: they are of now.
MiniWords mini_words(const Glance& g, const Figures& f, const Around& a, MiniForm form, Rest& rest, double as_of = 0);

}  // namespace bfuzed::studio
