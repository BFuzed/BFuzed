#pragma once
// Is this program a game? Its folder tells: every store leaves a mark there when it installs one. No list of a store is read, nothing is looked through, and nothing is asked on the internet.
#include <string>

namespace bfuzed::studio {
struct Verdict {
    enum class Is { Nothing, Perhaps, Game } is = Is::Nothing;                                        // Perhaps: installed by a store that does not say what it is
    std::string id;                                           // the folder of the game, else the program: what the user's decision is kept under
    std::string name;                                         // "Cyberpunk 2077": the store's word, else the program's own
};
Verdict judge(const std::wstring& program);                   // below a millisecond
std::string own_name(const std::wstring& program);            // what a file says of itself, else its name without the ending

}  // namespace bfuzed::studio
