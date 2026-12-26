#pragma once
// Start with Windows: one entry of the user's (HKCU, Run), written only when he asks for it. What he turns off in the task manager stays off: that switch lies beside the entry and is never written here.
#include <string>

namespace bfuzed::studio {
struct Startup {
    enum class Is { Off, On, Blocked, Other } is = Is::Off;   // Blocked: turned off in Windows; Other: a copy of this program in another folder has it
    std::string other;                                        // where that one lies
};
Startup startup_now();
bool set_startup(bool on);                                    // false: the entry cannot be written
// This folder has moved since: the entry leads to a place where nothing is any more. True: it leads here again.
bool mend_startup();
void open_startup_settings();                                 // of Windows

// "Remove BFuzed": takes away everything that Windows keeps of this program in the user's part of the registry: this entry and its switch, the name for notifications and the choices about them, the icon's place.
// It is also what `BFuzed Studio.exe --forget` does.
void forget_all();

}  // namespace bfuzed::studio
