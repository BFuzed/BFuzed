#pragma once
// Programs of ours that are started without a console, and hear and speak through handles.
#include <string>
#include <vector>

#include "win.hpp"

namespace bfuzed::studio {
// It gets these three handles (which must be such that can be handed on) and nothing else that this program holds. Nothing: Windows did not let it start, and `error` says why.
Handle start_hidden(const std::wstring& program, const std::vector<std::wstring>& words, HANDLE in, HANDLE out, HANDLE err, DWORD& pid, DWORD& error);
std::string text_of_error(DWORD error);                       // as Windows says it

}  // namespace bfuzed::studio
