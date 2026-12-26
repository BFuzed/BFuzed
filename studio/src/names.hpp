#pragma once
// What this program is called, in the places where Windows wants a name. The version comes from product.hpp.
namespace bfuzed::studio {
inline constexpr const wchar_t* kProgramName = L"BFuzed Studio";
inline constexpr const wchar_t* kAppId = L"BFuzed.Studio";                                            // for the taskbar and for notifications
inline constexpr const wchar_t* kHostClass = L"BFuzed.Studio";                                        // a window that is never shown: a second start looks for it
inline constexpr const wchar_t* kFileName = L"BFuzed Studio.exe";

}  // namespace bfuzed::studio
