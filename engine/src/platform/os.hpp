#pragma once
// The operating-system header of the host code: <windows.h> on Windows, the POSIX implementation of the Win32 subset the engine uses elsewhere.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include "platform/win32_shim.hpp"
#endif
