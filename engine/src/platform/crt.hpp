#pragma once
// MSVC C-runtime names the host code uses, for POSIX.
#ifndef _WIN32
#include <cstdio>
#include <cstdlib>
#include <sys/types.h>
#define _fseeki64(f, off, whence) fseeko((f), static_cast<off_t>(off), (whence))
#define _ftelli64(f) ftello((f))
typedef long long __int64;
inline int _putenv_s(const char* name, const char* value) { return ::setenv(name, value, 1); }
#endif
