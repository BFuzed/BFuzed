#pragma once
// The Win32 subset the engine's host code calls, implemented on POSIX (Linux). Windows builds never include this header: the host files
// write `#ifdef _WIN32 / #include <windows.h> / #else / #include "platform/win32_shim.hpp" / #endif`, so the Windows code paths stay exactly as
// they are and the POSIX behaviour lives in one place (win32_shim.cpp).
//
// Same names, same meaning, only what the engine uses:
//   files      CreateFileA/W (FILE_FLAG_NO_BUFFERING = O_DIRECT, buffered fallback where the file system refuses it), ReadFile / WriteFile (sequential, or at
//              the OVERLAPPED offset), SetFilePointerEx, GetFileSizeEx, FlushFileBuffers, DeleteFileA/W, MoveFileExA, CloseHandle, GetLastError (errno)
//   mappings   CreateFileMappingA / MapViewOfFile / UnmapViewOfFile (mmap)
//   memory     VirtualAlloc / VirtualFree (anonymous mmap: page aligned, so valid for O_DIRECT)
//   time       QueryPerformanceCounter / Frequency (CLOCK_MONOTONIC, 1 GHz), Sleep, SwitchToThread
//   threads    SetThreadPriority / GetThreadPriority (nice values of the calling thread, best effort), SetThreadAffinityMask
//   process    GetModuleFileNameA (/proc/self/exe), GetCurrentProcessId, GetTempPathA
// HANDLEs are small integers (fd + 1) for files and heap pointers for mappings; INVALID_HANDLE_VALUE is -1, as on Windows.
#ifdef _WIN32
#error "platform/win32_shim.hpp is for POSIX only"
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

using BOOL = int;
using DWORD = uint32_t;
using ULONG = uint32_t;
using LONGLONG = int64_t;
using ULONGLONG = uint64_t;
using ULONG_PTR = uintptr_t;
using SIZE_T = size_t;
using HANDLE = void*;
using LPVOID = void*;

#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif
#ifndef WINAPI
#define WINAPI
#endif
#ifndef MAX_PATH
#define MAX_PATH 4096
#endif

#define INVALID_HANDLE_VALUE (reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)))
#define INVALID_FILE_ATTRIBUTES (static_cast<DWORD>(-1))

union LARGE_INTEGER {
    struct { uint32_t LowPart; int32_t HighPart; } u;
    int64_t QuadPart;
};

struct OVERLAPPED {   // only the offset is used (a positioned read / write)
    DWORD Offset = 0;
    DWORD OffsetHigh = 0;
};

// CreateFile access / share / disposition / flags (values as in the Windows headers)
constexpr DWORD GENERIC_READ = 0x80000000u;
constexpr DWORD GENERIC_WRITE = 0x40000000u;
constexpr DWORD FILE_SHARE_READ = 1;
constexpr DWORD FILE_SHARE_WRITE = 2;
constexpr DWORD CREATE_NEW = 1;
constexpr DWORD CREATE_ALWAYS = 2;
constexpr DWORD OPEN_EXISTING = 3;
constexpr DWORD OPEN_ALWAYS = 4;
constexpr DWORD FILE_ATTRIBUTE_NORMAL = 0x80;
constexpr DWORD FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000;
constexpr DWORD FILE_FLAG_RANDOM_ACCESS = 0x10000000;
constexpr DWORD FILE_FLAG_NO_BUFFERING = 0x20000000;
constexpr DWORD FILE_FLAG_OVERLAPPED = 0x40000000;
constexpr DWORD FILE_BEGIN = 0, FILE_CURRENT = 1, FILE_END = 2;
constexpr DWORD MOVEFILE_REPLACE_EXISTING = 1;

constexpr DWORD MEM_COMMIT = 0x1000, MEM_RESERVE = 0x2000, MEM_RELEASE = 0x8000;
constexpr DWORD PAGE_READONLY = 0x02, PAGE_READWRITE = 0x04;
constexpr DWORD FILE_MAP_READ = 4;

constexpr int THREAD_PRIORITY_IDLE = -15;
constexpr int THREAD_PRIORITY_LOWEST = -2;
constexpr int THREAD_PRIORITY_BELOW_NORMAL = -1;
constexpr int THREAD_PRIORITY_NORMAL = 0;
constexpr int THREAD_PRIORITY_ABOVE_NORMAL = 1;
constexpr int THREAD_PRIORITY_HIGHEST = 2;
constexpr int THREAD_PRIORITY_ERROR_RETURN = 0x7fffffff;
constexpr int THREAD_MODE_BACKGROUND_BEGIN = 0x00010000;
constexpr int THREAD_MODE_BACKGROUND_END = 0x00020000;

HANDLE CreateFileA(const char* path, DWORD access, DWORD share, void* security, DWORD disposition, DWORD flags, HANDLE templ);
BOOL ReadFile(HANDLE h, void* dst, DWORD n, DWORD* got, OVERLAPPED* ov);
int file_descriptor(HANDLE h);   // of an open file, -1 for anything else
BOOL WriteFile(HANDLE h, const void* src, DWORD n, DWORD* done, OVERLAPPED* ov);
BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER dist, LARGE_INTEGER* now, DWORD method);
BOOL SetEndOfFile(HANDLE h);   // the file ends where its pointer is
BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* size);
BOOL FlushFileBuffers(HANDLE h);
BOOL DeleteFileA(const char* path);
BOOL MoveFileExA(const char* from, const char* to, DWORD flags);
BOOL CloseHandle(HANDLE h);
DWORD GetLastError();
void SetLastError(DWORD e);

HANDLE CreateFileMappingA(HANDLE file, void* security, DWORD protect, DWORD size_hi, DWORD size_lo, const char* name);
void* MapViewOfFile(HANDLE mapping, DWORD access, DWORD off_hi, DWORD off_lo, size_t bytes);
BOOL UnmapViewOfFile(const void* base);

void* VirtualAlloc(void* where, size_t bytes, DWORD type, DWORD protect);
BOOL VirtualFree(void* p, size_t bytes, DWORD type);

void Sleep(DWORD ms);
BOOL SwitchToThread();
inline void MemoryBarrier() { std::atomic_thread_fence(std::memory_order_seq_cst); }

HANDLE GetCurrentThread();
HANDLE GetCurrentProcess();
int GetThreadPriority(HANDLE thread);
BOOL SetThreadPriority(HANDLE thread, int level);
ULONG_PTR SetThreadAffinityMask(HANDLE thread, ULONG_PTR mask);   // returns the previous mask, 0 on failure

DWORD GetModuleFileNameA(void* module, char* buf, DWORD size);
DWORD GetCurrentProcessId();
DWORD GetTempPathA(DWORD size, char* buf);

#define __popcnt(x) static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(x)))
