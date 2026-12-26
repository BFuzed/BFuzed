// Host-thread scheduling policy for the latency-critical engine threads (decode feeder, PLE issuer/reaper).
// --host-priority off|normal|high.  Never REALTIME. Windows only; no-ops elsewhere.
//   off    : nothing is touched (OS defaults).
//   normal : process power throttling (EcoQoS) disabled; critical threads ABOVE_NORMAL.
//   high   : as normal, critical threads HIGHEST (still the NORMAL priority class), and a process that was started in a
//            lower class (BELOW_NORMAL / IDLE by a launcher) is lifted to NORMAL so the thread levels mean something.
#pragma once
#include <atomic>
#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace bfuzed {
enum class HostPrio : int { Off = 0, Normal = 1, High = 2 };

inline std::atomic<int>& host_prio_state() { static std::atomic<int> v{static_cast<int>(HostPrio::Normal)}; return v; }
inline HostPrio host_prio() { return static_cast<HostPrio>(host_prio_state().load(std::memory_order_relaxed)); }
inline void set_host_prio(HostPrio p) { host_prio_state().store(static_cast<int>(p), std::memory_order_relaxed); }

// Once at startup (after flag parsing).
inline void host_prio_apply_process() {
#ifdef _WIN32
    const HostPrio p = host_prio();
    if (p == HostPrio::Off) return;
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0;   // 0 = throttling forced off
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof st);
    if (p == HostPrio::High) {
        const DWORD c = GetPriorityClass(GetCurrentProcess());
        if (c == BELOW_NORMAL_PRIORITY_CLASS || c == IDLE_PRIORITY_CLASS) SetPriorityClass(GetCurrentProcess(), NORMAL_PRIORITY_CLASS);
    }
#endif
}

// Calling thread. Returns the previous thread priority (THREAD_PRIORITY_ERROR_RETURN if untouched) for restore.
inline int host_prio_apply_thread() {
#ifdef _WIN32
    const HostPrio p = host_prio();
    if (p == HostPrio::Off) return THREAD_PRIORITY_ERROR_RETURN;
    const int old = GetThreadPriority(GetCurrentThread());
    SetThreadPriority(GetCurrentThread(), p == HostPrio::High ? THREAD_PRIORITY_HIGHEST : THREAD_PRIORITY_ABOVE_NORMAL);
    return old;
#else
    return 0x7fffffff;
#endif
}

}  // namespace bfuzed
