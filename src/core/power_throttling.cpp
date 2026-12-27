#include "core/power_throttling.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

#include <cstdio>

namespace infernix {

#if defined(_WIN32)
namespace {
std::optional<unsigned long> set_process_power_throttling(bool eco) noexcept {
    PROCESS_POWER_THROTTLING_STATE state{};
    state.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask   = eco ? PROCESS_POWER_THROTTLING_EXECUTION_SPEED : 0;
    if (!SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state))) {
        return GetLastError();
    }
    return std::nullopt;
}
} // namespace

void ProcessEfficiencyMode::enter() noexcept {
    if (!eco_) {
        if (const auto error = set_process_power_throttling(true)) {
            std::fprintf(stderr, "Windows refused idle EcoQoS (%lu)\n", *error);
        } else {
            eco_ = true;
        }
    }
    if (previous_priority_) { return; }
    const auto process = GetCurrentProcess();
    const DWORD priority = GetPriorityClass(process);
    // Real-time priority can require a privilege we may not have on restore.
    if (priority == IDLE_PRIORITY_CLASS || priority == REALTIME_PRIORITY_CLASS) { return; }
    if (!priority || !SetPriorityClass(process, IDLE_PRIORITY_CLASS)) {
        std::fprintf(stderr, "Windows refused idle CPU priority (%lu)\n", GetLastError());
        return;
    }
    previous_priority_ = priority;
}

void ProcessEfficiencyMode::restore() noexcept {
    if (previous_priority_) {
        if (SetPriorityClass(GetCurrentProcess(), previous_priority_)) {
            previous_priority_ = 0;
        } else {
            std::fprintf(stderr, "Windows failed to restore CPU priority (%lu)\n", GetLastError());
        }
    }
    if (eco_) {
        if (const auto error = set_process_power_throttling(false)) {
            std::fprintf(stderr, "Windows refused the execution speed exemption (%lu)\n", *error);
        } else {
            eco_ = false;
        }
    }
}
#endif

std::optional<unsigned long> exempt_process_from_power_throttling() noexcept {
#if defined(_WIN32)
    static const auto refused = set_process_power_throttling(false);
    return refused;
#else
    return std::nullopt;
#endif
}

} // namespace infernix
