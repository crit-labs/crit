#pragma once
#include <chrono>
#include <ctime>

// The clock Core times requests, steps and rounds with: crit_core.clock's and crit Eval's. Linux steers CLOCK_MONOTONIC
// (std::chrono::steady_clock) towards the time of day it is told, and under WSL2 that ran it 3 to 6 % fast;
// CLOCK_MONOTONIC_RAW is the same counter without the steering. A system without one keeps steady_clock.
// Waits stay on steady_clock, which the system's own waits count in.
namespace crit::core::detail {
struct Clock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<Clock>;
    static constexpr bool is_steady = true;
    static time_point now() noexcept {
#ifdef CLOCK_MONOTONIC_RAW
        std::timespec at{};
        if(::clock_gettime(CLOCK_MONOTONIC_RAW, &at) == 0)
            return time_point(std::chrono::seconds(at.tv_sec) + std::chrono::nanoseconds(at.tv_nsec));
#endif
        return time_point(std::chrono::duration_cast<duration>(std::chrono::steady_clock::now().time_since_epoch()));
    }
};
}
