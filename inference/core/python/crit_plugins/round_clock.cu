// Core's round clock (crit_plugins.rounds.RoundClock): one thread stores the device's global timer (ns) at
// stamps[index] and, at index 1, the round's span in ms since stamps[0] into ms[0], on the current stream, so a
// captured round times itself on every replay with no host in between. round_clock_module.cpp is its torch module.
#include <cuda_runtime.h>

#include <cstdint>

namespace {
__global__ void stamp_kernel(int64_t* stamps, double* ms, int index) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    stamps[index] = static_cast<int64_t>(now);
    if(index == 1) ms[0] = static_cast<double>(stamps[1] - stamps[0]) / 1e6;
}
}  // namespace

cudaError_t crit_round_clock_stamp(int64_t* stamps, double* ms, int index, cudaStream_t stream) {
    stamp_kernel<<<1, 1, 0, stream>>>(stamps, ms, index);
    return cudaGetLastError();
}
