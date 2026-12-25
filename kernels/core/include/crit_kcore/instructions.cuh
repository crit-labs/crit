// crit's kernel core: which instructions the code a device runs has (kernels/core/README.md, "instructions").
//
// A build holds code for several architectures and the driver loads the device's, so a kernel's host code cannot see
// arch.cuh's macros for it. The loaded code tells: the kernel below is never launched, and the size of its static
// shared memory, which the runtime reads from the code, names the macros it was compiled with. No launch and no wait,
// so the question may be asked at any time, inside a graph's capture too, where a kernel launched to write the answer
// is only recorded.
#pragma once
#include <cuda_runtime.h>

#include "crit_kcore/arch.cuh"
#include "crit_kcore/device.cuh"

namespace crit::kcore {

enum Instructions : int { kFp8Mma = 1, kBlockScaledMma = 2, kE2m1Conversion = 4 };   // a bit each

template <int Unit>
__global__ void instructions_kernel(int at, char* out) {
    constexpr int kHas = (CRIT_KCORE_HAS_FP8_MMA ? kFp8Mma : 0) | (CRIT_KCORE_HAS_BLOCK_SCALED_MMA ? kBlockScaledMma : 0) |
                         (CRIT_KCORE_HAS_E2M1_CVT ? kE2m1Conversion : 0);
    __shared__ volatile char size[Unit * (1 + kHas)];
    size[at + threadIdx.x] = 1;
    __syncthreads();
    *out = size[at];
}

// The Instructions of the code this build has for the current device (0 where it has none). Each file that includes it
// has its own: another library of the process may hold other code for the device, and the static of an inline function
// is one for the whole process.
[[maybe_unused]] static int instructions() {
    static PerDevice<int> found;
    return found.get([] {
        constexpr int kUnit = 1024;   // far above what a target may reserve beside it
        cudaFuncAttributes code{};
        if(cudaFuncGetAttributes(&code, instructions_kernel<kUnit>) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        const int units = code.sharedSizeBytes / kUnit;
        return units > 0 ? units - 1 : 0;
    });
}

}  // namespace crit::kcore
