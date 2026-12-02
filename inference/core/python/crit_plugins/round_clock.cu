// Core's round clock (crit_plugins.rounds.RoundClock): one thread stores the device's global timer (ns) at
// stamps[index] and, at index 1, the round's span in ms since stamps[0] into ms[0], on the current stream, so a
// captured round times itself on every replay with no host in between.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

namespace {
__global__ void stamp_kernel(int64_t* stamps, double* ms, int index) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    stamps[index] = static_cast<int64_t>(now);
    if(index == 1) ms[0] = static_cast<double>(stamps[1] - stamps[0]) / 1e6;
}

void stamp(torch::Tensor stamps, torch::Tensor ms, int64_t index) {
    TORCH_CHECK(stamps.is_cuda() && stamps.scalar_type() == torch::kInt64 && stamps.numel() >= 2,
                "stamps: two int64 on the device");
    TORCH_CHECK(ms.is_cuda() && ms.scalar_type() == torch::kFloat64 && ms.numel() >= 1, "ms: one float64 on the device");
    const c10::cuda::CUDAGuard guard(stamps.device());
    stamp_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(stamps.data_ptr<int64_t>(), ms.data_ptr<double>(),
                                                                 static_cast<int>(index));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stamp", &stamp, "the global timer into stamps[index]; at 1, the span in ms into ms[0]");
}
