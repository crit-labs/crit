// Core's round clock as a torch module (round_clock.cu's launch): host code alone, built by the host compiler.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

cudaError_t crit_round_clock_stamp(int64_t* stamps, double* ms, int index, cudaStream_t stream);

namespace {
void stamp(torch::Tensor stamps, torch::Tensor ms, int64_t index) {
    TORCH_CHECK(stamps.is_cuda() && stamps.scalar_type() == torch::kInt64 && stamps.numel() >= 2,
                "stamps: two int64 on the device");
    TORCH_CHECK(ms.is_cuda() && ms.scalar_type() == torch::kFloat64 && ms.numel() >= 1, "ms: one float64 on the device");
    const c10::cuda::CUDAGuard guard(stamps.device());
    C10_CUDA_CHECK(crit_round_clock_stamp(stamps.data_ptr<int64_t>(), ms.data_ptr<double>(), static_cast<int>(index),
                                          at::cuda::getCurrentCUDAStream()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stamp", &stamp, "the global timer into stamps[index]; at 1, the span in ms into ms[0]");
}
