// crit_kcore/epilogue.cuh's Triton arithmetic at every value of BF16, for test_core_triton.py, which compares its bits
// with the Triton kernels' of python/crit_kcore/epilogue.py: writes to argv[1], as FP32, each activation of every value,
// then each one's step of a gated sum, acc + act(g) x with x and acc made from g's code (term_operands there).
#include "crit_kcore/epilogue.cuh"

#include <cstdio>
#include <vector>

namespace kt = crit::kcore::triton;

namespace {

constexpr int kValues = 1 << 16, kActs = 5;

__global__ void acts_kernel(float* out) {
    const int code = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = __int_as_float(code << 16);
    const float x = float(code % 1021) - 510.0f, acc = 0.37f * float(code % 509);
    for(int act = 0; act < kActs; ++act) {
        out[(size_t)act * kValues + code] = kt::activation(g, act);
        out[(size_t)(kActs + act) * kValues + code] = kt::stream_term(acc, g, x, act);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if(argc != 2) return 2;
    std::vector<float> host((size_t)2 * kActs * kValues);
    float* out = nullptr;
    if(cudaMalloc(&out, host.size() * sizeof(float)) != cudaSuccess) return 3;
    acts_kernel<<<kValues / 256, 256>>>(out);
    if(cudaMemcpy(host.data(), out, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
    FILE* file = fopen(argv[1], "wb");
    if(!file || fwrite(host.data(), sizeof(float), host.size(), file) != host.size()) return 5;
    return fclose(file);
}
