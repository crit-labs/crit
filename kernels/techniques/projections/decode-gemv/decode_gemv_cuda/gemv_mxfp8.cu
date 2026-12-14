// decode-gemv's gemv-cuda for MXFP8 weights (gemv_cuda.cuh), compiled beside the other formats.
#include "gemv_cuda.cuh"

namespace crit::kernels::decode_gemv {

bool gemv_cuda_mxfp8(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                     int N, int K, cudaStream_t stream) {
  return by_types<kMxfp8>(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
}

}  // namespace crit::kernels::decode_gemv
