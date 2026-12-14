// decode-gemv's gemv-cuda, a format a file (gemv_<format>.cu over gemv_cuda.cuh): out [M][N] = x [M][K] times the
// matrix, x BF16 (x_bf16) or FP16, out FP32 (out_fp32) or x's type. False where the build holds no instance for the
// call (a sweep build's row counts and types, a configuration whose warps do not divide).
#pragma once
#include <cuda_runtime.h>

#include "decode_gemv.h"

namespace crit::kernels::decode_gemv {

bool gemv_cuda_nvfp4(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                     int N, int K, cudaStream_t stream);
bool gemv_cuda_fp8(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                   int N, int K, cudaStream_t stream);
bool gemv_cuda_mxfp8(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                     int N, int K, cudaStream_t stream);
bool gemv_cuda_bf16(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                    int N, int K, cudaStream_t stream);
bool gemv_cuda_int4(bool x_bf16, bool out_fp32, int M, const void* x, int ldx, const Matrix& m, void* out, int ldo,
                    int N, int K, cudaStream_t stream);

}  // namespace crit::kernels::decode_gemv
