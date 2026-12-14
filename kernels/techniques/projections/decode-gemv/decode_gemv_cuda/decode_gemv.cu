// Decode GEMVs on CUDA cores (decode_gemv.h): the entry points, the INT4 repacking and the hardware probe. gemv-cuda's
// kernel is gemv_cuda.cuh, its instances a file a weight format (gemv_<format>.cu), which a build compiles for the
// formats its engine asked for (crit_formats.h; the Python calls take another format to a build of every one).
#include "decode_gemv.h"
#include "gemv_formats.h"
#include "crit_formats.h"

#include "crit_kcore/formats.cuh"

namespace crit::kernels::decode_gemv {
namespace {

__global__ void hardware_kernel(int* out) { *out = CRIT_KCORE_HAS_E2M1_CVT; }

// AWQ or GPTQ tensors into crit's INT4 rows (repack_int4): one thread a byte of codes (two inputs of a row), then one a
// group of a row for its zero point and scale.
__global__ void repack_codes_kernel(int kind, const uint32_t* __restrict__ qweight, const int* __restrict__ perm,
                                    uint8_t* __restrict__ codes, int N, int K) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * (K / 2)) return;
  const int n = int(i / (K / 2)), j = int(i % (K / 2));
  uint32_t pair = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int k = perm ? perm[2 * j + h] : 2 * j + h;
    const uint32_t code = kind == kRepackAwq
                              ? crit::kcore::awq_code(qweight[(size_t)k * (N / 8) + n / 8], n & 7)    // [K][N / 8]
                              : crit::kcore::nibble(qweight[(size_t)(k / 8) * N + n], k & 7);     // [K / 8][N]
    pair |= code << (4 * h);
  }
  codes[i] = uint8_t(pair);
}

__global__ void repack_groups_kernel(int kind, const uint32_t* __restrict__ qzeros, const uint16_t* __restrict__ scales,
                                     int zero_offset, uint8_t* __restrict__ zeros, uint16_t* __restrict__ scales_out,
                                     int N, int G) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * G) return;
  const int n = int(i / G), g = int(i % G);
  const uint32_t word = qzeros[(size_t)g * (N / 8) + n / 8];   // [G][N / 8], AWQ's order or in sequence
  zeros[i] = uint8_t(kind == kRepackAwq ? int(crit::kcore::awq_code(word, n & 7))
                                        : crit::kcore::gptq_zero(crit::kcore::nibble(word, n & 7), zero_offset));
  scales_out[i] = scales[(size_t)g * N + n];   // [G][N] -> [N][G]
}

}  // namespace

cudaError_t enqueue_gemv_weights(int weights, const Matrix& m, const void* x, int ldx, bool x_bf16, void* out, int ldo,
                                 bool out_fp32, int M, int N, int K, cudaStream_t stream) {
  if (M < 1 || M > kMaxRows || N < 1 || K < 8) return cudaErrorInvalidValue;
  bool ok = false;
  switch (weights) {
    case kNvfp4:
      if (K % 32 || !m.scales || !m.row_scale) return cudaErrorInvalidValue;
#if CRIT_FORMAT_nvfp4
      ok = gemv_cuda_nvfp4(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
#endif
      break;
    case kFp8:
      if (K % 16 || !m.row_scale) return cudaErrorInvalidValue;
#if CRIT_FORMAT_fp8
      ok = gemv_cuda_fp8(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
#endif
      break;
    case kMxfp8:
      if (K % 32 || !m.scales) return cudaErrorInvalidValue;
#if CRIT_FORMAT_mxfp8
      ok = gemv_cuda_mxfp8(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
#endif
      break;
    case kBf16:
      if (K % 8) return cudaErrorInvalidValue;
#if CRIT_FORMAT_bf16
      ok = gemv_cuda_bf16(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
#endif
      break;
    case kInt4Zp:
      if (m.group < 32 || m.group % 32 || K % m.group || !m.scales || !m.zeros) return cudaErrorInvalidValue;
#if CRIT_FORMAT_int4_zp
      ok = gemv_cuda_int4(x_bf16, out_fp32, M, x, ldx, m, out, ldo, N, K, stream);
#endif
      break;
    default: return cudaErrorInvalidValue;
  }
  return ok ? cudaGetLastError() : cudaErrorInvalidValue;
}

cudaError_t enqueue_gemv(const void* x, int ldx, bool x_bf16, const std::uint8_t* codes, const std::uint8_t* scales,
                         bool blocked, const float* inverse, void* out, int ldo, bool out_fp32, int M, int N, int K,
                         cudaStream_t stream) {
  if (K < 32 || K % 32) return cudaErrorInvalidValue;
  Matrix m;
  m.codes = codes;
  m.scales = scales;
  m.row_scale = inverse;
  m.ct = blocked ? ((K >> 4) + 3) / 4 : 0;
  return enqueue_gemv_weights(kNvfp4, m, x, ldx, x_bf16, out, ldo, out_fp32, M, N, K, stream);
}

cudaError_t enqueue_gemv_bf16(const void* x, int ldx, const void* w, void* out, int ldo, bool out_fp32, int M, int N,
                              int K, cudaStream_t stream) {
  Matrix m;
  m.codes = static_cast<const std::uint8_t*>(w);
  return enqueue_gemv_weights(kBf16, m, x, ldx, true, out, ldo, out_fp32, M, N, K, stream);
}

cudaError_t enqueue_gemv_fp8(const void* x, int ldx, bool x_bf16, const std::uint8_t* codes, const float* row_scale,
                             const std::uint8_t* mx_scale, void* out, int ldo, bool out_fp32, int M, int N, int K,
                             cudaStream_t stream) {
  if (K < 16 || K % 16 || (mx_scale && K % 32) || (!row_scale == !mx_scale)) return cudaErrorInvalidValue;
  Matrix m;
  m.codes = codes;
  m.row_scale = row_scale;
  m.scales = mx_scale;
  return enqueue_gemv_weights(mx_scale ? kMxfp8 : kFp8, m, x, ldx, x_bf16, out, ldo, out_fp32, M, N, K, stream);
}

cudaError_t enqueue_repack_int4(int kind, const std::uint32_t* qweight, const std::uint32_t* qzeros,
                                const std::uint16_t* scales, const int* perm, int zero_offset, int N, int K, int group,
                                std::uint8_t* codes, std::uint8_t* zeros, std::uint16_t* scales_out,
                                cudaStream_t stream) {
  if ((kind != kRepackAwq && kind != kRepackGptq) || N < 8 || N % 8 || K < group || group < 8 || K % group || K % 8)
    return cudaErrorInvalidValue;
  const long long bytes = (long long)N * (K / 2), groups = (long long)N * (K / group);
  repack_codes_kernel<<<unsigned((bytes + 255) / 256), 256, 0, stream>>>(kind, qweight, perm, codes, N, K);
  repack_groups_kernel<<<unsigned((groups + 255) / 256), 256, 0, stream>>>(kind, qzeros, scales, zero_offset, zeros,
                                                                           scales_out, N, K / group);
  return cudaGetLastError();
}

int hardware_decode() {
  int* found = nullptr;
  int value = -1;
  if (cudaMalloc(&found, sizeof(int)) != cudaSuccess) return -1;
  hardware_kernel<<<1, 1>>>(found);
  if (cudaMemcpy(&value, found, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) value = -1;
  cudaFree(found);
  return value;
}

}  // namespace crit::kernels::decode_gemv
