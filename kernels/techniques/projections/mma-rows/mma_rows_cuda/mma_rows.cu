// The activations' quantizers and the row tile's dispatch (mma_rows.h): the tile's kernels and launches are row_tile.cuh's,
// compiled an arithmetic and weight format a file (fp8_mma.cu, code_tile.cuh's, tile_formats.h's).
#include "mma_rows.h"
#include "code_mma.h"
#include "fp8_mma.h"
#include "tile_parts.cuh"
#include "tile_formats.h"
#include "crit_formats.h"

#include "crit_kcore/instructions.cuh"

namespace crit::kernels::mma_rows {
namespace {

// One CTA a row: its scale and its values under it (tile_parts.cuh's quantize_fp8), as E4M3 bytes (VALUES false) or as
// the BF16 values they stand for (true). Rows of a multiple of 8 values on 16-byte boundaries (aligned) go 8 values a
// load, others by value.
constexpr int kRowThreads = 512;

template <bool VALUES>
__global__ void __launch_bounds__(kRowThreads) fp8_rows_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int K,
                                                               void* __restrict__ q, int64_t ldq,
                                                               float* __restrict__ scale, bool aligned) {
  __shared__ float row_scale[1], inverse[1];
  if (threadIdx.x == 0) row_scale[0] = 0.f;
  __syncthreads();
  griddep_start();
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + (size_t)row * ldx;
  uint8_t* bytes = static_cast<uint8_t*>(q) + (size_t)row * ldq * (VALUES ? 2 : 1);
  if (aligned) {
    quantize_fp8(xr, ldx, 1, K, row_scale, inverse, [&](int, int i, const uint2& codes) {
      if constexpr (VALUES) reinterpret_cast<uint4*>(bytes)[i] = fp8_values(codes);
      else reinterpret_cast<uint2*>(bytes)[i] = codes;
    });
  } else {
    __shared__ float part[kRowThreads / 32];
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = nanmax(m, fabsf(__bfloat162float(xr[k])));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = nanmax(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
      float most = 0.f;
      for (int w = 0; w < (int)(blockDim.x >> 5); ++w) most = nanmax(most, part[w]);
      row_scale[0] = fp8_row_scale(most);
    }
    __syncthreads();
    const float s = row_scale[0], r = __frcp_rn(s);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
      const uint32_t codes = fp8_codes(__bfloat16_as_ushort(xr[k]), s, r);
      if constexpr (VALUES) reinterpret_cast<uint16_t*>(bytes)[k] = static_cast<uint16_t>(fp8_pair<false>(codes, 1.f));
      else bytes[k] = static_cast<uint8_t>(codes);
    }
  }
  if (threadIdx.x == 0) scale[row] = row_scale[0];
}

// One thread a 16-value block: its values in BF16 (the projection's pre-pass; e2m1(code) * the block's scale).
__global__ void __launch_bounds__(256) nvfp4_values_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int M,
                                                           int K, float g, float g_rcp,
                                                           __nv_bfloat16* __restrict__ values) {
  griddep_start();
  const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int blocks = K >> 4;
  if (id >= (int64_t)M * blocks) return;
  const int row = (int)(id / blocks), j = (int)(id - (int64_t)row * blocks);
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * ldx + 16 * j);
  uint32_t lo, hi;
  const float scale = e4m3(nvfp4_block(__ldg(src), __ldg(src + 1), g, g_rcp, lo, hi));
  uint4* dst = reinterpret_cast<uint4*>(values + (size_t)row * K + 16 * j);
  dst[0] = nvfp4_values(lo, scale);
  dst[1] = nvfp4_values(hi, scale);
}

// One thread a 16-value block of the padded [rows_padded][ceil(K / 64) * 4] block grid: its codes and its scale, or a
// zero scale in the padding.
__global__ void __launch_bounds__(256) nvfp4_codes_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int M,
                                                          int K, float g, float g_rcp, uint8_t* __restrict__ codes,
                                                          uint8_t* __restrict__ scales, int rows_padded,
                                                          int blocks_padded) {
  griddep_start();
  const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= (int64_t)rows_padded * blocks_padded) return;
  const int row = (int)(id / blocks_padded), j = (int)(id - (int64_t)row * blocks_padded);
  const size_t at = scale_offset(row, j, 0, blocks_padded >> 2);
  if (row >= M || j >= (K >> 4)) {
    scales[at] = 0;
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * ldx + 16 * j);
  uint32_t lo, hi;
  scales[at] = static_cast<uint8_t>(nvfp4_block(__ldg(src), __ldg(src + 1), g, g_rcp, lo, hi));
  *reinterpret_cast<uint2*>(codes + (size_t)row * (K >> 1) + 8 * j) = make_uint2(lo, hi);
}

// Each row by its own scale: one CTA a padded row, a thread a block and as many passes as the row has blocks past the
// CTA's threads. The row's largest |value| gives its input scale g = 6 * 448 / largest (the largest block scale E4M3
// has), and row_scale[row] = 1 / g, which the row's products are multiplied by. A row holding a NaN or an infinity
// gets a NaN one.
__global__ void __launch_bounds__(kRowThreads) nvfp4_rows_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx,
                                                                 int M, int K, uint8_t* __restrict__ codes,
                                                                 uint8_t* __restrict__ scales,
                                                                 float* __restrict__ row_scale, int blocks_padded) {
  __shared__ uint32_t part[kRowThreads / 32];
  griddep_start();
  const int row = blockIdx.x, blocks = K >> 4, warps = blockDim.x >> 5;
  if (row >= M) {
    for (int j = threadIdx.x; j < blocks_padded; j += blockDim.x) scales[scale_offset(row, j, 0, blocks_padded >> 2)] = 0;
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * ldx);
  uint32_t most = 0u;
  for (int j = threadIdx.x; j < blocks; j += blockDim.x)
    most = max(most, larger(__vmaxu2(larger2(__ldg(src + 2 * j)), larger2(__ldg(src + 2 * j + 1)))));
  most = __reduce_max_sync(0xffffffffu, most);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = most;
  __syncthreads();
  for (int w = 0; w < warps; ++w) most = max(most, part[w]);
  const bool finite = most < 0x7F80u;
  const float s = __uint_as_float(most << 16) * kRcp2688;
  const float g = finite ? __frcp_rn(s < 1e-30f ? 1e-30f : s) : 1.f, g_rcp = __frcp_rn(g);
  for (int j = threadIdx.x; j < blocks_padded; j += blockDim.x) {
    const size_t at = scale_offset(row, j, 0, blocks_padded >> 2);
    if (j >= blocks) {
      scales[at] = 0;
      continue;
    }
    uint32_t lo, hi;
    scales[at] = static_cast<uint8_t>(nvfp4_block(__ldg(src + 2 * j), __ldg(src + 2 * j + 1), g, g_rcp, lo, hi));
    *reinterpret_cast<uint2*>(codes + (size_t)row * (K >> 1) + 8 * j) = make_uint2(lo, hi);
  }
  if (threadIdx.x == 0) row_scale[row] = finite ? g_rcp : __int_as_float(0x7fc00000);
}

// Rows as pairs (kActNvfp4Pair, kActFp8Pair), one CTA a row: its two code rows one after the other, their block scales
// (NVFP4, in the blocked layout of 2 M rows) and its scale.
template <int WF>
__global__ void __launch_bounds__(kRowThreads) pair_rows_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int K,
                                                                uint8_t* __restrict__ codes,
                                                                uint8_t* __restrict__ blocks,
                                                                float* __restrict__ scale) {
  __shared__ float row_scale[1], inverse[1];
  if (threadIdx.x == 0) row_scale[0] = 0.f;
  __syncthreads();
  griddep_start();
  const int row = blockIdx.x, words = WF == kFp8 ? 2 : 1;   // of a chunk of 8 values
  uint32_t* const out = reinterpret_cast<uint32_t*>(codes) + (size_t)row * 2 * (K >> 3) * words;
  quantize_rows(x + (size_t)row * ldx, ldx, 1, K, row_scale, inverse, pair_row_scale<WF>,
                [&](int, int i, const uint4& v, float s, float r) {
                  const PairCodes<WF> pair = pair_codes<WF>(v, s, r);
                  if (i < 0) return;
#pragma unroll
                  for (int term = 0; term < 2; ++term) {
                    uint32_t* const at = out + (term * (K >> 3) + i) * words;
                    if constexpr (WF == kFp8) {
                      *reinterpret_cast<uint2*>(at) = make_uint2(pair.code[term][0], pair.code[term][1]);
                    } else {
                      *at = pair.code[term][0];
                      if (!(i & 1))
                        blocks[scale_offset(2 * row + term, i >> 1, 0, (K / 16 + 3) / 4)] =
                            static_cast<uint8_t>(pair.scale[term]);
                    }
                  }
                });
  if (threadIdx.x == 0) scale[row] = row_scale[0];
}

bool valid(const Problem& p) {
  return p.M >= 1 && p.M <= kMaxRows && p.K >= kStep && p.K % kStep == 0 && p.N >= 1 && p.splits >= 1 &&
         p.splits <= kMaxSplits && p.parts >= 1 && p.parts <= kMaxParts && p.N % p.parts == 0 &&
         (p.parts == 1 || p.N % (8 * p.parts) == 0);
}

// A call on the arithmetic of its activations, for the weight formats the build compiled (crit_formats.h).
cudaError_t dispatch(const Problem& p, cudaStream_t stream) {
#if CRIT_FORMAT_nvfp4
  if (p.weights == kNvfp4 && (p.acts == kActNvfp4Mma || p.acts == kActNvfp4Pair)) return decode_fp4_mma(p, stream);
  if (p.weights == kNvfp4 && (p.acts == kActBf16 || p.acts == kActNvfp4)) return decode_nvfp4(p, stream);
#endif
#if CRIT_FORMAT_fp8
  if (p.weights == kFp8 && p.acts == kActFp8Mma) return decode_fp8_mma(p, stream);
  if (p.weights == kFp8 && p.acts == kActFp8Pair) return decode_fp8_pair(p, stream);
  if (p.weights == kFp8 && (p.acts == kActBf16 || p.acts == kActFp8Rows)) return decode_fp8(p, stream);
#endif
#if CRIT_FORMAT_mxfp8
  if (p.weights == kMxfp8 && p.acts == kActBf16) return decode_mxfp8(p, stream);
#endif
#if CRIT_FORMAT_bf16
  if (p.weights == kBf16 && p.acts == kActBf16) return decode_bf16(p, stream);
#endif
#if CRIT_FORMAT_int4_zp
  if (p.weights == kInt4Zp && p.acts == kActBf16) return decode_int4_zp(p, stream);
#endif
  return cudaErrorInvalidValue;
}

}  // namespace

bool fp8_mma() { return (crit::kcore::instructions() & crit::kcore::kFp8Mma) != 0; }
bool fp4_mma() { return (crit::kcore::instructions() & crit::kcore::kBlockScaledMma) != 0; }
bool fp8_pair() { return fp8_mma() && fp4_mma(); }

cudaError_t prepass(Problem& p, cudaStream_t stream) {
  if (p.acts == kActBf16) return cudaSuccess;
  const bool fp8 = p.acts == kActFp8Rows || p.acts == kActFp8Mma;
  if (p.quantized) return fp8 && p.act_scale ? cudaSuccess : cudaErrorInvalidValue;
  if (!p.scratch) return cudaErrorInvalidValue;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(p.x);
  int64_t ldx = p.K;
  cudaError_t e;
  if (p.acts == kActNvfp4Mma) {
    std::uint8_t* blocks = p.scratch + ((size_t)p.M * p.K / 2 + 15) / 16 * 16;
    e = enqueue_quantize_nvfp4(x, p.ldx, p.M, p.K, p.input_scale, p.input_rcp, p.scratch, blocks, stream, false);
    p.act_blocks = blocks;
    ldx = p.K / 2;
  } else if (terms_of(p.acts) == 2) {
    const size_t row_bytes = (size_t)p.K * 2 / (p.acts == kActNvfp4Pair ? 2 : 1), codes = (p.M * row_bytes + 15) / 16 * 16;
    std::uint8_t* blocks = p.scratch + codes;
    float* scales = reinterpret_cast<float*>(p.scratch + scratch_bytes(p.M, p.K, p.acts) - (size_t)p.M * 4);
    e = launch_kernel(p.acts == kActNvfp4Pair ? pair_rows_kernel<kNvfp4> : pair_rows_kernel<kFp8>, dim3(p.M),
                      dim3(kRowThreads), stream, x, p.ldx, p.K, p.scratch, blocks, scales);
    p.act_blocks = p.acts == kActNvfp4Pair ? blocks : nullptr;
    p.act_scale = scales;
    ldx = (int64_t)row_bytes;
  } else if (fp8) {
    const size_t row_bytes = (size_t)p.K * (p.acts == kActFp8Rows ? 2 : 1);
    float* scales = reinterpret_cast<float*>(p.scratch + (p.M * row_bytes + 15) / 16 * 16);
    const auto kernel = p.acts == kActFp8Rows ? fp8_rows_kernel<true> : fp8_rows_kernel<false>;
    e = launch_kernel(kernel, dim3(p.M), dim3(kRowThreads), stream, x, p.ldx, p.K, static_cast<void*>(p.scratch),
                      (int64_t)p.K, scales, p.K % 8 == 0 && p.ldx % 8 == 0);
    p.act_scale = scales;
  } else {
    const int64_t threads = (int64_t)p.M * (p.K >> 4);
    e = launch_kernel(nvfp4_values_kernel, dim3((unsigned)((threads + 255) / 256)), dim3(256), stream, x, p.ldx, p.M,
                      p.K, p.input_scale, p.input_rcp, reinterpret_cast<__nv_bfloat16*>(p.scratch));
  }
  p.x = p.scratch;
  p.ldx = ldx;
  p.quantized = true;
  return e;
}

cudaError_t enqueue(const Problem& p, cudaStream_t stream) {
  return valid(p) ? dispatch(p, stream) : cudaErrorInvalidValue;
}

bool owns_rows(const Problem& p) {
  if (!valid(p)) return false;
#if CRIT_FORMAT_nvfp4
  if (p.weights == kNvfp4 && (p.acts == kActNvfp4Mma || p.acts == kActNvfp4Pair)) return owns_fp4_mma(p);
  if (p.weights == kNvfp4 && p.acts == kActNvfp4) return owns_nvfp4(p);
#endif
#if CRIT_FORMAT_fp8
  if (p.weights == kFp8 && p.acts == kActFp8Mma) return owns_fp8_mma(p);
  if (p.weights == kFp8 && p.acts == kActFp8Pair) return owns_fp8_pair(p);
  if (p.weights == kFp8 && p.acts == kActFp8Rows) return owns_fp8(p);
#endif
  return false;
}

cudaError_t enqueue_quantize_fp8_rows(const void* x, int64_t ldx, int M, int K, std::uint8_t* q, int64_t ldq,
                                      float* scale, cudaStream_t stream) {
  if (M < 1 || K < 1) return cudaErrorInvalidValue;
  const bool aligned = K % 8 == 0 && ldx % 8 == 0 && ldq % 8 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(q) % 8 == 0;
  return launch_kernel(fp8_rows_kernel<false>, dim3(M), dim3(kRowThreads), stream, static_cast<const __nv_bfloat16*>(x),
                       ldx, K, static_cast<void*>(q), ldq, scale, aligned);
}

cudaError_t enqueue_quantize_nvfp4(const void* x, int64_t ldx, int M, int K, float input_scale, float input_rcp,
                                   std::uint8_t* codes, std::uint8_t* blocked_scales, cudaStream_t stream,
                                   bool padded) {
  if (M < 1 || K < 16 || K % 16) return cudaErrorInvalidValue;
  const int rows_padded = padded ? (M + 127) / 128 * 128 : M, blocks_padded = (K / 16 + 3) / 4 * 4;
  const int64_t threads = (int64_t)rows_padded * blocks_padded;
  return launch_kernel(nvfp4_codes_kernel, dim3((unsigned)((threads + 255) / 256)), dim3(256), stream,
                       static_cast<const __nv_bfloat16*>(x), ldx, M, K, input_scale, input_rcp, codes, blocked_scales,
                       rows_padded, blocks_padded);
}

cudaError_t enqueue_quantize_nvfp4_rows(const void* x, int64_t ldx, int M, int K, std::uint8_t* codes,
                                        std::uint8_t* blocked_scales, float* row_scale, cudaStream_t stream) {
  if (M < 1 || K < 16 || K % 16) return cudaErrorInvalidValue;
  return launch_kernel(nvfp4_rows_kernel, dim3((M + 127) / 128 * 128), dim3(kRowThreads), stream,
                       static_cast<const __nv_bfloat16*>(x), ldx, M, K, codes, blocked_scales, row_scale,
                       (K / 16 + 3) / 4 * 4);
}

}  // namespace crit::kernels::mma_rows
