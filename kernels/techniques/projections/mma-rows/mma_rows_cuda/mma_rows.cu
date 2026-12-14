// The activations' quantizers and the decode tile's dispatch (mma_rows.h): the tile's kernels and launch are
// decode_tile.cuh's, compiled a weight format and activations a file (tile_formats.h).
#include "mma_rows.h"
#include "fp4_mma.h"
#include "tile_parts.cuh"
#include "tile_formats.h"
#include "crit_formats.h"
#include "crit_tuning.h"

namespace crit::kernels::mma_rows {
namespace {

// One CTA a row: its scale (amax * fp32(1 / 448), at least 1e-12) and its values, as E4M3 bytes (VALUES false) or as
// BF16 values (true: the projection's pre-pass). Rows with K a multiple of 8 on 16-byte boundaries (aligned) read 8
// values a load and keep up to kHeld of them a thread between the maximum and the quantization; others go by value.
constexpr int kRowThreads = 512, kHeld = 4;

template <bool VALUES>
__global__ void __launch_bounds__(kRowThreads) fp8_rows_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int K,
                                                               void* __restrict__ q, int64_t ldq,
                                                               float* __restrict__ scale, bool aligned) {
  __shared__ float part[kRowThreads / 32];
  __shared__ float row_scale;
  wait_prior();
  launch_next();
  const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const __nv_bfloat16* xr = x + (size_t)row * ldx;
  float m = 0.f;
  uint4 held[kHeld];
  if (aligned) {
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      const int k = 8 * (threadIdx.x + i * kRowThreads);
      held[i] = k < K ? __ldg(reinterpret_cast<const uint4*>(xr + k)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t w[4] = {held[i].x, held[i].y, held[i].z, held[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) m = nanmax(nanmax(m, fabsf(bf16_lo(w[j]))), fabsf(bf16_hi(w[j])));
    }
    for (int k = 8 * (threadIdx.x + kHeld * kRowThreads); k < K; k += 8 * kRowThreads) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + k));
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) m = nanmax(nanmax(m, fabsf(bf16_lo(w[j]))), fabsf(bf16_hi(w[j])));
    }
  } else {
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = nanmax(m, fabsf(__bfloat162float(xr[k])));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) m = nanmax(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) part[warp] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) a = nanmax(a, part[w]);
    const float sc = a * kRcp448;
    row_scale = sc < 1e-12f ? 1e-12f : sc;
    scale[row] = row_scale;
  }
  __syncthreads();
  const float sc = row_scale;
  auto put8 = [&](int k, const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    if constexpr (VALUES) {
      uint32_t o[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) o[j] = bf16x2(fp8_value(bf16_lo(w[j]), sc), fp8_value(bf16_hi(w[j]), sc));
      *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(q) + (size_t)row * ldq + k) = make_uint4(o[0], o[1], o[2], o[3]);
    } else {
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t two = e4m3_bits(fp8_value(bf16_lo(w[j]), sc)) | (e4m3_bits(fp8_value(bf16_hi(w[j]), sc)) << 8);
        if (j < 2) lo |= two << (16 * j);
        else hi |= two << (16 * (j - 2));
      }
      *reinterpret_cast<uint2*>(static_cast<uint8_t*>(q) + (size_t)row * ldq + k) = make_uint2(lo, hi);
    }
  };
  if (aligned) {
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      const int k = 8 * (threadIdx.x + i * kRowThreads);
      if (k < K) put8(k, held[i]);
    }
    for (int k = 8 * (threadIdx.x + kHeld * kRowThreads); k < K; k += 8 * kRowThreads)
      put8(k, __ldg(reinterpret_cast<const uint4*>(xr + k)));
  } else {
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
      const float v = fp8_value(__bfloat162float(xr[k]), sc);
      if constexpr (VALUES) static_cast<__nv_bfloat16*>(q)[(size_t)row * ldq + k] = __float2bfloat16_rn(v);
      else static_cast<uint8_t*>(q)[(size_t)row * ldq + k] = static_cast<uint8_t>(e4m3_bits(v));
    }
  }
}

// One thread a 16-value block: its values in BF16 (the projection's pre-pass; e2m1(code) * the block's scale).
__global__ void __launch_bounds__(256) nvfp4_values_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int M,
                                                           int K, float g, float g_rcp,
                                                           __nv_bfloat16* __restrict__ values) {
  wait_prior();
  launch_next();
  const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int blocks = K >> 4;
  if (id >= (int64_t)M * blocks) return;
  const int row = (int)(id / blocks), j = (int)(id - (int64_t)row * blocks);
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * ldx + 16 * j);
  const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
  const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  uint32_t lo, hi;
  const float scale = e4m3(nvfp4_block(w, g, g_rcp, lo, hi));
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t byte = ((i < 4 ? lo : hi) >> (8 * (i & 3))) & 0xffu;
    out[i] = bf16x2(crit::kcore::e2m1_value(byte & 15u) * scale, crit::kcore::e2m1_value(byte >> 4) * scale);
  }
  uint4* dst = reinterpret_cast<uint4*>(values + (size_t)row * K + 16 * j);
  dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
  dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// One thread a 16-value block of the padded [ceil(M / 128) * 128][ceil(K / 64) * 4] block grid: its codes and its
// scale, or a zero scale in the padding.
__global__ void __launch_bounds__(256) nvfp4_codes_kernel(const __nv_bfloat16* __restrict__ x, int64_t ldx, int M,
                                                          int K, float g, float g_rcp, uint8_t* __restrict__ codes,
                                                          uint8_t* __restrict__ scales, int rows_padded,
                                                          int blocks_padded) {
  wait_prior();
  launch_next();
  const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= (int64_t)rows_padded * blocks_padded) return;
  const int row = (int)(id / blocks_padded), j = (int)(id - (int64_t)row * blocks_padded);
  const size_t at = scale_offset(row, j, 0, blocks_padded >> 2);
  if (row >= M || j >= (K >> 4)) {
    scales[at] = 0;
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * ldx + 16 * j);
  const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
  const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  uint32_t lo, hi;
  scales[at] = static_cast<uint8_t>(nvfp4_block(w, g, g_rcp, lo, hi));
  *reinterpret_cast<uint2*>(codes + (size_t)row * (K >> 1) + 8 * j) = make_uint2(lo, hi);
}


}  // namespace

int decode_ctas(int weights, int acts) {
  if (acts == kActNvfp4Mma) return weights == kNvfp4 ? fp4_ctas() : 0;
  switch (weights) {
#if CRIT_FORMAT_nvfp4
    case kNvfp4: return decode_ctas_nvfp4();
#endif
#if CRIT_FORMAT_fp8
    case kFp8: return decode_ctas_fp8();
#endif
#if CRIT_FORMAT_mxfp8
    case kMxfp8: return decode_ctas_mxfp8();
#endif
#if CRIT_FORMAT_bf16
    case kBf16: return decode_ctas_bf16();
#endif
#if CRIT_FORMAT_int4_zp
    case kInt4Zp: return decode_ctas_int4_zp();
#endif
    default: return 0;
  }
}

cudaError_t prepass(Problem& p, cudaStream_t stream) {
  if (p.acts == kActBf16) return cudaSuccess;
  if (p.quantized) return p.acts == kActFp8Rows && p.act_scale ? cudaSuccess : cudaErrorInvalidValue;
  if (!p.scratch) return cudaErrorInvalidValue;
  __nv_bfloat16* values = reinterpret_cast<__nv_bfloat16*>(p.scratch);
  float* scales = reinterpret_cast<float*>(p.scratch + ((size_t)p.M * p.K * 2 + 15) / 16 * 16);
  cudaError_t e;
  if (p.acts == kActFp8Rows) {
    e = launch_kernel(fp8_rows_kernel<true>, dim3(p.M), dim3(kRowThreads), stream,
                      static_cast<const __nv_bfloat16*>(p.x), p.ldx, p.K, static_cast<void*>(values), (int64_t)p.K,
                      scales, p.K % 8 == 0 && p.ldx % 8 == 0);
  } else {
    const int64_t threads = (int64_t)p.M * (p.K >> 4);
    e = launch_kernel(nvfp4_values_kernel, dim3((unsigned)((threads + 255) / 256)), dim3(256), stream,
                      static_cast<const __nv_bfloat16*>(p.x), p.ldx, p.M, p.K, p.input_scale, p.input_rcp, values);
  }
  if (e != cudaSuccess) return e;
  p.x = values;
  p.ldx = p.K;
  p.act_scale = scales;
  return cudaSuccess;
}

cudaError_t enqueue(const Problem& given, cudaStream_t stream) {
  Problem p = given;
  if (p.M < 1 || p.M > kMaxRows || p.K < kStep || p.K % kStep || p.N < 1 || p.warps < 1 || p.warps > kMaxWarps ||
      (p.groups != 1 && p.groups != 2) || p.splits < 1 || p.splits > kMaxSplits ||
      (p.splits > 1 && (!p.partial || !p.counters)))
    return cudaErrorInvalidValue;
  if (p.acts == kActNvfp4Mma) return enqueue_fp4(p, stream);   // fp4_mma.cu
  if (const cudaError_t e = prepass(p, stream); e != cudaSuccess) return e;
#if CRIT_FORMAT_nvfp4   // the weight formats the build compiled (crit_formats.h)
  if (p.weights == kNvfp4 && p.acts == kActBf16) return decode_nvfp4_bf16(p, stream);
#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the benches' call)
  if (p.weights == kNvfp4 && p.acts == kActNvfp4) return decode_nvfp4_nvfp4(p, stream);
#endif
#endif
#if CRIT_FORMAT_fp8
  if (p.weights == kFp8 && p.acts == kActBf16) return decode_fp8_bf16(p, stream);
#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the benches' call)
  if (p.weights == kFp8 && p.acts == kActFp8Rows) return decode_fp8_rows(p, stream);
#endif
#endif
#if CRIT_FORMAT_mxfp8
  if (p.weights == kMxfp8 && p.acts == kActBf16) return decode_mxfp8_bf16(p, stream);
#endif
#if CRIT_FORMAT_bf16
  if (p.weights == kBf16 && p.acts == kActBf16) return decode_bf16_bf16(p, stream);
#endif
#if CRIT_FORMAT_int4_zp
  if (p.weights == kInt4Zp && p.acts == kActBf16) return decode_int4_zp_bf16(p, stream);
#endif
  return cudaErrorInvalidValue;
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
                                   std::uint8_t* codes, std::uint8_t* blocked_scales, cudaStream_t stream) {
  if (M < 1 || K < 16 || K % 16) return cudaErrorInvalidValue;
  const int rows_padded = (M + 127) / 128 * 128, blocks_padded = (K / 16 + 3) / 4 * 4;
  const int64_t threads = (int64_t)rows_padded * blocks_padded;
  return launch_kernel(nvfp4_codes_kernel, dim3((unsigned)((threads + 255) / 256)), dim3(256), stream,
                       static_cast<const __nv_bfloat16*>(x), ldx, M, K, input_scale, input_rcp, codes, blocked_scales,
                       rows_padded, blocks_padded);
}

}  // namespace crit::kernels::mma_rows
