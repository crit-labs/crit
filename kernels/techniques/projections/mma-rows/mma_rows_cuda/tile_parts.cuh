// The device parts mma-rows' tiles share (row_tile.cuh's decode rows, prompt_tile.cuh's and code_prompt.cuh's prompts):
// the value decoders, a step's weights in registers (Row), the activations' B fragments, the MMA, programmatic
// dependent launch, the activations' quantizers and a finished sum's scales. One definition, so the tiles feed every
// MMA the same operands and finish every sum with the same instructions.
//
// The decoders, the block-scale layout, the MMA, cp.async, programmatic dependent launch and the NaN-propagating
// maximum are the kernel core's (kernels/core: crit_kcore/formats.cuh, mma.cuh, load.cuh, reduce.cuh), the same
// instructions as this file held before the core existed, so every output keeps its bits.
#pragma once
#include "mma_rows.h"

#include "crit_kcore/epilogue.cuh"
#include "crit_kcore/formats.cuh"
#include "crit_kcore/load.cuh"
#include "crit_kcore/mma.cuh"
#include "crit_kcore/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace crit::kernels::mma_rows {
namespace {

// fp32(1 / 448) and fp32(1 / 6): the quantizers multiply by them, as a division by a constant is done in torch.
constexpr float kRcp448 = 1.0f / 448.0f;
constexpr float kRcp6 = 1.0f / 6.0f;

using crit::kcore::bf16_hi;
using crit::kcore::bf16_lo;
using crit::kcore::ldg16;
using crit::kcore::ldg16_once;
using crit::kcore::scale_offset;
using crit::kcore::word_of;
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) { return crit::kcore::pack_bf16x2(lo, hi); }

using crit::kcore::nanmax;   // the larger of two values, NaN if either is (as torch's amax)

__device__ __forceinline__ float e4m3(uint32_t bits) { return crit::kcore::e4m3_cvt(bits); }
__device__ __forceinline__ uint32_t e4m3_bits(float v) { return crit::kcore::e4m3_encode_satfinite(v); }

// Two E4M3 codes (the low 16 bits, low byte first) as a BF16 pair, times `scale` (a power of two for MXFP8).
template <bool SCALED>
__device__ __forceinline__ uint32_t fp8_pair(uint32_t two, float scale) {
  const float2 f = __half22float2(crit::kcore::e4m3x2_to_half2(two));
  return SCALED ? bf16x2(f.x * scale, f.y * scale) : bf16x2(f.x, f.y);
}

// The formats with an FP32 scale a matrix row, applied after the sum.
template <int WF>
constexpr bool kRowScaled = WF == kNvfp4 || WF == kFp8;

// One matrix row's kLaneBytes contiguous bytes a lane reads a step (the four lanes of a quad read 4 x kLaneBytes of the
// row in a run), in SUBS sub-steps of 32 values: the step from `base` covers [base, base + 128 SUBS), the lane of quad
// position tig its 32 SUBS values from base + 32 SUBS tig, sub-step q the 32 from there + 32 q. pairs(q, out)
// gives sub-step q's 32 values as 16 BF16 pairs: MMA s takes pairs 2 s (values 4 s, + 1) and 2 s + 1 (4 s + 2, + 3). A sub-step past K
// loads nothing and multiplies as zeros (K is a multiple of 32).
template <int WF>
struct Row;

// 16 bytes of a matrix; ONCE: no other CTA of the call reads them, and they may leave the caches first.
template <bool ONCE>
__device__ __forceinline__ uint4 weights16(const void* at, bool inside) {
  if constexpr (ONCE) return ldg16_once(at, inside);
  else return ldg16(at, inside);
}

template <>
struct Row<kNvfp4> {
  static constexpr int SUBS = kLaneBytes / 16;
  uint4 c[SUBS];
  uint32_t sc[SUBS];   // each sub-step's two E4M3 block scales
  template <bool ONCE>
  __device__ __forceinline__ void load(const Problem& p, int n, int base, int tig) {
    const uint8_t* row = p.w + (size_t)n * (p.K >> 1);
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int k = base + 32 * (SUBS * tig + q);
      const bool inside = k < p.K;
      c[q] = weights16<ONCE>(row + (k >> 1), inside);
      sc[q] = inside ? __ldg(reinterpret_cast<const uint16_t*>(p.scales + scale_offset(n, k >> 4, p.K >> 4, p.ct)))
                     : 0u;
    }
  }
  // Word w (0..3) of sub-step q: its 8 values as BF16 pairs 4w .. 4w + 3 of the sub-step (MMAs 2w and 2w + 1).
  __device__ __forceinline__ void quad(int q, int w, uint32_t* out) const {
    const float s = e4m3(sc[q] >> (8 * (w >> 1)));
    const __half2 h = __float2half2_rn(s);
    crit::kcore::e2m1x8_to_bf16x2_scaled(word_of(c[q], w), s, *reinterpret_cast<const uint32_t*>(&h), out);
  }
  // Sub-step q's 32 values as 16 BF16 pairs (pair i: values 2i, 2i + 1).
  __device__ __forceinline__ void pairs(int q, uint32_t (&out)[16]) const {
    const float s0 = e4m3(sc[q]), s1 = e4m3(sc[q] >> 8);
    const __half2 h0 = __float2half2_rn(s0), h1 = __float2half2_rn(s1);
    crit::kcore::e2m1x8_to_bf16x2_scaled(c[q].x, s0, *reinterpret_cast<const uint32_t*>(&h0), out);
    crit::kcore::e2m1x8_to_bf16x2_scaled(c[q].y, s0, *reinterpret_cast<const uint32_t*>(&h0), out + 4);
    crit::kcore::e2m1x8_to_bf16x2_scaled(c[q].z, s1, *reinterpret_cast<const uint32_t*>(&h1), out + 8);
    crit::kcore::e2m1x8_to_bf16x2_scaled(c[q].w, s1, *reinterpret_cast<const uint32_t*>(&h1), out + 12);
  }
};

template <>
struct Row<kFp8> {
  static constexpr int SUBS = kLaneBytes / 32;
  uint4 c[2 * SUBS];
  template <bool ONCE>
  __device__ __forceinline__ void load(const Problem& p, int n, int base, int tig) {
    const uint8_t* row = p.w + (size_t)n * p.K;
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int k = base + 32 * (SUBS * tig + q);
      c[2 * q] = weights16<ONCE>(row + k, k < p.K);
      c[2 * q + 1] = weights16<ONCE>(row + k + 16, k < p.K);
    }
  }
  __device__ __forceinline__ void quad(int q, int w, uint32_t* out) const {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = 2 * w + j;
      const uint32_t v = word_of(c[2 * q + (i >> 2)], i & 3);
      out[2 * j] = fp8_pair<false>(v, 1.f);
      out[2 * j + 1] = fp8_pair<false>(v >> 16, 1.f);
    }
  }
  __device__ __forceinline__ void pairs(int q, uint32_t (&out)[16]) const {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t w = word_of(c[2 * q + (i >> 2)], i & 3);
      out[2 * i] = fp8_pair<false>(w, 1.f);
      out[2 * i + 1] = fp8_pair<false>(w >> 16, 1.f);
    }
  }
};

template <>
struct Row<kMxfp8> {
  static constexpr int SUBS = kLaneBytes / 32;
  uint4 c[2 * SUBS];
  uint32_t mx[SUBS];   // each sub-step's E8M0 exponent
  template <bool ONCE>
  __device__ __forceinline__ void load(const Problem& p, int n, int base, int tig) {
    const uint8_t* row = p.w + (size_t)n * p.K;
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int k = base + 32 * (SUBS * tig + q);
      c[2 * q] = weights16<ONCE>(row + k, k < p.K);
      c[2 * q + 1] = weights16<ONCE>(row + k + 16, k < p.K);
      mx[q] = k < p.K ? __ldg(p.scales + (size_t)n * (p.K >> 5) + (k >> 5)) : 127u;
    }
  }
  __device__ __forceinline__ void quad(int q, int w, uint32_t* out) const {
    const float scale = crit::kcore::e8m0_value(mx[q]);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = 2 * w + j;
      const uint32_t v = word_of(c[2 * q + (i >> 2)], i & 3);
      out[2 * j] = fp8_pair<true>(v, scale);
      out[2 * j + 1] = fp8_pair<true>(v >> 16, scale);
    }
  }
  __device__ __forceinline__ void pairs(int q, uint32_t (&out)[16]) const {
    const float scale = crit::kcore::e8m0_value(mx[q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t w = word_of(c[2 * q + (i >> 2)], i & 3);
      out[2 * i] = fp8_pair<true>(w, scale);
      out[2 * i + 1] = fp8_pair<true>(w >> 16, scale);
    }
  }
};

template <>
struct Row<kBf16> {
  static constexpr int SUBS = kLaneBytes / 64;
  uint4 c[4 * SUBS];
  template <bool ONCE>
  __device__ __forceinline__ void load(const Problem& p, int n, int base, int tig) {
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int k = base + 32 * (SUBS * tig + q);
      const uint8_t* at = p.w + ((size_t)n * p.K + k) * 2;
#pragma unroll
      for (int i = 0; i < 4; ++i) c[4 * q + i] = weights16<ONCE>(at + 16 * i, k < p.K);
    }
  }
  __device__ __forceinline__ void quad(int q, int w, uint32_t* out) const {
    out[0] = c[4 * q + w].x;
    out[1] = c[4 * q + w].y;
    out[2] = c[4 * q + w].z;
    out[3] = c[4 * q + w].w;
  }
  __device__ __forceinline__ void pairs(int q, uint32_t (&out)[16]) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[4 * i] = c[4 * q + i].x;
      out[4 * i + 1] = c[4 * q + i].y;
      out[4 * i + 2] = c[4 * q + i].z;
      out[4 * i + 3] = c[4 * q + i].w;
    }
  }
};

// INT4 with a zero point a group (kInt4Zp): codes as NVFP4's (32 values a 16-byte sub-step, which lies in one group:
// group a multiple of 32), each sub-step's FP16 scale and zero point. A value (code - zero) * scale needs up to 15
// significant bits: the kernel core's split decoder gives it as hi + lo, two BF16 values, and every MMA of the weights
// runs twice, hi then lo, with the same activations (kSplit), so each product enters the FP32 sum exactly.
template <int WF>
constexpr bool kSplit = WF == kInt4Zp;

template <>
struct Row<kInt4Zp> {
  static constexpr int SUBS = kLaneBytes / 16;
  uint4 c[SUBS];
  uint32_t sz[SUBS];   // each sub-step's FP16 scale bits, its zero point at bits 16 and up
  template <bool ONCE>
  __device__ __forceinline__ void load(const Problem& p, int n, int base, int tig) {
    const uint8_t* row = p.w + (size_t)n * (p.K >> 1);
    const int groups = p.K / p.group;
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int k = base + 32 * (SUBS * tig + q);
      const bool inside = k < p.K;
      c[q] = weights16<ONCE>(row + (k >> 1), inside);
      const size_t at = (size_t)n * groups + (inside ? k / p.group : 0);
      sz[q] = inside ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(p.scales) + at)) |
                           (uint32_t(__ldg(p.zeros + at)) << 16)
                     : 0u;
    }
  }
  // Word w (0..3) of sub-step q as BF16 pairs 4w .. 4w + 3 of the sub-step, hi and lo parts.
  __device__ __forceinline__ void split_quad(int q, int w, uint32_t* hi, uint32_t* lo) const {
    crit::kcore::int4x8_zp_to_bf16x2_split(word_of(c[q], w), int(sz[q] >> 16), crit::kcore::f16_value(sz[q]), hi, lo);
  }
  // Sub-step q's 32 values as 16 BF16 pairs (pair i: values 2i, 2i + 1), hi and lo parts.
  __device__ __forceinline__ void split_pairs(int q, uint32_t (&hi)[16], uint32_t (&lo)[16]) const {
#pragma unroll
    for (int w = 0; w < 4; ++w) split_quad(q, w, hi + 4 * w, lo + 4 * w);
  }
};

// The 64 bytes of an activation row a lane multiplies: of the quad's four runs, the first from byte `first`, `stride`
// bytes from one to the next, run t for lane t; zeros past byte `end` and where the row is not `here`. Each lane reads
// its own, up to four cache lines a load of the quad; or (LINE) the four read a run a load, one line, and exchange its
// pieces.
template <bool LINE>
__device__ __forceinline__ void read_run(const void* row, int first, int stride, int end, bool here, int lane,
                                         uint4 (&v)[4]) {
  const uint8_t* from = static_cast<const uint8_t*>(row) + first;
  const int t = lane & 3;
  if constexpr (LINE) {
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] = ldg16(from + r * stride + 16 * (t ^ r), here && first + r * stride < end);
    crit::kcore::quad_exchange(v, t, lane);
  } else {
    here = here && first + t * stride < end;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = make_uint4(0u, 0u, 0u, 0u);
    if (here)
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = ldg16(from + t * stride + 16 * j);
  }
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  crit::kcore::mma_bf16_m16n8k16(c, a0, a1, a2, a3, b0, b1);
}

// cp.async (8.0 on): 16 bytes global -> shared through L2 (zeros when !valid), and its groups.
using crit::kcore::cp_async16;
__device__ __forceinline__ void cp_commit() { crit::kcore::cp_async_commit(); }
template <int N>
__device__ __forceinline__ void cp_wait() { crit::kcore::cp_async_wait<N>(); }

// Every kernel here is a programmatic dependent of the launch before it (9.0 on): past the loads that need nothing of
// that launch (a tile's first weights) it waits for it, then lets the next launch's blocks in, which wait the same way.
using crit::kcore::griddep_start;

// The call's activation rows [rows c, rows (c + 1)), or what is left of them, as a call of their own: what a CTA of the
// row tile takes.
__host__ __device__ __forceinline__ Problem rows_of(Problem p, int c, int rows) {
  const size_t row = (size_t)rows * c;
  const bool codes = p.quantized && (p.acts == kActFp8Mma || on_code_tile(p.acts));
  p.M = p.M - (int)row < rows ? p.M - (int)row : rows;
  p.x = static_cast<const uint8_t*>(p.x) + row * p.ldx * (codes ? 1 : 2);
  p.out = static_cast<uint8_t*>(p.out) + row * p.ldo * (p.out_kind == kOutF32 ? 4 : 2);
  if (p.act_scale) p.act_scale += row;
  if (p.act_blocks) p.act_blocks += crit::kcore::blocked_scale_offset((int)row * terms_of(p.acts), 0, 0);   // in 128 rows
  if (p.gates) p.gates += row * (p.N - p.rank);
  if (p.streams) p.streams = static_cast<const __nv_bfloat16*>(p.streams) + row * p.ld_token;
  return p;
}

// ---- the activations' quantizers (one definition: the pre-passes, the tiles' own rows and the quantize ops) ----

// The larger magnitudes of 16 bytes of BF16 pairs, a half's in each half, and the larger half. They are found on the
// bits, whose order is the magnitudes', a NaN above every number (so what holds one has a NaN scale).
__device__ __forceinline__ uint32_t larger2(const uint4& v) {
  constexpr uint32_t kMagnitude = 0x7FFF7FFFu;
  return __vmaxu2(__vmaxu2(v.x & kMagnitude, v.y & kMagnitude), __vmaxu2(v.z & kMagnitude, v.w & kMagnitude));
}
__device__ __forceinline__ uint32_t larger(uint32_t two) { return max(two & 0xFFFFu, two >> 16); }
// v / d with d's reciprocal r = __frcp_rn(d) at hand, in three instructions: their product corrected by its remainder,
// which gives both quantizers the codes of the rounded division (tests/quotient_tests.cu: every value's), a zero its sign.
__device__ __forceinline__ float over(float v, float d, float r) {
  const float q = __fmul_rn(v, r);
  return __fmaf_rn(-__fmaf_rn(q, d, -v), r, q);
}

// Piece i of rows of `each` pieces, one row after another: its row (exact below 2^21 pieces).
struct Pieces {
  int each;
  float per;
  __device__ __forceinline__ explicit Pieces(int pieces) : each(pieces), per(1.0f / (float)pieces) {}
  __device__ __forceinline__ int row(int i) const { return (int)(((float)i + 0.5f) * per); }
};

// Rows in E4M3, each by its own scale (kActFp8Rows, kActFp8Mma): a row's scale from its largest |value| ...
__device__ __forceinline__ float fp8_row_scale(float largest) {
  const float s = largest * kRcp448;
  return s < 1e-12f ? 1e-12f : s;
}
// ... and two values' codes under it (lo in the low byte), nearest of value / scale, saturating at 448. inverse:
// __frcp_rn(scale).
__device__ __forceinline__ uint32_t fp8_codes(uint32_t two, float scale, float inverse) {
  return crit::kcore::e4m3x2_encode_satfinite(over(bf16_lo(two), scale, inverse), over(bf16_hi(two), scale, inverse)) &
         0xFFFFu;
}
// 8 values of a row (16 bytes): their codes, and the values those stand for in BF16 (exact).
__device__ __forceinline__ uint2 fp8_codes(const uint4& v, float scale, float inverse) {
  return make_uint2(fp8_codes(v.x, scale, inverse) | fp8_codes(v.y, scale, inverse) << 16,
                    fp8_codes(v.z, scale, inverse) | fp8_codes(v.w, scale, inverse) << 16);
}
__device__ __forceinline__ uint4 fp8_values(const uint2& codes) {
  return make_uint4(fp8_pair<false>(codes.x, 1.f), fp8_pair<false>(codes.x >> 16, 1.f),
                    fp8_pair<false>(codes.y, 1.f), fp8_pair<false>(codes.y >> 16, 1.f));
}

// M rows of K BF16 values (16-byte aligned, K a multiple of 8) by a CTA of whole warps: scale[row] the rows' scales,
// inverse[row] their reciprocals, and put(row, i, v, s, r) for each row's chunk i of 8 values v under scale s and its
// reciprocal r, i -1 for a lane that has none (every lane of a warp calls put together). to_scale: a row's scale from its largest |value|. scale and inverse are
// shared memory of M values at least, scale's zeros every thread sees. A warp takes 256 values of a row at a time and
// keeps kHeld such runs in registers: a CTA of fp8_warps(M, K) warps or more reads the rows once, one of fewer once for
// the scales and once for the codes. What put stores is visible to the CTA after a barrier, which the caller makes.
constexpr int kHeld = 4;
__host__ __device__ constexpr int fp8_warps(int M, int K) { return (M * ((K + 255) / 256) + kHeld - 1) / kHeld; }
template <class Scale, class Put>
__device__ __forceinline__ void quantize_rows(const __nv_bfloat16* x, int64_t ldx, int M, int K, float* scale,
                                              float* inverse, Scale&& to_scale, Put&& put) {
  const int warps = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, chunks = K >> 3;
  const Pieces runs((chunks + 31) >> 5);
  const int all = M * runs.each;
  uint4 v[kHeld];
  int row[kHeld], chunk[kHeld];   // chunk -1: a lane past the row's end or a run past the rows'
  auto load = [&](int first) {
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
      const int run = first + h * warps;
      row[h] = min(runs.row(run), M - 1);
      chunk[h] = (run - row[h] * runs.each) * 32 + lane;
      if (run >= all || chunk[h] >= chunks) chunk[h] = -1;
      v[h] = ldg16(x + (size_t)row[h] * ldx + 8 * chunk[h], chunk[h] >= 0);
    }
  };
  for (int first = warp; first < all; first += kHeld * warps) {
    load(first);
#pragma unroll
    for (int h = 0; h < kHeld; ++h) {
      const uint32_t most = __reduce_max_sync(0xffffffffu, larger(larger2(v[h])));
      if (lane == 0 && first + h * warps < all) atomicMax(reinterpret_cast<uint32_t*>(scale + row[h]), most);
    }
  }
  __syncthreads();
  if (threadIdx.x < M) {
    const float s = to_scale(__uint_as_float(reinterpret_cast<const uint32_t*>(scale)[threadIdx.x] << 16));
    scale[threadIdx.x] = s;
    inverse[threadIdx.x] = __frcp_rn(s);
  }
  __syncthreads();
  const bool held = all <= kHeld * warps;
  for (int first = warp; first < all; first += kHeld * warps) {
    if (!held) load(first);
#pragma unroll
    for (int h = 0; h < kHeld; ++h)
      put(row[h], chunk[h], v[h], scale[row[h]], inverse[row[h]]);
  }
}
// The same for rows in E4M3 (kActFp8Rows, kActFp8Mma): put(row, i, codes) for each row's chunk i of 8 values.
template <class Put>
__device__ __forceinline__ void quantize_fp8(const __nv_bfloat16* x, int64_t ldx, int M, int K, float* scale,
                                             float* inverse, Put&& put) {
  quantize_rows(x, ldx, M, K, scale, inverse, fp8_row_scale, [&](int row, int i, const uint4& v, float s, float r) {
    if (i >= 0) put(row, i, fp8_codes(v, s, r));
  });
}

// Every 16-value block of a column's BF16 rows, a thread a block and two a thread in flight: f(row, block, its first 8
// values, its last 8).
template <class F>
__device__ __forceinline__ void each_block(const Problem& p, F&& f) {
  constexpr int kAtOnce = 2;
  const Pieces blocks(p.K >> 4);
  const int all = p.M * blocks.each;
  for (int first = threadIdx.x; first < all; first += kAtOnce * blockDim.x) {
    uint4 v[kAtOnce][2];
    int row[kAtOnce], block[kAtOnce];
#pragma unroll
    for (int h = 0; h < kAtOnce; ++h) {
      const int i = first + h * blockDim.x;
      row[h] = blocks.row(i);
      block[h] = i - row[h] * blocks.each;
      const __nv_bfloat16* at = static_cast<const __nv_bfloat16*>(p.x) + (size_t)row[h] * p.ldx + 16 * block[h];
      v[h][0] = ldg16(at, i < all);
      v[h][1] = ldg16(at + 8, i < all);
    }
#pragma unroll
    for (int h = 0; h < kAtOnce; ++h)
      if (first + h * (int)blockDim.x < all) f(row[h], block[h], v[h][0], v[h][1]);
  }
}

// A 16-value block (32 bytes, two loads) in NVFP4 under input scale g: its E4M3 scale bits and E2M1 codes (low nibble
// first: element 2i in byte i's low nibble, the 8 bytes in two words).
__device__ __forceinline__ uint32_t nvfp4_block(const uint4& a, const uint4& b, float g, float g_rcp, uint32_t& lo,
                                                uint32_t& hi) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float scale = (__uint_as_float(larger(__vmaxu2(larger2(a), larger2(b))) << 16) * kRcp6) * g;
  scale = scale > 448.f ? 448.f : scale;
  const uint32_t bits = e4m3_bits(scale);
  float d = e4m3(bits) * g_rcp;
  const bool zero = !(d > 0.f);
  d = d < 1e-30f ? 1e-30f : d;
  const float r = __frcp_rn(d);
  lo = hi = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t two = crit::kcore::e2m1x2_encode(over(bf16_lo(w[i]), d, r), over(bf16_hi(w[i]), d, r));
    (i < 4 ? lo : hi) |= two << (8 * (i & 3));
  }
  if (zero) lo = hi = 0u;
  return bits;
}
// ... and its values, code times scale, in BF16 (exact): 8 of them from a word of codes.
__device__ __forceinline__ uint4 nvfp4_values(uint32_t codes, float scale) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = bf16x2(crit::kcore::e2m1_value((codes >> (8 * i)) & 15u) * scale,
                  crit::kcore::e2m1_value((codes >> (8 * i + 4)) & 15u) * scale);
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// ---- rows as pairs (kActNvfp4Pair, kActFp8Pair): two code rows whose sum is the row (mma_rows.h) ----

// What the second code row's sum counts for beside the first's.
template <int WF>
constexpr float kSecond = WF == kFp8 ? 0.0625f : 1.f;
constexpr float kRcp2688 = 1.0f / (6.0f * 448.0f);   // 6 x 448: the largest value NVFP4 holds under a unit row scale

template <int WF>
__device__ __forceinline__ float pair_row_scale(float largest) {
  if constexpr (WF == kFp8) return fp8_row_scale(largest);
  const float s = largest * kRcp2688;
  return s < 1e-30f ? 1e-30f : s;
}

// 8 values of a row in both code rows: FP8's codes, 8 bytes each (code[term][0 .. 1]); NVFP4's, 4 bytes each
// (code[term][0]), and the two scales of the 16-value block the lane shares with its neighbour (lanes 2 j and 2 j + 1,
// which run this together: every lane of the warp).
template <int WF>
struct PairCodes {
  uint32_t code[2][2], scale[2];
};
template <int WF>
__device__ __forceinline__ PairCodes<WF> pair_codes(const uint4& v, float s, float r) {
  PairCodes<WF> out = {};
  float left[8];   // the values, then what the first code row leaves of them
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    left[2 * i] = bf16_lo(word_of(v, i));
    left[2 * i + 1] = bf16_hi(word_of(v, i));
  }
  if constexpr (WF == kFp8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) left[i] = over(left[i], s, r);
#pragma unroll
    for (int term = 0; term < 2; ++term)
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const uint32_t two = crit::kcore::e4m3x2_encode_satfinite(left[i], left[i + 1]) & 0xFFFFu;
        out.code[term][i >> 2] |= two << (8 * (i & 2));
        if (term == 0) {
          const float2 q = __half22float2(crit::kcore::e4m3x2_to_half2(two));
          left[i] = (left[i] - q.x) * 16.f;
          left[i + 1] = (left[i + 1] - q.y) * 16.f;
        }
      }
  } else {
    float most = __uint_as_float(larger(larger2(v)) << 16) * r;   // the block's largest, over the row's scale
    float unit = s;                                                 // what `left` counts in
#pragma unroll
    for (int term = 0; term < 2; ++term) {
      if (term) {
        most = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) most = nanmax(most, fabsf(left[i]));
      }
      most = nanmax(most, __shfl_xor_sync(0xffffffffu, most, 1));
      float b = most * kRcp6;
      b = b > 448.f ? 448.f : b;
      out.scale[term] = e4m3_bits(b);
      b = e4m3(out.scale[term]);
      const bool zero = !(b > 0.f);
      const float d = zero ? 1.f : b * unit, inverse = __frcp_rn(d);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float n0 = over(left[i], d, inverse), n1 = over(left[i + 1], d, inverse);
        const uint32_t two = zero ? 0u : crit::kcore::e2m1x2_encode(n0, n1);
        out.code[term][0] |= two << (4 * i);
        if (term == 0) {   // the error, over the row's scale
          left[i] = zero ? 0.f : (n0 - crit::kcore::e2m1_value(two & 15u)) * b;
          left[i + 1] = zero ? 0.f : (n1 - crit::kcore::e2m1_value(two >> 4 & 15u)) * b;
        }
      }
      unit = 1.f;
    }
  }
  return out;
}

// ---- a finished sum ----

// Its scales in a fixed order: the matrix row's, one over the input scale (NVFP4 activations), the activation row's
// (FP8 rows). One the call has none of is 1, which changes no bit.
__device__ __forceinline__ float scaled(const Problem& p, float v, float row_scale, float act_scale) {
  v *= row_scale;
  v *= p.input_rcp;
  v *= act_scale;
  return v;
}
// v rounded to out's type (as a store and a load give it back).
__device__ __forceinline__ float out_rounded(const Problem& p, float v) {
  if (p.out_kind == kOutBf16) return __bfloat162float(__float2bfloat16_rn(v));
  if (p.out_kind == kOutF16) return __half2float(__float2half_rn(v));
  return v;
}
__device__ __forceinline__ void store_out(const Problem& p, size_t at, float v) {
  crit::kcore::store(p.out, static_cast<crit::kcore::Out>(p.out_kind), at, v);
}
// kGlu's output from its gate and up products as out's type holds them.
__device__ __forceinline__ float glu(float gate, float up) { return gate * (1.0f / (1.0f + expf(-gate))) * up; }

// The prompt tiles' ends: matrix row n's sum for activation row tok scaled and stored, and with kGlu the sums of gate
// row n (n % 16 < 8) and its up row n + 8, whose output goes to column (n / 16) * 8 + n % 8.
template <int WF, int ACT>
__device__ __forceinline__ float scaled(const Problem& p, int tok, int n, float v) {
  return scaled(p, v, kRowScaled<WF> ? p.row_scale[n] : 1.f, ACT == kActFp8Rows ? p.act_scale[tok] : 1.f);
}
template <int WF, int ACT>
__device__ __forceinline__ void finish(const Problem& p, int tok, int n, float v) {
  store_out(p, (size_t)tok * p.ldo + n, scaled<WF, ACT>(p, tok, n, v));
}
template <int WF, int ACT>
__device__ __forceinline__ float glu_value(const Problem& p, int tok, int n, float gate, float up) {
  return glu(out_rounded(p, scaled<WF, ACT>(p, tok, n, gate)), out_rounded(p, scaled<WF, ACT>(p, tok, n + 8, up)));
}
template <int WF, int ACT>
__device__ __forceinline__ void finish_glu(const Problem& p, int tok, int n, float gate, float up) {
  store_out(p, (size_t)tok * p.ldo + (n >> 4) * 8 + (n & 7), glu_value<WF, ACT>(p, tok, n, gate, up));
}

// A launch on `stream`, as the programmatic dependent of the kernel before it where the device has it (9.0 on).
template <class... Params, class... Args>
cudaError_t launch_kernel(void (*kernel)(Params...), dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  return crit::kcore::launch_programmatic(kernel, grid, block, 0, stream, args...);
}

}  // namespace
}  // namespace crit::kernels::mma_rows
