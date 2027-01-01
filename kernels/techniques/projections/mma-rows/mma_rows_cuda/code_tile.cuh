// The row tile (row_tile.cuh) on codes of both operands: see code_mma.h.
//
// The weights are the MMA's A operand (16 matrix rows a warp), the code rows its B operand (8 a column), FP32 sums. A lane
// holds, for an MMA, bytes 4 tig.. and 16 + 4 tig.. of its rows' 32-byte block and of its code row's; for NVFP4 the
// block's four scales of row gid + 8 (tig & 1) and of code row gid too, a word each. It reads 16 contiguous bytes of each
// of its two rows a step (64 bytes of a row, two MMAs), and a 4 x 4 word transpose in the quad gives every lane its
// fragments: a scale covers 16 values two lanes multiply, and the prompt tile's ldmatrix gives the same layout, so the
// bytes a lane reads are not all its own, as they are on the FP8 row tile (fp8_mma.cu).
//
// TERMS code rows make an activation row (a pair: 2). They lie side by side, 2 r and 2 r + 1, so one MMA's accumulators
// c0 and c1 (c2 and c3) are the two sums of one output.
#pragma once
#include "code_mma.h"
#include "crit_tuning.h"
#include "row_tile.cuh"

#include "crit_kcore/mma.cuh"
#include "crit_kcore/mma_fp8.cuh"

namespace crit::kernels::mma_rows {
namespace {

namespace kc = crit::kcore;

template <int WF, int COUNT>
struct CodeMma {
  static constexpr int STEP = code_step(WF), TERMS = COUNT;
  static constexpr float SECOND = kSecond<WF>;
  static constexpr bool ROW_SCALED = true, OWNS = true, BLOCKS = WF == kNvfp4;
  static constexpr int RUNS = 1;
  static constexpr int hoist(int) { return 2; }
  static int64_t row_bytes(const Problem& p) { return (int64_t)p.K / STEP * 64; }
  __host__ __device__ static bool makes_scales(const Problem&) { return TERMS == 2; }

  struct Weights {
    uint4 a, b;          // a lane's 16 bytes of each of its rows
    uint32_t scale[2];   // the scales it gives the step's two MMAs (NVFP4)
    __device__ __forceinline__ void load(const Problem& p, const int (&at)[2], int st, int tig, bool here) {
      const size_t row_bytes = (size_t)(p.K / STEP) * 64, byte = (size_t)st * 64 + 16 * tig;
      a = ldg16_once(p.w + at[0] * row_bytes + byte, here);
      b = ldg16_once(p.w + at[1] * row_bytes + byte, here);
#pragma unroll
      for (int m = 0; m < 2; ++m)
        scale[m] = BLOCKS && here ? __ldg(reinterpret_cast<const uint32_t*>(
                              p.scales + kc::blocked_scale_offset(at[tig & 1], 8 * st + 4 * m, p.ct)))
                        : 0u;
    }
  };

  // The code rows and their block scales: the pre-pass's (its scales in cuBLASLt's blocked layout), or (kOwn) the CTA's
  // in shared memory, for each step four runs of 16-byte halves of 32-byte blocks and two of scale words, a run the rows
  // side by side (as many as fill a power of two), so the lanes of an MMA read words side by side.
  template <Reads READS>
  struct Rows {
    uint32_t *codes, *scales;
    int stride;   // the rows' places in a run
    __host__ __device__ static int places(const Problem& p) {
      const int rows = p.M * TERMS;
      return rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : rows <= 8 ? 8 : 16;
    }
    static size_t bytes(const Problem& p) {
      return READS == kOwn ? (size_t)(p.K / STEP) * places(p) * (4 * 16 + (BLOCKS ? 2 * 4 : 0)) : 0;
    }
    __device__ __forceinline__ Rows(const Problem& p, unsigned char* smem)
        : codes(reinterpret_cast<uint32_t*>(smem)), stride(places(p)) {
      scales = codes + (size_t)(p.K / STEP) * stride * 16;
    }
    // Word i of code row `row`, and block b's scale byte.
    __device__ __forceinline__ uint32_t* word(int row, int i) const {
      return codes + ((i >> 2) * stride + row) * 4 + (i & 3);
    }
    __device__ __forceinline__ void put_scale(int row, int b, uint32_t scale) const {
      reinterpret_cast<uint8_t*>(scales + (b >> 2) * stride + row)[b & 3] = static_cast<uint8_t>(scale);
    }

    __device__ __forceinline__ void make(const Problem& p, float* scale, float* inverse) {
      if constexpr (READS != kOwn) return;
      if constexpr (TERMS == 1) {
        each_block(p, [&](int tok, int b, const uint4& low, const uint4& high) {
          uint32_t* code = word(tok, 2 * b);
          put_scale(tok, b, nvfp4_block(low, high, p.input_scale, p.input_rcp, code[0], code[1]));
        });
      } else {
        quantize_rows(static_cast<const __nv_bfloat16*>(p.x), p.ldx, p.M, p.K, scale, inverse, pair_row_scale<WF>,
                      [&](int tok, int i, const uint4& v, float s, float r) {
                        const PairCodes<WF> pair = pair_codes<WF>(v, s, r);
                        if (i < 0) return;
#pragma unroll
                        for (int term = 0; term < 2; ++term) {
                          if constexpr (BLOCKS) {
                            *word(2 * tok + term, i) = pair.code[term][0];
                            if (!(i & 1)) put_scale(2 * tok + term, i >> 1, pair.scale[term]);
                          } else {
                            *reinterpret_cast<uint2*>(word(2 * tok + term, 2 * i)) =
                                make_uint2(pair.code[term][0], pair.code[term][1]);
                          }
                        }
                      });
      }
      __syncthreads();
    }

    template <int COLS>
    __device__ __forceinline__ void multiply(float (&c)[COLS][4], const Weights& w, const Problem& p, int st,
                                             int lane) const {
      const int tig = lane & 3;
      const size_t row_bytes = (size_t)p.ldx / TERMS;
      uint32_t a[4], b[4], x[COLS][4] = {}, scale[COLS][2] = {};
#pragma unroll
      for (int n = 0; n < COLS; ++n) {
        const int row = n * kColumn + (lane >> 2);
        if (row >= p.M * TERMS) continue;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if constexpr (READS == kOwn) {
            const uint32_t* half = codes + ((4 * st + 2 * m) * stride + row) * 4 + tig;
            x[n][2 * m] = half[0];
            x[n][2 * m + 1] = half[stride * 4];
            if constexpr (BLOCKS) scale[n][m] = scales[(2 * st + m) * stride + row];
          } else {
            const uint8_t* half = static_cast<const uint8_t*>(p.x) + row * row_bytes + (size_t)st * 64 + 32 * m +
                                  4 * tig;
            x[n][2 * m] = *reinterpret_cast<const uint32_t*>(half);
            x[n][2 * m + 1] = *reinterpret_cast<const uint32_t*>(half + 16);
            if constexpr (BLOCKS)
              scale[n][m] = *reinterpret_cast<const uint32_t*>(
                  p.act_blocks + kc::blocked_scale_offset(row, 8 * st + 4 * m, (p.K / 16 + 3) / 4));
          }
        }
      }
      kc::quad_transpose(w.a, tig, lane, a);
      kc::quad_transpose(w.b, tig, lane, b);
#pragma unroll
      for (int n = 0; n < COLS; ++n)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if constexpr (BLOCKS)
            kc::mma_nvf4_m16n8k64(c[n], a[2 * m], b[2 * m], a[2 * m + 1], b[2 * m + 1], x[n][2 * m], x[n][2 * m + 1],
                                  w.scale[m], scale[n][m]);
          else
            kc::mma_e4m3_m16n8k32_fast(c[n], a[2 * m], b[2 * m], a[2 * m + 1], b[2 * m + 1], x[n][2 * m],
                                       x[n][2 * m + 1]);
        }
    }
  };
};

// The configuration crit_tuning.h's table names for this matrix and row count (kernel.json, structure fp4-tile; 0, the
// defaults, where it names none): for the 64-byte steps of a weight row and the code rows the tile sees, whatever they
// hold.
inline int code_tile_config(const Problem& p) {
  return crit_lookup_fp4_tile(p.N, p.K / code_step(p.weights) * 128, p.M * terms_of(p.acts));
}
template <int WF, int TERMS>
cudaError_t decode_codes(const Problem& p, cudaStream_t stream) {
  if (p.weights != WF || (WF == kNvfp4 && !p.ct) || p.K % code_step(WF)) return cudaErrorInvalidValue;
  switch (code_tile_config(p)) {
#define CRIT_FP4_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return decode<CodeMma<WF, TERMS>, hoist, own, cols>(p, tile, stream);
    CRIT_CONFIGS_fp4_tile(CRIT_FP4_CONFIG)
#undef CRIT_FP4_CONFIG
    default: return cudaErrorInvalidValue;
  }
}
template <int WF, int TERMS>
bool owns_codes(const Problem& p) {
  switch (code_tile_config(p)) {
#define CRIT_FP4_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return owns<CodeMma<WF, TERMS>>(p, tile, own, cols);
    CRIT_CONFIGS_fp4_tile(CRIT_FP4_CONFIG)
#undef CRIT_FP4_CONFIG
    default: return false;
  }
}

}  // namespace
}  // namespace crit::kernels::mma_rows
