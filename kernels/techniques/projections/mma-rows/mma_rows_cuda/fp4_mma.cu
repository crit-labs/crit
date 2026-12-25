// The row tile (row_tile.cuh) on the block-scaled FP4 tensor cores: see fp4_mma.h.
//
// mma.sync kind::mxf4nvf4 m16n8k64: the weights the A operand (16 matrix rows a warp), the tokens the B operand (8 a
// column), E2M1 codes with a UE4M3 scale per 16 values of K on both, FP32 sums; it exists on the sm_120 family's
// specific targets (crit_kcore/arch.cuh). A lane holds, for an MMA, bytes 4 tig.. and 16 + 4 tig.. of its rows' 32-byte
// k64 block and of its token's, and the block's four scales of row gid + 8 (tig & 1) and of token gid, a word each. It
// reads 16 contiguous bytes of each of its two rows a step (128 values, two MMAs), and a 4 x 4 word transpose in the
// quad gives every lane its fragments: a scale covers 16 values two lanes multiply, so the bytes a lane reads are not
// all its own, as they are on the FP8 MMA.
#include "fp4_mma.h"
#include "crit_tuning.h"
#include "row_tile.cuh"

#include "crit_kcore/mma.cuh"

namespace crit::kernels::mma_rows {
namespace {

namespace kc = crit::kcore;

struct Fp4Mma {
  static constexpr int STEP = kFp4Step;
  static constexpr bool ROW_SCALED = true, OWNS = true;
  static constexpr int RUNS = 1;
  static constexpr int hoist(int) { return 2; }
  static int64_t row_bytes(const Problem& p) { return p.K / 2; }
  __host__ __device__ static bool makes_scales(const Problem&) { return false; }

  struct Weights {
    uint4 a, b;          // a lane's 16 bytes of each of its rows
    uint32_t scale[2];   // the scales it gives the step's two MMAs
    __device__ __forceinline__ void load(const Problem& p, const int (&at)[2], int st, int tig, bool here) {
      const size_t row_bytes = (size_t)p.K / 2, byte = (size_t)st * 64 + 16 * tig;
      a = ldg16_once(p.w + at[0] * row_bytes + byte, here);
      b = ldg16_once(p.w + at[1] * row_bytes + byte, here);
#pragma unroll
      for (int m = 0; m < 2; ++m)
        scale[m] = here ? __ldg(reinterpret_cast<const uint32_t*>(
                              p.scales + kc::blocked_scale_offset(at[tig & 1], 8 * st + 4 * m, p.ct)))
                        : 0u;
    }
  };

  // The rows' codes and block scales: the pre-pass's (its scales in cuBLASLt's blocked layout), or (kOwn) the CTA's in
  // shared memory, for each step four runs of 16-byte halves of k64 blocks and two of scale words, a run the rows side by
  // side (as many as fill a power of two), so the lanes of an MMA read words side by side.
  template <Reads READS>
  struct Rows {
    uint32_t *codes, *scales;
    int stride;   // the rows' places in a run
    __host__ __device__ static int places(const Problem& p) {
      return p.M <= 1 ? 1 : p.M <= 2 ? 2 : p.M <= 4 ? 4 : p.M <= 8 ? 8 : 16;
    }
    static size_t bytes(const Problem& p) {
      return READS == kOwn ? (size_t)(p.K / STEP) * places(p) * (4 * 16 + 2 * 4) : 0;
    }
    __device__ __forceinline__ Rows(const Problem& p, unsigned char* smem)
        : codes(reinterpret_cast<uint32_t*>(smem)), stride(places(p)) {
      scales = codes + (size_t)(p.K / STEP) * stride * 16;
    }

    __device__ __forceinline__ void make(const Problem& p, float*, float*) {
      if constexpr (READS != kOwn) return;
      each_block(p, [&](int tok, int b, const uint4& low, const uint4& high) {
        uint32_t* code = codes + ((b >> 1) * stride + tok) * 4 + (b & 1) * 2;
        const uint32_t scale = nvfp4_block(low, high, p.input_scale, p.input_rcp, code[0], code[1]);
        reinterpret_cast<uint8_t*>(scales + (b >> 2) * stride + tok)[b & 3] = static_cast<uint8_t>(scale);
      });
      __syncthreads();
    }

    template <int COLS>
    __device__ __forceinline__ void multiply(float (&c)[COLS][4], const Weights& w, const Problem& p, int st,
                                             int lane) const {
      const int tig = lane & 3;
      uint32_t a[4], b[4], x[COLS][4] = {}, scale[COLS][2] = {};
#pragma unroll
      for (int n = 0; n < COLS; ++n) {
        const int tok = n * kColumn + (lane >> 2);
        if (tok >= p.M) continue;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if constexpr (READS == kOwn) {
            const uint32_t* half = codes + ((4 * st + 2 * m) * stride + tok) * 4 + tig;
            x[n][2 * m] = half[0];
            x[n][2 * m + 1] = half[stride * 4];
            scale[n][m] = scales[(2 * st + m) * stride + tok];
          } else {
            const uint8_t* half = static_cast<const uint8_t*>(p.x) + (size_t)tok * p.ldx + (size_t)st * 64 + 32 * m +
                                  4 * tig;
            x[n][2 * m] = *reinterpret_cast<const uint32_t*>(half);
            x[n][2 * m + 1] = *reinterpret_cast<const uint32_t*>(half + 16);
            scale[n][m] = *reinterpret_cast<const uint32_t*>(
                p.act_blocks + kc::blocked_scale_offset(tok, 8 * st + 4 * m, (p.K / 16 + 3) / 4));
          }
        }
      }
      kc::quad_transpose(w.a, tig, lane, a);
      kc::quad_transpose(w.b, tig, lane, b);
#pragma unroll
      for (int n = 0; n < COLS; ++n)
#pragma unroll
        for (int m = 0; m < 2; ++m)
          kc::mma_nvf4_m16n8k64(c[n], a[2 * m], b[2 * m], a[2 * m + 1], b[2 * m + 1], x[n][2 * m], x[n][2 * m + 1],
                                w.scale[m], scale[n][m]);
    }
  };
};

}  // namespace

// The configuration crit_tuning.h's table names for this matrix and row count (kernel.json, structure fp4-tile; 0, the
// defaults, where it names none).
cudaError_t decode_fp4_mma(const Problem& p, cudaStream_t stream) {
  if (p.weights != kNvfp4 || !p.ct || p.K % kFp4Step) return cudaErrorInvalidValue;
  switch (crit_lookup_fp4_tile(p.N, p.K, p.M)) {
#define CRIT_FP4_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return decode<Fp4Mma, hoist, own, cols>(p, tile, stream);
    CRIT_CONFIGS_fp4_tile(CRIT_FP4_CONFIG)
#undef CRIT_FP4_CONFIG
    default: return cudaErrorInvalidValue;
  }
}
bool owns_fp4_mma(const Problem& p) {
  switch (crit_lookup_fp4_tile(p.N, p.K, p.M)) {
#define CRIT_FP4_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return owns<Fp4Mma>(p, tile, own, cols);
    CRIT_CONFIGS_fp4_tile(CRIT_FP4_CONFIG)
#undef CRIT_FP4_CONFIG
    default: return false;
  }
}

}  // namespace crit::kernels::mma_rows
