// The row tile (row_tile.cuh) on the E4M3 tensor cores: see fp8_mma.h.
#include "fp8_mma.h"
#include "crit_tuning.h"
#include "row_tile.cuh"

#include "crit_kcore/mma_fp8.cuh"

namespace crit::kernels::mma_rows {
namespace {

struct Fp8Mma {
  static constexpr int STEP = kFp8Step, TERMS = 1;
  static constexpr float SECOND = 0.f;
  static constexpr bool ROW_SCALED = true, OWNS = true;
  static constexpr int RUNS = 1;
  static constexpr int hoist(int) { return 2; }
  static int64_t row_bytes(const Problem& p) { return p.K; }
  __host__ __device__ static bool makes_scales(const Problem&) { return true; }

  // A lane's 64 bytes of each of its two rows: MMA 2 j takes chunk j's first 8 bytes, MMA 2 j + 1 its last. A sum may
  // take the values of K in any order as long as both operands do, so a lane multiplies the bytes it reads, with no
  // decoding and nothing exchanged between lanes.
  struct Weights {
    uint4 a[4], b[4];
    __device__ __forceinline__ void load(const Problem& p, const int (&at)[2], int st, int tig, bool here) {
      const int k = st * STEP + 64 * tig;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool inside = here && k + 16 * (j & 2) < p.K;   // K is a multiple of 32
        a[j] = ldg16_once(p.w + (size_t)at[0] * p.K + k + 16 * j, inside);
        b[j] = ldg16_once(p.w + (size_t)at[1] * p.K + k + 16 * j, inside);
      }
    }
  };

  // The rows' codes: the caller's or the pre-pass's [M][ldx], or (kOwn) the CTA's in shared memory, a row's 16-byte
  // chunks at chunk_slot's places.
  template <Reads READS>
  struct Rows {
    static constexpr int SPAN = 4;
    unsigned char* own;
    int held;   // bytes a row has in shared memory
    __host__ __device__ static int row_bytes(const Problem& p) { return (p.K + STEP - 1) / STEP * STEP; }
    static size_t bytes(const Problem& p) { return READS == kOwn ? (size_t)p.M * row_bytes(p) : 0; }
    __device__ __forceinline__ Rows(const Problem& p, unsigned char* smem) : own(smem), held(row_bytes(p)) {}

    __device__ __forceinline__ void make(const Problem& p, float* scale, float* inverse) {
      if constexpr (READS != kOwn) return;
      quantize_fp8(static_cast<const __nv_bfloat16*>(p.x), p.ldx, p.M, p.K, scale, inverse,
                   [&](int tok, int i, const uint2& codes) {
                     *reinterpret_cast<uint2*>(own + tok * held + chunk_slot<SPAN>(tok, i >> 1) * 16 + (i & 1) * 8) =
                         codes;
                   });
      __syncthreads();
    }

    template <int COLS>
    __device__ __forceinline__ void multiply(float (&c)[COLS][4], const Weights& w, const Problem& p, int st,
                                             int lane) const {
      const int chunk = st * (STEP / 16) + 4 * (lane & 3);
#pragma unroll
      for (int n = 0; n < COLS; ++n) {
        const int tok = n * kColumn + (lane >> 2);
        uint4 x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const bool inside = tok < p.M && (chunk + (j & 2)) * 16 < p.K;
          if constexpr (READS == kOwn)
            x[j] = inside ? *reinterpret_cast<const uint4*>(own + tok * held + chunk_slot<SPAN>(tok, chunk + j) * 16)
                          : make_uint4(0u, 0u, 0u, 0u);
          else
            x[j] = ldg16(static_cast<const uint8_t*>(p.x) + (size_t)tok * p.ldx + (chunk + j) * 16, inside);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          crit::kcore::mma_e4m3_m16n8k32_fast(c[n], w.a[j].x, w.b[j].x, w.a[j].y, w.b[j].y, x[j].x, x[j].y);
          crit::kcore::mma_e4m3_m16n8k32_fast(c[n], w.a[j].z, w.b[j].z, w.a[j].w, w.b[j].w, x[j].z, x[j].w);
        }
      }
    }
  };
};

}  // namespace

// The configuration crit_tuning.h's table names for this matrix and row count (kernel.json, structure fp8-tile; 0, the
// defaults, where it names none).
cudaError_t decode_fp8_mma(const Problem& p, cudaStream_t stream) {
  switch (crit_lookup_fp8_tile(p.N, p.K, p.M)) {
#define CRIT_FP8_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return decode<Fp8Mma, hoist, own, cols>(p, tile, stream);
    CRIT_CONFIGS_fp8_tile(CRIT_FP8_CONFIG)
#undef CRIT_FP8_CONFIG
    default: return cudaErrorInvalidValue;
  }
}
bool owns_fp8_mma(const Problem& p) {
  switch (crit_lookup_fp8_tile(p.N, p.K, p.M)) {
#define CRIT_FP8_CONFIG(index, tile, hoist, own, cols) \
  case index:                                          \
    return owns<Fp8Mma>(p, tile, own, cols);
    CRIT_CONFIGS_fp8_tile(CRIT_FP8_CONFIG)
#undef CRIT_FP8_CONFIG
    default: return false;
  }
}

}  // namespace crit::kernels::mma_rows
