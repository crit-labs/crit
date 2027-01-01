// The row tile (row_tile.cuh) on mma.m16n8k16 with BF16 operands and FP32 sums: every weight format, its values decoded
// exactly (tile_parts.cuh's Row), and BF16 activations or the values quantized ones stand for. Each output's chain of
// MMAs is the prompt tile's (prompt_tile.cuh). A file a weight format compiles it (tile_formats.h).
#pragma once
#include "crit_tuning.h"
#include "row_tile.cuh"

namespace crit::kernels::mma_rows {
namespace {

template <int WF>
struct Bf16Mma {
  static constexpr int SUBS = Row<WF>::SUBS, STEP = 128 * SUBS, TERMS = 1;
  static constexpr float SECOND = 0.f;
  static constexpr bool ROW_SCALED = kRowScaled<WF>;
  static constexpr bool OWNS = WF == kNvfp4 || WF == kFp8;   // the formats quantized rows meet
  static constexpr int RUNS = kSplit<WF> ? 1 : SUBS;   // split values take two MMAs for each of the others'
  static constexpr int hoist(int cols) { return SUBS == 4 || cols > 1 ? 1 : 2; }   // as many as 128 registers hold
  static int64_t row_bytes(const Problem& p) { return (int64_t)p.K * 4 * kLaneBytes / STEP; }
  __host__ __device__ static bool makes_scales(const Problem& p) { return WF == kFp8 && p.acts == kActFp8Rows; }

  struct Weights {
    Row<WF> a, b;
    __device__ __forceinline__ void load(const Problem& p, const int (&at)[2], int st, int tig, bool here) {
      const int base = here ? st * STEP : p.K;   // past K a row loads nothing and holds zeros
      a.template load<true>(p, at[0], base, tig);
      b.template load<true>(p, at[1], base, tig);
    }
  };

  // The rows in BF16. kOwn: the CTA's copy in shared memory, a row's chunks of 8 values at chunk_slot's places, or the
  // values the rows' quantizer gives (kActFp8Rows, kActNvfp4), as the pre-pass writes them.
  template <Reads READS>
  struct Rows {
    static constexpr int SPAN = 4 * SUBS;
    uint4* own;
    int held;   // chunks a row has in shared memory
    __host__ __device__ static int chunks(const Problem& p) { return (p.K + STEP - 1) / STEP * (STEP / 8); }
    static size_t bytes(const Problem& p) { return READS == kOwn ? (size_t)p.M * chunks(p) * sizeof(uint4) : 0; }
    __device__ __forceinline__ Rows(const Problem& p, void* smem) : own(static_cast<uint4*>(smem)), held(chunks(p)) {}

    __device__ __forceinline__ void put(int tok, int c, const uint4& values) {
      own[tok * held + chunk_slot<SPAN>(tok, c)] = values;
    }
    __device__ __forceinline__ void make(const Problem& p, float* scale, float* inverse) {
      if constexpr (READS != kOwn) return;
      if (makes_scales(p)) {
        quantize_fp8(static_cast<const __nv_bfloat16*>(p.x), p.ldx, p.M, p.K, scale, inverse,
                     [&](int tok, int c, const uint2& codes) { put(tok, c, fp8_values(codes)); });
      } else {
        each_block(p, [&](int tok, int b, const uint4& low, const uint4& high) {
          if (WF == kNvfp4 && p.acts == kActNvfp4) {
            uint32_t lo, hi;
            const float s = e4m3(nvfp4_block(low, high, p.input_scale, p.input_rcp, lo, hi));
            put(tok, 2 * b, nvfp4_values(lo, s));
            put(tok, 2 * b + 1, nvfp4_values(hi, s));
          } else {
            put(tok, 2 * b, low);
            put(tok, 2 * b + 1, high);
          }
        });
      }
      __syncthreads();
    }

    // A step's MMAs: its sub-steps in order, eight an accumulator each, MMA s on pairs 2 s (values 4 s, + 1) and 2 s + 1
    // of the lane's 32 values; a format whose values are two BF16 parts runs each on the hi parts, then on the lo parts.
    // A sub-step's weights are decoded once for all columns.
    template <int COLS>
    __device__ __forceinline__ void multiply(float (&c)[COLS][4], const Weights& w, const Problem& p, int st,
                                             int lane) const {
      const int tig = lane & 3;
#pragma unroll
      for (int q = 0; q < SUBS; ++q) {
        const int k = st * STEP + 32 * (SUBS * tig + q);
        uint32_t pa[16], pb[16], la[16], lb[16];
        if constexpr (kSplit<WF>) {
          w.a.split_pairs(q, pa, la);
          w.b.split_pairs(q, pb, lb);
        } else {
          w.a.pairs(q, pa);
          w.b.pairs(q, pb);
        }
#pragma unroll
        for (int n = 0; n < COLS; ++n) {
          const int tok = n * kColumn + (lane >> 2);
          uint4 v[4];   // the row's 32 values
          if constexpr (READS == kOwn) {
            const bool inside = tok < p.M && k < p.K;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              v[j] = inside ? own[tok * held + chunk_slot<SPAN>(tok, k / 8 + j)] : make_uint4(0u, 0u, 0u, 0u);
          } else {
            read_run<READS == kLines>(static_cast<const __nv_bfloat16*>(p.x) + (size_t)tok * p.ldx,
                                      2 * (st * STEP + 32 * q), 64 * SUBS, 2 * p.K, tok < p.M, lane, v);
          }
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const uint32_t x0 = word_of(v[s >> 1], 2 * (s & 1)), x1 = word_of(v[s >> 1], 2 * (s & 1) + 1);
            mma(c[n], pa[2 * s], pb[2 * s], pa[2 * s + 1], pb[2 * s + 1], x0, x1);
            if constexpr (kSplit<WF>) mma(c[n], la[2 * s], lb[2 * s], la[2 * s + 1], lb[2 * s + 1], x0, x1);
          }
        }
      }
    }
  };
};

// The configuration the build's tuning picks for the matrix and row count (kernel.json, structure decode-tile). One the
// table never answers for this weight format is not compiled for it (crit_reachable_*).
template <int WF>
cudaError_t decode_on(const Problem& p, cudaStream_t stream) {
  switch (crit_lookup_decode_tile(p.weights, p.N, p.K, p.M)) {
#define CRIT_DECODE_CONFIG(index, tile, hoist, own, cols)                        \
  case index:                                                                    \
    if constexpr (crit_reachable_decode_tile_weights(index, WF))                 \
      return decode<Bf16Mma<WF>, hoist, own, cols>(p, tile, stream);             \
    else                                                                         \
      return cudaErrorInvalidValue;
    CRIT_CONFIGS_decode_tile(CRIT_DECODE_CONFIG)
#undef CRIT_DECODE_CONFIG
    default: return cudaErrorInvalidValue;
  }
}
template <int WF>
bool owns_on(const Problem& p) {
  switch (crit_lookup_decode_tile(p.weights, p.N, p.K, p.M)) {
#define CRIT_DECODE_CONFIG(index, tile, hoist, own, cols) \
  case index:                                             \
    return owns<Bf16Mma<WF>>(p, tile, own, cols);
    CRIT_CONFIGS_decode_tile(CRIT_DECODE_CONFIG)
#undef CRIT_DECODE_CONFIG
    default: return false;
  }
}

}  // namespace
}  // namespace crit::kernels::mma_rows
