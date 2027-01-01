// The code prompt tile (code_mma.h, enqueue_prompt_codes): any number of rows as codes on the MMA for them, every output
// with the code row tile's bits.
#pragma once
#include "code_mma.h"
#include "crit_tuning.h"
#include "prompt_parts.h"
#include "tile_parts.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#include "crit_kcore/arch.cuh"
#include "crit_kcore/device.cuh"
#include "crit_kcore/mma_fp8.cuh"
#include "crit_kcore/tile.cuh"

namespace crit::kernels::mma_rows {
namespace {

namespace kc = crit::kcore;

// A value's 16 bits in a BF16 or F16 out.
__device__ __forceinline__ uint16_t out_bits16(const Problem& p, float v) {
  return p.out_kind == kOutBf16 ? __bfloat16_as_ushort(__float2bfloat16_rn(v)) : __half_as_ushort(__float2half_rn(v));
}

// A step's MMA into c, from zero (FIRST: a chain's first, c need not hold zeros before it) or added to it. FP8 codes
// have no block scales.
template <int WF, bool FIRST>
__device__ __forceinline__ void mma_codes(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                          uint32_t sfb) {
  if constexpr (WF == kNvfp4 && FIRST) kc::mma_nvf4_m16n8k64_zero(c, a[0], a[1], a[2], a[3], b0, b1, sfa, sfb);
  else if constexpr (WF == kNvfp4) kc::mma_nvf4_m16n8k64(c, a[0], a[1], a[2], a[3], b0, b1, sfa, sfb);
  else if constexpr (FIRST) kc::mma_e4m3_m16n8k32_fast_zero(c, a[0], a[1], a[2], a[3], b0, b1);
  else kc::mma_e4m3_m16n8k32_fast(c, a[0], a[1], a[2], a[3], b0, b1);
}

// ---- the tile ----
//
// An output's sum in the row tile (code_tile.cuh) is one chain of MMAs (m16n8k64, or m16n8k32 on FP8) per split of K's steps, from
// zero: each step's two MMAs in order (m = 0, 1), the weights the A operand (matrix row n at A row n mod 16: a0 and a2
// the row's bytes 4 tig.. of the k64 block's two 16-byte chunks, a1 and a3 those of row n + 8), the token the B operand
// (its bytes 4 tig.. of the two chunks), each operand's four scale bytes of the block; the splits' chains added in split
// order; then the scales and the store. This tile runs that sequence for every output, so a prompt row has the bits the
// same row gets as a decode row, while a CTA reuses each weight for PT tokens as a GEMM does. A token here is a code row:
// a pair's two (TERMS 2) are neighbours, and a lane adds their sums where it finishes an output. FP8 has no scale tiles.
//
// The data movement is the warp-specialized one of CUTLASS's TMA GEMMs (BSD-3-Clause; the mechanisms, written from
// the PTX ISA on the kernel core's blocks): a ring of shared-memory stages, each one step (128 values) of the CTA's
// 16 PW PR matrix rows and of its PT tokens (two tensor-map tile copies, swizzled as tile.cuh's offset<64>, rows past
// the operands zero) and of both operands' scale bytes (bulk copies of their 128-row tiles), completing on the
// stage's full mbarrier. A producer warp issues a stage once the PW consumer warps have released it; each consumer
// (PR tiles of 16 matrix rows over all the CTA's tokens) reads its fragments by ldmatrix at fixed offsets, a pair of
// token columns ahead of their MMAs and the next step's weights during a step's last MMAs. A CTA runs its splits of
// K one after another, with a running total an output: a chain's first MMA of a split starts from zero right after
// the chain before it joined its total, so a split's boundary costs the MMAs no pause. With partial sums and
// counters, a tile's splits run in several CTAs (grid z, knob PK; prompt_parts.h): part 0 keeps its running total
// and stores it, every later part stores each of its splits' chains on its own, and the tile's last CTA adds them in
// split order, the same additions. Whole tiles of 16-bit outputs leave through the ring in 16-byte stores. CTAs of one row
// tile are neighbours in the grid (the tokens along x), so they read its weights from L2.
template <int WF, bool SPLIT, int PW, int PR, int PT>
struct PromptTile {
  static constexpr int kRows = 16 * PW * PR, kGroups = PT / 8, kThreads = 32 * (PW + 1);
  static_assert(PT == 32 || PT == 64 || PT == 128, "a CTA's tokens within one scale tile, in pairs of columns");
  // A stage: weight codes [kRows][64], token codes [PT][64] (swizzled tiles), then the weights' 128-row scale tiles
  // under the CTA's rows (two 512-byte column tiles a step each) and the tokens' one.
  static constexpr bool kBlocks = WF == kNvfp4;
  static constexpr int kScaleTiles = !kBlocks ? 0 : 128 % kRows == 0 ? 1 : kRows % 128 == 0 ? kRows / 128 : (kRows + 126) / 128 + 1;
  static constexpr bool kAhead = true;   // the next step's weight fragments read during a step's last MMAs
  static constexpr int kW = 0, kX = kRows * 64, kSw = kX + PT * 64, kSx = kSw + kScaleTiles * 1024;
  static constexpr int kStage = kSx + (kBlocks ? 1024 : 0);                      // a multiple of 1024 (the TMA swizzle's period)
  // With splits of K a thread keeps a running total beside each chain: those of its first kGroups / 2 token columns
  // in registers, the others' in shared memory after the barriers, [total of the thread][thread] (a warp's lanes side
  // by side). All in registers they leave too few for the chains and their fragments (168 a thread with 8 consumer
  // warps beside the producer), all in shared memory too little of its 99 KB for the ring.
  static constexpr int kHeld = kGroups / 2;
  static constexpr int kTotalBytes = SPLIT ? PR * (kGroups - kHeld) * 4 * (32 * PW) * 4 : 0;
  static constexpr int kFit = (101376 - 1024 - 256 - kTotalBytes) / kStage;   // 99 KB less the alignment and the barriers
  static constexpr int kStages = kFit < 4 ? kFit : 4;
  static_assert(kStages >= 2, "two stages within a CTA's shared memory");
  static constexpr int kBar = kStages * kStage, kTotals = kBar + 2 * kStages * 8;
  static constexpr int kSmem = 1024 + kTotals + kTotalBytes;
  // A whole tile's 16-bit outputs on their way out: a row of kRows (+ 8: the lanes' stores apart) a token, in the
  // ring once every stage is read.
  static constexpr int kOutLd = kRows + 8;
  static_assert(PT * kOutLd * 2 <= kBar, "a tile of 16-bit outputs within the ring");
};

// The tensor maps of one launch (made on the host): the matrix's codes and the quantized tokens', boxes of a CTA's
// rows x 64 bytes.
struct alignas(64) PromptMaps {
  CUtensorMap w, x;
};

// A barrier of the consumer warps alone (the producer has left).
__device__ __forceinline__ void prompt_consumers_sync(int threads) {
  asm volatile("bar.sync 1, %0;\n" ::"r"(threads) : "memory");
}

// A row's scale word of a step's k64 block 0 in a staged 128-row scale tile (block 1: 512 bytes on).
__device__ __forceinline__ uint32_t staged_scale(int r) {
  return uint32_t((r >> 7) * 1024 + (r & 31) * 16 + ((r >> 5) & 3) * 4);
}

// One CTA: PW consumer warps x PR tiles of 16 matrix rows (blockIdx.y) times PT tokens (blockIdx.x) over part
// blockIdx.z of K's splits, and a producer warp. SPLIT: the plan has more than one split of K (a running total beside
// each split's chain); PARTS: the splits run in gridDim.z parts (an instance of its own, so the one-part kernel's
// registers stay as they were). PW, PR, PT and PK are speed knobs (kernel.json, structure fp4-prompt-tile): no
// output's chain depends on them.
template <int WF, int TERMS, bool SPLIT, bool PARTS, int PW, int PR, int PT>
__global__ void __launch_bounds__(32 * (PW + 1), 1)
    code_prompt_kernel(const Problem p, const __grid_constant__ PromptMaps maps) {
  using C = PromptTile<WF, SPLIT, PW, PR, PT>;
  constexpr int G = C::kGroups, ST = C::kStages, H = C::kHeld;
  extern __shared__ __align__(128) unsigned char prompt_smem[];
#if CRIT_KCORE_HAS_BLOCK_SCALED_MMA && CRIT_KCORE_HAS_TMA
  unsigned char* base = prompt_smem + ((1024u - (kc::smem_u32(prompt_smem) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(base + C::kBar);
  uint64_t* empty = full + ST;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3, quarter = lane >> 3;
  const int t0 = blockIdx.x * PT, n0 = blockIdx.y * C::kRows;
  const int steps = p.K / code_step(WF);
  const int parts = PARTS ? (int)gridDim.z : 1, part = PARTS ? (int)blockIdx.z : 0;
  const int sp_lo = part * p.splits / parts, sp_hi = (part + 1) * p.splits / parts;   // this CTA's splits
  const int st_lo = sp_lo * steps / p.splits, st_hi = sp_hi * steps / p.splits;     // and steps
  __shared__ int last;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      kc::mbarrier_init(full + s, 1);
      kc::mbarrier_init(empty + s, PW);
    }
    kc::fence_barrier_init();
  }
  __syncthreads();
  kc::griddep_start();   // the quantizer before this kernel writes the tokens' codes and scales

  if (warp == PW) {
    // The producer: every step in order, each into its ring slot once the consumers have released the slot.
    if (lane != 0) return;
    const int ct = (p.K / 16 + 3) / 4;
    // The matrix's scale tiles under the CTA's rows.
    const int tiles = !C::kBlocks ? 0 : min((p.N + 127) / 128, (n0 + C::kRows + 127) / 128) - (n0 >> 7);
    const uint32_t bytes = uint32_t((C::kRows + PT) * 64 + (C::kBlocks ? tiles + 1 : 0) * 1024);
    for (int st = st_lo; st < st_hi; ++st) {   // the ring counts the CTA's steps from its first
      const int r = st - st_lo, s = r % ST;
      if (r >= ST) kc::mbarrier_wait(empty + s, uint32_t((r / ST - 1) & 1));
      unsigned char* stage = base + s * C::kStage;
      kc::mbarrier_arrive_expect_tx(full + s, bytes);
      kc::tma_load_2d(stage + C::kW, &maps.w, st * 64, n0, full + s);
      kc::tma_load_2d(stage + C::kX, &maps.x, st * 64, t0, full + s);
      for (int tile = 0; tile < tiles; ++tile)
        kc::tma_load_1d(stage + C::kSw + tile * 1024,
                        p.scales + ((size_t)((n0 >> 7) + tile) * p.ct + 2 * st) * 512, 1024u, full + s);
      if constexpr (C::kBlocks)
        kc::tma_load_1d(stage + C::kSx, p.act_blocks + ((size_t)(t0 >> 7) * ct + 2 * st) * 512, 1024u, full + s);
    }
    return;
  }

  // MMA columns of 8 tokens holding a token below M: a partly filled last tile multiplies only those.
  const int live = min(G, (p.M - t0 + 7) / 8);
  const int r0 = warp * 16 * PR;   // the warp's first row in the CTA's tile
  // Each lane's addresses in a stage. A fragment of tile g, block m: rows gid and gid + 8, the block's two chunks
  // (tile.cuh's ldsm_a); B fragments of token columns 2 j and 2 j + 1 (ldsm_b2); the scale words of row
  // gid + 8 (tig & 1) and of token gid.
  uint32_t a_at[PR][2], sa_at[PR], b_at[2], sb_at;
#pragma unroll
  for (int g = 0; g < PR; ++g) {
#pragma unroll
    for (int m = 0; m < 2; ++m)
      a_at[g][m] = uint32_t(C::kW) +
                   kc::tile::offset<64>(r0 + 16 * g + (lane & 7) + 8 * (quarter & 1), 2 * m + (quarter >> 1));
    sa_at[g] = uint32_t(C::kSw) + staged_scale((n0 & 127) + r0 + 16 * g + gid + 8 * (tig & 1));
  }
#pragma unroll
  for (int m = 0; m < 2; ++m)
    b_at[m] = uint32_t(C::kX) + kc::tile::offset<64>((lane & 7) + 8 * (quarter >> 1), 2 * m + (quarter & 1));
  sb_at = uint32_t(C::kSx) + staged_scale((t0 & 127) + gid);
  constexpr auto apart = [](int rows) { return uint32_t((rows % 32) * 16 + (rows / 32) * 4); };   // staged_scale's step

  float c[PR][G][4];
  // SPLIT: the running totals, of token columns below H in registers, of the others in shared memory (an MMA's four
  // one 16-byte load and store).
  float held[SPLIT ? PR : 1][SPLIT ? H : 1][4];
  float4* totals = reinterpret_cast<float4*>(base + C::kTotals) + threadIdx.x;
  // c[g][t] joins its total (the row tile's Sums::total: the splits' sums added in order); `keep`: the sum goes back
  // to c.
  auto join = [&](int g, int t, bool keep) {
    float (&sum)[4] = c[g][t];
    if (t < H) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        held[g][t][i] += sum[i];
        if (keep) sum[i] = held[g][t][i];
      }
    } else {
      float4& at = totals[(g * (G - H) + t - H) * (32 * PW)];
      const float4 v = make_float4(at.x + sum[0], at.y + sum[1], at.z + sum[2], at.w + sum[3]);
      if (keep) sum[0] = v.x, sum[1] = v.y, sum[2] = v.z, sum[3] = v.w;
      else at = v;
    }
  };
#pragma unroll
  for (int g = 0; g < PR; ++g)
#pragma unroll
    for (int t = 0; t < G; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        c[g][t][i] = 0.f;
        if (SPLIT && t < H) held[g][t][i] = 0.f;
      }
      if (SPLIT && t >= H) totals[(g * (G - H) + t - H) * (32 * PW)] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  // The fragments in registers: the weights' of a step (two sets where kAhead), a pair of token columns' and the
  // pair's after it.
  uint32_t fa[C::kAhead ? 2 : 1][PR][2][4], sfa[C::kAhead ? 2 : 1][PR][2], fb[2][4], sfb[2][2];   // (FP8: the scales unused)
  auto load_a = [&](const unsigned char* stage, int set) {
#pragma unroll
    for (int g = 0; g < PR; ++g)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        kc::ldmatrix_x4(fa[set][g][m][0], fa[set][g][m][1], fa[set][g][m][2], fa[set][g][m][3], stage + a_at[g][m]);
        if constexpr (C::kBlocks) sfa[set][g][m] = *reinterpret_cast<const uint32_t*>(stage + sa_at[g] + m * 512);
      }
  };
  auto fetch = [&](const unsigned char* stage, int q) {
    const int m = q / (G / 2), j = q % (G / 2), slot = q & 1;
    kc::ldmatrix_x4(fb[slot][0], fb[slot][1], fb[slot][2], fb[slot][3], stage + b_at[m] + 16 * j * 64);
    if constexpr (C::kBlocks) {
      sfb[slot][0] = *reinterpret_cast<const uint32_t*>(stage + sb_at + m * 512 + apart(16 * j));
      sfb[slot][1] = *reinterpret_cast<const uint32_t*>(stage + sb_at + m * 512 + apart(16 * j + 8));
    }
  };
  // One step's MMAs: its first k64 block for every output, then its second, so an output's chain keeps its order
  // (m = 0, then 1) and the tile's other outputs' MMAs run between two MMAs of one accumulator. A pair of token
  // columns' fragments is read while the pair before it multiplies, the next step's first (and, where kAhead, its
  // weights') during this step's last MMAs. `first` (a split's first step): each chain starts from zero in its first
  // MMA, right after the chain before it joined the total (the splits' sums added in order), so a split's boundary
  // costs the MMAs no pause.
  // The tile's partial sums (parts > 1): slot `slot`, a consumer thread's (g, t, i) at ((g G + t) 4 + i) 32 PW + its
  // index; chain (g, t) of the split before `split` stored on its own (a later part's split boundary).
  constexpr int kTileSums = 32 * PW * PR * G * 4;
  const int tile = blockIdx.y * gridDim.x + blockIdx.x;
  auto slot_at = [&](int slot) { return p.partial + ((size_t)slot * gridDim.x * gridDim.y + tile) * kTileSums; };
  auto keep = [&](int slot, int g, int t) {
    float* at = slot_at(slot) + (g * G + t) * 4 * (32 * PW) + threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) __stcg(at + i * (32 * PW), c[g][t][i]);
  };
  int split = sp_lo, bound = st_lo;   // the next split and its first step
  // A split's boundary for chain (g, t): part 0 joins the chain before to its total (the splits' sums added in order),
  // a later part stores it (nothing before its first split).
  auto boundary = [&](int g, int t) {
    if (part == 0) join(g, t, false);
    else if (split > sp_lo) keep(1 + split - 1 - first_part_splits(p.splits, parts), g, t);
  };
  auto step = [&](int st, auto first) {
    const int r = st - st_lo;   // the step's ring slot counts from the CTA's first step
    const unsigned char* stage = base + (r % ST) * C::kStage;
    const unsigned char* next = base + ((r + 1) % ST) * C::kStage;
    const bool more = st + 1 < st_hi;
    constexpr int set = 0, ahead = C::kAhead ? 1 : 0;   // fixed register sets: the step's own, the next step's
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const int m = q / (G / 2), j = q % (G / 2), slot = q & 1;
      if (q == G - 2 && more) {
        kc::mbarrier_wait(full + (r + 1) % ST, uint32_t(((r + 1) / ST) & 1));
        if constexpr (C::kAhead) load_a(next, ahead);
      }
      if (q + 1 < G) fetch(stage, q + 1);
      else if (more) fetch(next, 0);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (2 * j + h >= live) continue;
#pragma unroll
        for (int g = 0; g < PR; ++g) {
          float (&sum)[4] = c[g][2 * j + h];
          if (decltype(first)::value && m == 0) {
            if constexpr (PARTS) boundary(g, 2 * j + h);
            else if constexpr (SPLIT) join(g, 2 * j + h, false);
            mma_codes<WF, true>(sum, fa[set][g][m], fb[slot][2 * h], fb[slot][2 * h + 1], sfa[set][g][m], sfb[slot][h]);
          } else {
            mma_codes<WF, false>(sum, fa[set][g][m], fb[slot][2 * h], fb[slot][2 * h + 1], sfa[set][g][m], sfb[slot][h]);
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0) kc::mbarrier_arrive(empty + r % ST);   // the warp is done with the stage
    if constexpr (C::kAhead) {   // the next step's fragments become the step's own
#pragma unroll
      for (int g = 0; g < PR; ++g)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int i = 0; i < 4; ++i) fa[set][g][m][i] = fa[ahead][g][m][i];
          if constexpr (C::kBlocks) sfa[set][g][m] = sfa[ahead][g][m];
        }
    } else if (more) {
      load_a(next, set);
    }
  };
  kc::mbarrier_wait(full, 0u);
  load_a(base, 0);
  fetch(base, 0);
  for (int st = st_lo; st < st_hi; ++st) {
    if (st == bound) {
      step(st, std::true_type{});
      bound = ++split * steps / p.splits;
    } else {
      step(st, std::false_type{});
    }
  }
  if constexpr (SPLIT) {
    if (part == 0) {   // the last split's chains join their totals: c holds the finished sums (part 0's)
#pragma unroll
      for (int g = 0; g < PR; ++g)
#pragma unroll
        for (int t = 0; t < G; ++t) join(g, t, true);
    }
    if (PARTS && parts > 1) {   // part 0's total, or a later part's last chain; the tile's last CTA adds them in order
#pragma unroll
      for (int g = 0; g < PR; ++g)
#pragma unroll
        for (int t = 0; t < G; ++t)
          if (t < live) keep(part == 0 ? 0 : 1 + sp_hi - 1 - first_part_splits(p.splits, parts), g, t);
      __threadfence();
      prompt_consumers_sync(32 * PW);
      if (threadIdx.x == 0) last = atomicAdd(p.counters + tile, 1) == parts - 1;
      prompt_consumers_sync(32 * PW);
      if (!last) return;
      __threadfence();
      if (threadIdx.x == 0) p.counters[tile] = 0;   // every part has counted: ready for the next call
      const int slots = part_slots(p.splits, parts);
#pragma unroll
      for (int g = 0; g < PR; ++g)
#pragma unroll
        for (int t = 0; t < G; ++t)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (t < live) c[g][t][i] = __ldcg(slot_at(0) + ((g * G + t) * 4 + i) * (32 * PW) + threadIdx.x);
#pragma unroll 2
      for (int s = 1; s < slots; ++s) {
        const float* at = slot_at(s) + threadIdx.x;
#pragma unroll
        for (int g = 0; g < PR; ++g)
#pragma unroll
          for (int t = 0; t < G; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i)
              if (t < live) c[g][t][i] += __ldcg(at + ((g * G + t) * 4 + i) * (32 * PW));
      }
    }
  }
  // c[g][t][i]: matrix row n0 + r0 + 16 g + gid + 8 (i >> 1), token t0 + 8 t + 2 tig + (i & 1).
  // A pair's two are neighbours in one lane (i & 1): token / 2's output is their sum (sum_of), under the token's scale.
  constexpr int EACH = 2 / TERMS;   // the tokens a lane's two sums of a column and matrix row are
  auto sum_of = [&](int g, int t, int half, int i) {
    if constexpr (TERMS == 2) return c[g][t][2 * half] + kSecond<WF> * c[g][t][2 * half + 1];
    else return c[g][t][2 * half + i];
  };
  auto token_of = [&](int t, int i) { return (8 * t + 2 * tig) / TERMS + i; };   // of the CTA's PT / TERMS
  auto finished = [&](int tok, int n, float v) {
    return scaled(p, v, p.row_scale[n], TERMS == 2 ? p.act_scale[tok] : 1.f);
  };
  auto finished_glu = [&](int tok, int n, float gate, float up) {
    return glu(out_rounded(p, finished(tok, n, gate)), out_rounded(p, finished(tok, n + 8, up)));
  };
  const int first = t0 / TERMS, tokens = p.M / TERMS;
  // A whole tile of 16-bit outputs (finish()'s and finish_glu()'s values) leaves through the ring: each lane's values
  // into a [PT][kOutLd] tile, then every token's row in 16-byte stores by consecutive threads.
  const bool gated = p.epilogue == kGlu;
  if (n0 + C::kRows <= p.N && t0 + PT <= p.M && p.out_kind != kOutF32 && p.ldo % 8 == 0 &&
      reinterpret_cast<std::uintptr_t>(p.out) % 16 == 0) {
    uint16_t* tile = reinterpret_cast<uint16_t*>(base);
    prompt_consumers_sync(32 * PW);   // every warp has read its last stage
#pragma unroll
    for (int g = 0; g < PR; ++g) {
      const int r = r0 + 16 * g + gid;
      if (gated) {
#pragma unroll
        for (int t = 0; t < G; ++t)
#pragma unroll
          for (int i = 0; i < EACH; ++i)
            tile[token_of(t, i) * C::kOutLd + (r0 + 16 * g) / 2 + gid] = out_bits16(
                p, finished_glu(first + token_of(t, i), n0 + r, sum_of(g, t, 0, i), sum_of(g, t, 1, i)));
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float row_scale = p.row_scale[n0 + r + 8 * h];
#pragma unroll
          for (int t = 0; t < G; ++t)
#pragma unroll
            for (int i = 0; i < EACH; ++i)
              tile[token_of(t, i) * C::kOutLd + r + 8 * h] = out_bits16(
                  p, scaled(p, sum_of(g, t, h, i), row_scale, TERMS == 2 ? p.act_scale[first + token_of(t, i)] : 1.f));
        }
      }
    }
    prompt_consumers_sync(32 * PW);
    const int chunks = (gated ? C::kRows / 2 : C::kRows) / 8;   // 16-byte pieces of a token's row
    uint8_t* out = static_cast<uint8_t*>(p.out) + ((size_t)first * p.ldo + (gated ? n0 / 2 : n0)) * 2;
    for (int e = threadIdx.x; e < PT / TERMS * chunks; e += 32 * PW) {
      const int tok = e / chunks, piece = e - tok * chunks;
      *reinterpret_cast<uint4*>(out + (size_t)tok * p.ldo * 2 + 16 * piece) =
          *reinterpret_cast<const uint4*>(base + tok * (C::kOutLd * 2) + 16 * piece);
    }
    return;
  }
#pragma unroll
  for (int g = 0; g < PR; ++g)
#pragma unroll
    for (int t = 0; t < G; ++t) {
      if (t >= live) break;
#pragma unroll
      for (int i = 0; i < EACH; ++i) {
        const int n = n0 + r0 + 16 * g + gid, tok = first + token_of(t, i);
        if (tok >= tokens) continue;
        if (gated) {
          if (n < p.N)
            store_out(p, (size_t)tok * p.ldo + (n >> 4) * 8 + (n & 7),
                      finished_glu(tok, n, sum_of(g, t, 0, i), sum_of(g, t, 1, i)));
          continue;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (n + 8 * h < p.N)
            store_out(p, (size_t)tok * p.ldo + n + 8 * h, finished(tok, n + 8 * h, sum_of(g, t, h, i)));
      }
    }
#else
  (void)p, (void)maps, (void)prompt_smem;
  __trap();
#endif
}

// The launch's grid: tokens along x, row tiles along y, the parts of a tile's splits along z: the tuning's PK, or
// untuned (PK 0) prompt_parts' rule where the tiles fill a sixteenth of the resident CTAs at most. A part's ring fill,
// producer and stored chains cost the FP4 tile more than the decode-rate tiles: on an RTX 5090 a 320 x 10240 matrix
// (3 to 6 tiles) took 1.1-1.7x less time from 16 to 256 rows in parts, while 12 to 40 tiles (320 x 10240 at 512
// rows, 2560 x 2560 and 5120 x 17408 at 16 to 512) took 0.35-1.13x the time.
template <int WF, int TERMS, bool SPLIT, int PW, int PR, int PT>
dim3 prompt_code_grid(const Problem& p, int knob) {
  using C = PromptTile<WF, SPLIT, PW, PR, PT>;
  dim3 grid((p.M + PT - 1) / PT, (p.N + C::kRows - 1) / C::kRows);
  if (SPLIT && grid.y <= 65535u) {
    // The one-part kernel's residency (its shared memory opted in first: the occupancy of more than the default is
    // asked of a kernel that may take it).
    static const int slots = [] {
      static kc::PerDevice<cudaError_t> optin;
      auto one = code_prompt_kernel<WF, TERMS, SPLIT, false, PW, PR, PT>;
      return kc::shared_memory_optin(optin, one, C::kSmem) == cudaSuccess
                 ? multiprocessors() * resident(one, C::kThreads, C::kSmem)
                 : 0;
    }();
    if (knob > 0 || 16L * grid.x * grid.y <= slots)
      grid.z = prompt_parts(p, grid.x * grid.y, grid.x, 32 * PW * PR * C::kGroups * 4, slots, knob);
  }
  return grid;
}

template <int WF, int TERMS, bool SPLIT, int PW, int PR, int PT>
cudaError_t launch_prompt_codes(const Problem& p, const PromptMaps& maps, int knob, cudaStream_t stream) {
  using C = PromptTile<WF, SPLIT, PW, PR, PT>;
  const dim3 grid = prompt_code_grid<WF, TERMS, SPLIT, PW, PR, PT>(p, knob);
  if (grid.y > 65535u) return cudaErrorInvalidValue;
  auto kernel = grid.z > 1 ? code_prompt_kernel<WF, TERMS, true, true, PW, PR, PT> : code_prompt_kernel<WF, TERMS, SPLIT, false, PW, PR, PT>;
  static kc::PerDevice<cudaError_t> optin, optin_parts;
  const cudaError_t set = kc::shared_memory_optin(grid.z > 1 ? optin_parts : optin, kernel, C::kSmem);
  if (set != cudaSuccess) return set;
  // Queued behind the quantizer without a gap (programmatic): the kernel waits for it itself.
  return kc::launch_programmatic(kernel, grid, dim3(C::kThreads), static_cast<size_t>(C::kSmem), stream, p, maps);
}

// The launch's tensor maps (the driver's encoding: host arithmetic, no device call), then the kernel. The copies want
// both operands' codes and scale tiles at 16-byte addresses, as the decode tile's 16-byte loads do.
template <int WF, int TERMS, int PW, int PR, int PT>
cudaError_t prompt_code_config(const Problem& p, int knob, cudaStream_t stream, int* ctas) {
  using C = PromptTile<WF, false, PW, PR, PT>;
  if (ctas) {   // its CTAs counted, nothing launched
    const dim3 grid = p.splits > 1 ? prompt_code_grid<WF, TERMS, true, PW, PR, PT>(p, knob) : prompt_code_grid<WF, TERMS, false, PW, PR, PT>(p, knob);
    *ctas = grid.x * grid.y * grid.z;
    return cudaSuccess;
  }
  const uint64_t row_bytes = uint64_t(p.K) / code_step(WF) * 64;
  PromptMaps maps{};
  auto map = [&](CUtensorMap* m, const void* codes, int rows) {
    return kc::make_tensor_map_2d(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, codes, uint64_t(rows), row_bytes, row_bytes,
                                  uint32_t(m == &maps.w ? C::kRows : PT), 64u, CU_TENSOR_MAP_SWIZZLE_64B) == CUDA_SUCCESS;
  };
  if (!map(&maps.w, p.w, p.N) || !map(&maps.x, p.x, p.M)) return cudaErrorInvalidValue;
  return p.splits > 1 ? launch_prompt_codes<WF, TERMS, true, PW, PR, PT>(p, maps, knob, stream)
                      : launch_prompt_codes<WF, TERMS, false, PW, PR, PT>(p, maps, knob, stream);
}

// p's launch, its rows quantized (or its CTAs counted): the configuration crit_tuning.h's table names for the 64-byte
// steps of a weight row and the code rows (0, the defaults, where it names none); the splits come with p (the matrix's:
// order_splits).
template <int WF, int TERMS>
cudaError_t prompt_codes(Problem p, cudaStream_t stream, int* ctas) {
  p.M *= TERMS;   // the tile's tokens are code rows
  switch (crit_lookup_fp4_prompt_tile(p.N, p.K / code_step(WF) * 128, p.M)) {
#define CRIT_FP4_PROMPT_CONFIG(index, pw, pr, pt, pk) \
  case index:                                         \
    return prompt_code_config<WF, TERMS, pw, pr, pt>(p, pk, stream, ctas);
    CRIT_CONFIGS_fp4_prompt_tile(CRIT_FP4_PROMPT_CONFIG)
#undef CRIT_FP4_PROMPT_CONFIG
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace
}  // namespace crit::kernels::mma_rows
