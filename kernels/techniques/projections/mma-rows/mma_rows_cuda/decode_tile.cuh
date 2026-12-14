// mma-rows' decode tile: projections of 1 to 64 rows on tensor cores, one fixed tile a row count (mma_rows.h,
// enqueue), its kernels and launch (by_tile<WF, ACT>) in an anonymous namespace. Each weight format and activations'
// launch is compiled in a file of its own (tile_formats.h), so their template copies compile side by side, and
// mma_rows.cu dispatches a call to them.
#pragma once
#include "mma_rows.h"
#include "tile_parts.cuh"
#include "crit_tuning.h"

namespace crit::kernels::mma_rows {
namespace {

// A row tile's sums finished and written (splits 1), or its split's partial sums stored for split_sums_kernel (both
// tiles of this file). c0, c1: matrix row gid, tokens 2 tig and 2 tig + 1; c2, c3: row gid + 8.
template <int WF, int ACT, int R, int T>
__device__ __forceinline__ void sums_out(const Problem& p, const float (&c)[R][T][4], int split, int r0, int gid,
                                         int tig) {
  if (p.splits == 1) {
    if (p.glu) {   // c0, c1 the gate row gid, c2, c3 its up row gid + 8: the same tokens
#pragma unroll
      for (int g = 0; g < R; ++g)
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int n = r0 + 16 * g + gid, tok = 8 * t + 2 * tig + i;
            if (n < p.N && tok < p.M) finish_glu<WF, ACT>(p, tok, n, c[g][t][i], c[g][t][i + 2]);
          }
      return;
    }
#pragma unroll
    for (int g = 0; g < R; ++g)
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int n = r0 + 16 * g + gid + (i >> 1) * 8, tok = 8 * t + 2 * tig + (i & 1);
          if (n < p.N && tok < p.M) finish<WF, ACT>(p, tok, n, c[g][t][i]);
        }
    return;
  }
  float* part = p.partial + (size_t)split * p.M * p.N;
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = r0 + 16 * g + gid + (i >> 1) * 8, tok = 8 * t + 2 * tig + (i & 1);
        if (n < p.N && tok < p.M) __stcg(part + (size_t)tok * p.N + n, c[g][t][i]);
      }
}

// One output's partial sums (split s at base + s * stride) added in split order. The loads of eight splits are issued
// before their additions, so they are in flight together; the additions keep their order.
__device__ __forceinline__ float split_sum(const float* base, size_t stride, int splits) {
  float v = __ldcg(base);
  for (int s = 1; s < splits; s += 8) {
    float t[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) t[j] = s + j < splits ? __ldcg(base + (size_t)(s + j) * stride) : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (s + j < splits) v += t[j];
  }
  return v;
}

// splits > 1 at up to kFoldRows rows (p.fold): the row tile's last CTA to store its parts (a fence, its tile's counter,
// which it sets back to zero, and a barrier) adds every output's parts of the tile in split order and finishes them,
// as split_sums_kernel does: the same bits, one launch less a call.
template <int WF, int ACT>
__device__ __forceinline__ void fold_tile(const Problem& p, int first, int rows) {
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(p.counters + blockIdx.x, 1) == p.splits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x == 0) p.counters[blockIdx.x] = 0;   // every part has counted: ready for the next call
  const size_t stride = (size_t)p.M * p.N;
  if (p.glu) {   // one thread a (gate, up) pair: gate rows n % 16 < 8, each up row 8 past it
    const int pairs = rows / 2;
    for (int i = threadIdx.x; i < p.M * pairs; i += blockDim.x) {
      const int tok = i / pairs, h = i - tok * pairs, n = first + (h >> 3) * 16 + (h & 7);
      if (n >= p.N) continue;
      const float* base = p.partial + (size_t)tok * p.N + n;
      finish_glu<WF, ACT>(p, tok, n, split_sum(base, stride, p.splits), split_sum(base + 8, stride, p.splits));
    }
    return;
  }
  for (int i = threadIdx.x; i < p.M * rows; i += blockDim.x) {
    const int tok = i / rows, n = first + (i - tok * rows);
    if (n < p.N) finish<WF, ACT>(p, tok, n, split_sum(p.partial + (size_t)tok * p.N + n, stride, p.splits));
  }
}

// splits > 1 past kFoldRows rows: every output's partial sums added in split order and finished, one thread an output
// (a glu pair: gate rows n % 16 < 8, each up row 8 past it), launched after the tiles' kernel as its programmatic
// dependent. A launch of its own there because a tile's last CTA doing it (after a fence, a counter and a barrier, 32
// warps' worth of loads in one CTA) took as long as the products of a narrow matrix: 4 of 10 us for 272 x 8192 at 8
// rows, 33 of 47 us at 64.
template <int WF, int ACT>
__global__ void __launch_bounds__(256) split_sums_kernel(const Problem p) {
  wait_prior();
  launch_next();
  const size_t stride = (size_t)p.M * p.N;
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p.glu) {
    const int pairs = p.N / 16 * 8;
    if (i >= (int64_t)p.M * pairs) return;
    const int tok = (int)(i / pairs), h = (int)(i - (int64_t)tok * pairs), n = (h >> 3) * 16 + (h & 7);
    const float* base = p.partial + (size_t)tok * p.N + n;
    finish_glu<WF, ACT>(p, tok, n, split_sum(base, stride, p.splits), split_sum(base + 8, stride, p.splits));
    return;
  }
  if (i >= (int64_t)p.M * p.N) return;
  const int tok = (int)(i / p.N), n = (int)(i - (int64_t)tok * p.N);
  finish<WF, ACT>(p, tok, n, split_sum(p.partial + (size_t)tok * p.N + n, stride, p.splits));
}

// One CTA: a row tile (warps x 16 R matrix rows, each warp its own) times every token (up to 8 T) over split
// blockIdx.y of K's steps.
template <int WF, int ACT, int R, int T>
// Decode tiles (up to 16 rows) at most 128 registers a thread, so four CTAs of four warps fit a multiprocessor (a few
// percent faster than the compiler's own choice at 1-4 rows); prompt tiles as the compiler likes.
__global__ void __launch_bounds__(kMaxWarps * 32, T <= 2 ? 4 : 1) mma_kernel(const Problem p) {
  constexpr int SUBS = Row<WF>::SUBS, STEP = 128 * SUBS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  const int tile = blockIdx.x, split = blockIdx.y, rows = tile_rows(R, p.warps);
  const int r0 = tile * rows + warp * 16 * R;
  const int steps = (p.K + STEP - 1) / STEP;
  const int s_lo = split * steps / p.splits, s_hi = (split + 1) * steps / p.splits;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(p.x);

  // One accumulator chain a tile (two chains, even and odd MMAs, measured slower: more registers, fewer warps).
  float c[R][T][4];
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[g][t][i] = 0.f;

  // One step's weights in registers; the warps a multiprocessor holds keep the loads in flight (a second set of
  // registers for the next step measured slower: fewer warps fit).
  Row<WF> wa[R], wb[R];
  auto load = [&](int st) {
#pragma unroll
    for (int g = 0; g < R; ++g) {
      wa[g].load(p, min(r0 + 16 * g + gid, p.N - 1), st * STEP, tig);   // a row past N reads row N - 1, writes nothing
      wb[g].load(p, min(r0 + 16 * g + gid + 8, p.N - 1), st * STEP, tig);
    }
  };
  if (s_lo < s_hi) load(s_lo);   // weights do not depend on the previous kernel: read them before waiting for it
  wait_prior();
  for (int st = s_lo; st < s_hi;) {
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      const int kb = st * STEP + 32 * (SUBS * tig + q);
      uint32_t b[T][16];
#pragma unroll
      for (int t = 0; t < T; ++t) act_frags(p, x, 8 * t + gid, kb, kb < p.K, b[t]);
#pragma unroll
      for (int g = 0; g < R; ++g) {
        uint32_t pa[16], pb[16];   // MMA s takes pairs 2 s (values 4 s, + 1) and 2 s + 1 of rows gid and gid + 8
        if constexpr (kSplit<WF>) {   // each MMA twice: the weights' hi parts, then their lo parts
          uint32_t la[16], lb[16];
          wa[g].split_pairs(q, pa, la);
          wb[g].split_pairs(q, pb, lb);
#pragma unroll
          for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int t = 0; t < T; ++t) {
              mma(c[g][t], pa[2 * s], pb[2 * s], pa[2 * s + 1], pb[2 * s + 1], b[t][2 * s], b[t][2 * s + 1]);
              mma(c[g][t], la[2 * s], lb[2 * s], la[2 * s + 1], lb[2 * s + 1], b[t][2 * s], b[t][2 * s + 1]);
            }
        } else {
          wa[g].pairs(q, pa);
          wb[g].pairs(q, pb);
#pragma unroll
          for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int t = 0; t < T; ++t)
              mma(c[g][t], pa[2 * s], pb[2 * s], pa[2 * s + 1], pb[2 * s + 1], b[t][2 * s], b[t][2 * s + 1]);
        }
      }
    }
    if (++st < s_hi) load(st);
  }

  sums_out<WF, ACT, R, T>(p, c, split, r0, gid, tig);
  if (p.splits > 1 && p.fold) fold_tile<WF, ACT>(p, tile * rows, rows);
}

// ---- the staged decode tile (structure decode-tile, knob SW > 0) ----
//
// The decode tile's chains exactly (every MMA with the operands mma_kernel gives it, in its order, the same splits and
// reduce), with the activations of each step staged once a CTA in shared memory by cp.async, three steps in flight
// and one barrier a step, instead of each warp reading its B fragments from global memory: SW warps share a step's
// activations, so the activation reads that grow with the rows leave L2 for shared memory. A step of a token is its
// STEP values in memory order, 16-byte chunk c = 4 (SUBS tig + q) + w (lane quad position tig's sub-step q, values
// 8w .. 8w + 7); the chunk's slot in the token's row XORs its low bits with tig and the token's parity, so the 8 lanes
// of a 16-byte read phase (two tokens, four quad positions) hit 8 bank groups.
constexpr int kStagedBuffers = 3;

template <int SUBS>
__device__ __forceinline__ int staged_slot(int tok, int c) {
  if constexpr (SUBS >= 2) {
    const int tig = c / (4 * SUBS);   // at bit 3 or above
    return c ^ (((tig << 1) | (tok & 1)) & 7);
  } else {
    const int tig = c >> 2;           // bits 2-3: XOR bits 0-1 only
    return c ^ (((tig >> 1) << 1) | (tok & 1));
  }
}

// Three steps of activations a CTA take 24 KB (one MMA column of tokens) or 48 KB (two): four CTAs of four warps a
// multiprocessor at 1 to 8 rows, two at 9 to 16, and so at most 128 or 255 registers a thread.
template <int WF, int ACT, int R, int T, int SW, bool PF>
__global__ void __launch_bounds__(SW * 32, (T <= 1 ? 16 : 8) / SW) staged_kernel(const Problem p) {
  constexpr int SUBS = Row<WF>::SUBS, STEP = 128 * SUBS, CH = STEP / 8, TOK = 8 * T, BUF = TOK * CH;
  __shared__ uint4 xs[kStagedBuffers * BUF];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  const int tile = blockIdx.x, split = blockIdx.y, rows = tile_rows(R, SW);
  const int r0 = tile * rows + warp * 16 * R;
  const int steps = (p.K + STEP - 1) / STEP;
  const int s_lo = split * steps / p.splits, s_hi = (split + 1) * steps / p.splits;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(p.x);

  // Step st's activations of every token of the call (zeros past M and past K, as act_frags gives them).
  auto stage = [&](int st) {
    uint4* buffer = xs + (st % kStagedBuffers) * BUF;
#pragma unroll
    for (int j = 0; j < (BUF + SW * 32 - 1) / (SW * 32); ++j) {
      const int i = threadIdx.x + j * SW * 32;
      if (BUF % (SW * 32) && i >= BUF) break;
      const int tok = i / CH, c = i - tok * CH;
      const int k = st * STEP + 8 * c;
      const bool valid = tok < p.M && k < p.K;   // K is a multiple of 32: a 32-value run is inside or past K whole
      cp_async16(buffer + tok * CH + staged_slot<SUBS>(tok, c), valid ? x + (size_t)tok * p.ldx + k : x, valid);
    }
    cp_commit();
  };

  float c[R][T][4];
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) c[g][t][i] = 0.f;

  auto load = [&](Row<WF>(&a)[R], Row<WF>(&b)[R], int st) {
#pragma unroll
    for (int g = 0; g < R; ++g) {
      a[g].load(p, min(r0 + 16 * g + gid, p.N - 1), st * STEP, tig);
      b[g].load(p, min(r0 + 16 * g + gid + 8, p.N - 1), st * STEP, tig);
    }
  };
  // One step on the weights in (a, b), the next step's weights loaded into (na, nb): before the step's MMAs with PF
  // (two steps of weights in registers, the loads in flight across the MMAs), after them without.
  auto step = [&](int st, Row<WF>(&a)[R], Row<WF>(&b)[R], Row<WF>(&na)[R], Row<WF>(&nb)[R]) {
    if (st + 1 < s_hi) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();   // step st is in; every warp is done with step st - 1, whose buffer step st + 2 takes
    if (st + 2 < s_hi) stage(st + 2);
    if (PF && st + 1 < s_hi) load(na, nb, st + 1);
    const uint4* buffer = xs + (st % kStagedBuffers) * BUF;
#pragma unroll
    for (int q = 0; q < SUBS; ++q) {
      uint32_t bf[T][16];
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int tok = 8 * t + gid;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint4 v = buffer[tok * CH + staged_slot<SUBS>(tok, 4 * (SUBS * tig + q) + w)];
          bf[t][4 * w] = v.x;
          bf[t][4 * w + 1] = v.y;
          bf[t][4 * w + 2] = v.z;
          bf[t][4 * w + 3] = v.w;
        }
      }
#pragma unroll
      for (int g = 0; g < R; ++g) {
        uint32_t pa[16], pb[16];
        if constexpr (kSplit<WF>) {   // the register tile's MMAs: hi, then lo
          uint32_t la[16], lb[16];
          a[g].split_pairs(q, pa, la);
          b[g].split_pairs(q, pb, lb);
#pragma unroll
          for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int t = 0; t < T; ++t) {
              mma(c[g][t], pa[2 * s], pb[2 * s], pa[2 * s + 1], pb[2 * s + 1], bf[t][2 * s], bf[t][2 * s + 1]);
              mma(c[g][t], la[2 * s], lb[2 * s], la[2 * s + 1], lb[2 * s + 1], bf[t][2 * s], bf[t][2 * s + 1]);
            }
        } else {
          a[g].pairs(q, pa);
          b[g].pairs(q, pb);
#pragma unroll
          for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int t = 0; t < T; ++t)
              mma(c[g][t], pa[2 * s], pb[2 * s], pa[2 * s + 1], pb[2 * s + 1], bf[t][2 * s], bf[t][2 * s + 1]);
        }
      }
    }
    if (!PF && st + 1 < s_hi) load(na, nb, st + 1);
  };

  Row<WF> wa[R], wb[R], va[R], vb[R];
  if (s_lo < s_hi) load(wa, wb, s_lo);   // weights do not depend on the previous kernel: read them before waiting
  wait_prior();
  if (s_lo < s_hi) stage(s_lo);
  if (s_lo + 1 < s_hi) stage(s_lo + 1);
  if constexpr (PF) {
    for (int st = s_lo; st < s_hi; st += 2) {   // the two register sets alternate
      step(st, wa, wb, va, vb);
      if (st + 1 < s_hi) step(st + 1, va, vb, wa, wb);
    }
  } else {
    for (int st = s_lo; st < s_hi; ++st) step(st, wa, wb, wa, wb);
  }
  sums_out<WF, ACT, R, T>(p, c, split, r0, gid, tig);
  if (p.splits > 1 && p.fold) fold_tile<WF, ACT>(p, tile * rows, rows);
}

template <int WF, int ACT, int R, int T>
cudaError_t launch(const Problem& p, cudaStream_t stream) {
  const dim3 grid(row_tiles(p.N, R, p.warps), p.splits);
  return launch_kernel(mma_kernel<WF, ACT, R, T>, grid, dim3(32 * p.warps), stream, p);
}

// The staged tile: SW warps a CTA whatever the plan's warps.
template <int WF, int ACT, int R, int T, int SW, bool PF>
cudaError_t launch_staged(const Problem& p, cudaStream_t stream) {
  static_assert(SW >= kMaxWarps, "a staged CTA has at least the plan's warps");
  const dim3 grid(row_tiles(p.N, R, SW), p.splits);
  return launch_kernel(staged_kernel<WF, ACT, R, T, SW, PF>, grid, dim3(32 * SW), stream, p);
}

template <int WF, int ACT, int SW, bool PF>
cudaError_t by_staged(const Problem& p, int T, int R, cudaStream_t stream) {
  if (T == 1)
    return R == 2 ? launch_staged<WF, ACT, 2, 1, SW, PF>(p, stream) : launch_staged<WF, ACT, 1, 1, SW, PF>(p, stream);
  return R == 2 ? launch_staged<WF, ACT, 2, 2, SW, PF>(p, stream) : launch_staged<WF, ACT, 1, 2, SW, PF>(p, stream);
}

// The staged tile's warps for this call and whether it loads weights a step ahead (kernel.json decode-tile's SW and
// SPF, picked per matrix and row count by the build's tuning; SW 0: the register tile): SW + 1 with SPF.
inline int staged_warps(const Problem& p) {
  switch (crit_lookup_decode_tile(p.weights, p.N, p.K, p.M)) {
#define CRIT_DECODE_CONFIG(index, groups, warps, sw, spf) \
  case index:                                                    \
    return sw ? sw + (spf ? 1 : 0) : 0;
    CRIT_CONFIGS_decode_tile(CRIT_DECODE_CONFIG)
#undef CRIT_DECODE_CONFIG
    default: return 0;
  }
}

// Whether the build's tuning holds a configuration of the staged tile (staged_warps' value v) that the table can
// answer for weight format WF (crit_reachable_*): only those are compiled, so a build without them (the defaults')
// holds the register tile alone.
template <int WF, int V>
constexpr bool tuned_staged() {
  bool found = false;
#define CRIT_DECODE_CONFIG(index, groups, warps, sw, spf) \
  found = found || (crit_reachable_decode_tile_weights(index, WF) && (sw ? sw + (spf ? 1 : 0) : 0) == V);
  CRIT_CONFIGS_decode_tile(CRIT_DECODE_CONFIG)
#undef CRIT_DECODE_CONFIG
  return found;
}

// R * T <= 8 keeps a lane's accumulators at 32 registers. The decode tile's order knobs (kernel.json, structure
// decode-tile: groups, warps, splits) are runtime arguments plan() reads from the tuning; SW and SPF (the staged tile,
// up to 16 rows) are the build's per matrix and row count.
template <int WF, int ACT>
cudaError_t tiles(const Problem& p, cudaStream_t stream);

// The tiles' kernel, then with splits > 1 past kFoldRows rows the launch that adds their partial sums (up to
// kFoldRows, the tiles' last CTAs add them: fold_tile).
template <int WF, int ACT>
cudaError_t by_tile(const Problem& given, cudaStream_t stream) {
  Problem p = given;
  p.fold = p.splits > 1 && p.M <= kFoldRows && crit::kcore::switch_on("CRIT_FOLD");
  const cudaError_t e = tiles<WF, ACT>(p, stream);
  if (e != cudaSuccess || p.splits == 1 || p.fold) return e;
  const int64_t outputs = (int64_t)p.M * (p.glu ? p.N / 16 * 8 : p.N);
  return launch_kernel(split_sums_kernel<WF, ACT>, dim3((unsigned)((outputs + 255) / 256)), dim3(256), stream, p);
}

template <int WF, int ACT>
cudaError_t tiles(const Problem& p, cudaStream_t stream) {
  const int T = p.M <= 8 ? 1 : p.M <= 16 ? 2 : p.M <= 32 ? 4 : 8;
  const int R = T <= 4 ? p.groups : 1;
  if (T <= 2) {
    const int sw = staged_warps(p);
    if constexpr (tuned_staged<WF, 4>()) if (sw == 4) return by_staged<WF, ACT, 4, false>(p, T, R, stream);
    if constexpr (tuned_staged<WF, 5>()) if (sw == 5) return by_staged<WF, ACT, 4, true>(p, T, R, stream);
    if constexpr (tuned_staged<WF, 8>()) if (sw == 8) return by_staged<WF, ACT, 8, false>(p, T, R, stream);
    if constexpr (tuned_staged<WF, 9>()) if (sw == 9) return by_staged<WF, ACT, 8, true>(p, T, R, stream);
  }
#ifdef CRIT_SWEEP_BUILD
  // A sweep build calls up to 16 rows (the benches' tune_rows), and compiles nothing more.
  if (T > 2) return cudaErrorInvalidValue;
  return T == 1 ? (R == 2 ? launch<WF, ACT, 2, 1>(p, stream) : launch<WF, ACT, 1, 1>(p, stream))
                : (R == 2 ? launch<WF, ACT, 2, 2>(p, stream) : launch<WF, ACT, 1, 2>(p, stream));
#else
  if (T == 1) return R == 2 ? launch<WF, ACT, 2, 1>(p, stream) : launch<WF, ACT, 1, 1>(p, stream);
  if (T == 2) return R == 2 ? launch<WF, ACT, 2, 2>(p, stream) : launch<WF, ACT, 1, 2>(p, stream);
  if (T == 4) return R == 2 ? launch<WF, ACT, 2, 4>(p, stream) : launch<WF, ACT, 1, 4>(p, stream);
  return launch<WF, ACT, 1, 8>(p, stream);
#endif
}

template <int WF>
int resident_ctas() {
  int n = 0;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mma_kernel<WF, kActBf16, 1, 1>, kMaxWarps * 32, 0) ==
                 cudaSuccess ? n : 0;
}

}  // namespace
}  // namespace crit::kernels::mma_rows
