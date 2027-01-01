// mma-rows' row tile: the kernel of 1 to 64 activation rows (mma_rows.h, enqueue), for every weight format and each of the
// three tensor-core instructions a build may have.
//
// A CTA takes a tile of matrix rows (16 x Problem::groups) over the whole of K and COLS columns of 8 activation rows, so
// the parts of a sum meet in its shared memory: nothing of an output goes through L2, another CTA or a second launch. Its
// course:
//   - before it waits for the kernel ahead, what no kernel of a run writes: its first steps of weights and its rows'
//     scales, in flight while that kernel ends;
//   - the activations: the caller's rows or a pre-pass's where they lie, or the CTA's own copy of them in shared
//     memory, quantized on the way where the activations are (Reads);
//   - the products: a warp a split of K of a group of 16 matrix rows (several splits one after another where the CTA has
//     fewer warps than splits), each split one chain of MMAs from zero, whose sums it leaves in shared memory;
//   - a barrier, then a thread an output: the splits added in order, the scales, the function that reads the product
//     (Epilogue), the store.
// The chains and the order they are added in are the matrix's (Problem::splits). The tile's rows and columns, the steps of
// weights loaded together, how the rows are read and the rows beside a row change no bit of it.
//
// An arithmetic F (Fp8Mma in fp8_mma.cu, CodeMma in code_tile.cuh, Bf16Mma in bf16_mma.cuh) gives
//   TERMS, SECOND the rows of the B operand an activation row takes, side by side (a column then holds kColumn / TERMS
//                 activation rows), and what the second's sum counts for beside the first's
//   STEP          the values of K a step covers
//   hoist(cols), OWNS  untuned: the steps of weights a warp of a CTA of so many columns loads together, and whether a CTA
//                 ever quantizes its rows itself (owns)
//   RUNS          untuned (launch_columns): the runs of a row, 64 bytes each, a lane's MMAs take with one load of
//                 weights, 1 too where those MMAs take longer than the loads
//   row_bytes(p)  the bytes of a matrix row's weights
//   ROW_SCALED    whether the matrix has a scale a row (Problem::row_scale)
//   makes_scales  whether the activation rows the CTA makes itself get a scale each
//   Weights       a lane's weights of a step, its two matrix rows': load(p, at, st, tig, here), zeros unless `here`
//   Rows<READS>   the CTA's activation rows: with kOwn bytes(p) of shared memory filled by make(p, scale, inverse) (the
//                 rows' scales and their reciprocals, where makes_scales), and multiply(c, w, p, st, lane), a step's MMAs
//                 into the warp's accumulators, four a column
#pragma once
#include <algorithm>

#include "tile_parts.cuh"

#include "crit_kcore/device.cuh"
#include "crit_kcore/epilogue.cuh"

namespace crit::kernels::mma_rows {
namespace {

constexpr int kTileWarps = 16;   // the most warps of a CTA: a whole multiprocessor's at 128 registers a thread
constexpr int kTileRows = 128;   // the most matrix rows of a CTA (knob TILE)
constexpr int kTiles = 32;       // the CTAs a column's matrix rows spread over at least, untuned
constexpr int kSpread = 3;       // the CTAs a multiprocessor a large matrix's rows spread over, untuned (tile)
constexpr int kPromptColumns = kPromptTokens / kColumn;   // the columns of the prompt tile's CTA
// The most K values of quantized rows (activation rows x K) a CTA makes itself, and the largest matrix it does so for (its
// weights' bytes), untuned: past that the launch saved is lost in the product's own time.
constexpr int64_t kOwnValues = 32 << 10, kOwnMatrix = 96 << 20;
constexpr int kRunRows = 4, kExchange = 256;   // untuned: past which a CTA of one column reads kLines (launch_columns)
// The most dynamic shared memory of a CTA: what every device from 8.0 on gives one (99 KB) less the static variables.
constexpr size_t kTileShared = 96 << 10;

// How a CTA's warps read its activation rows (knob READS; 0 the rules of owns and launch_columns): where they lie, each
// lane 64 bytes in a run (kRuns) or the four lanes of a quad a cache line together, whose pieces they then exchange
// (kLines: fewer lines a load, twelve shuffles more); or from the CTA's own copy in shared memory (kOwn).
enum Reads { kUntuned, kRuns, kOwn, kLines };

// The matrix row a tile's row i holds: row i, or with the parts of an output N / parts matrix rows apart (kStreamSum)
// the parts' rows by eights, so that a tile of a multiple of 8 parts rows holds every part of its outputs. (kGlu's
// matrix is stored in that order.)
__device__ __forceinline__ int matrix_row(const Problem& p, int i) {
  if (p.epilogue != kStreamSum) return i;
  const int block = i >> 3;
  return block % p.parts * (p.N / p.parts) + block / p.parts * 8 + (i & 7);
}

// Where chunk c (16 bytes) of activation row tok lies in the row's shared memory, a lane reading SPAN chunks of a step in
// a run: the chunk's low bits XORed with the lane's quad position and the row's parity, so that the eight lanes of a
// phase of a warp's 16-byte loads (two rows, four quad positions) read eight different groups of four banks.
template <int SPAN>
__host__ __device__ __forceinline__ constexpr int chunk_slot(int tok, int c) {
  return c ^ ((SPAN >= 8 ? (c / SPAN & 3) << 1 : (c / SPAN >> 1 & 1) << 1) | (tok & 1));
}

// The sums of a CTA's chains in shared memory: split s, group g, column n, lane l at [s][g][n][l], an MMA's four
// accumulators (c0, c1: tile row 16 g + gid, the column's activation rows 2 tig and 2 tig + 1; c2, c3: the row 8 on).
template <int COLS>
struct Sums {
  float4* at;
  int split;   // the accumulators of a split
  __host__ __device__ static size_t bytes(const Problem& p) {
    return (size_t)p.splits * p.groups * COLS * 32 * sizeof(float4);
  }
  __device__ __forceinline__ Sums(const Problem& p, void* smem)
      : at(static_cast<float4*>(smem)), split(p.groups * COLS * 32) {}
  __device__ __forceinline__ void put(int s, int g, int lane, const float (&c)[COLS][4]) const {
#pragma unroll
    for (int n = 0; n < COLS; ++n)
      at[s * split + (g * COLS + n) * 32 + lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
  }
  // Tile row r's sum for activation row tok: its splits added in order, the loads of eight in flight before their
  // additions.
  __device__ __forceinline__ float total(const Problem& p, int r, int tok) const {
    const int n = tok / kColumn, row = tok % kColumn;
    const float* v = reinterpret_cast<const float*>(at + ((r >> 4) * COLS + n) * 32 + (r & 7) * 4 + (row >> 1)) +
                     ((r >> 3) & 1) * 2 + (row & 1);
    float sum = *v;
    for (int s = 1; s < p.splits; s += 8) {
      float next[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) next[j] = s + j < p.splits ? v[(s + j) * split * 4] : 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (s + j < p.splits) sum += next[j];
    }
    return sum;
  }
};

// Output d of activation row tok from the products of its parts: value(k) gives part k's as out's type holds it, so the
// output has the bits of its function applied to the stored products.
template <class Value>
__device__ __forceinline__ void finish_output(const Problem& p, int tok, int d, Value&& value) {
  float stream[kMaxParts], total = 0.f, before = 0.f, v = 0.f;
  if (p.epilogue == kStreamSum) {   // the streams' values, their loads in flight together
    const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(p.streams) + (size_t)tok * p.ld_token + d;
#pragma unroll
    for (int k = 0; k < kMaxParts; ++k)
      stream[k] = k < p.parts ? __bfloat162float(__ldg(x + (size_t)k * p.ld_stream)) : 0.f;
  }
#pragma unroll 1
  for (int k = 0; k < p.parts; ++k) {
    before = v;
    v = value(k);
    if (p.epilogue == kStreamSum) {
      total = crit::kcore::triton::stream_term(total, v, stream[0], p.gate_act);
#pragma unroll
      for (int j = 1; j < kMaxParts; ++j) stream[j - 1] = stream[j];
    }
  }
  if (p.epilogue == kStreamSum) {
    v = __fmul_rn(total, p.factor);
  } else if (p.epilogue == kGlu) {
    v = glu(before, v);
  } else if (p.epilogue == kSiluGates) {
    v = __fmul_rn(v, p.inverse);
    const float gate = crit::kcore::triton::sigmoid(v);
    if (d >= p.rank) {
      p.gates[(size_t)tok * (p.N - p.rank) + d - p.rank] = __fmul_rn(gate, p.factor);
      return;
    }
    v = __fmul_rn(gate, v);
  }
  store_out(p, (size_t)tok * p.ldo + d, v);
}

// The outputs of a CTA's tile, a thread each.
template <class F, int COLS>
__device__ __forceinline__ void finish(const Problem& p, const Sums<COLS>& sums, const float* row_scale,
                                       const float* act_scale) {
  const int outputs = 16 * p.groups / p.parts, first = blockIdx.y * outputs, all = p.N / p.parts;
  for (int i = threadIdx.x; i < p.M * outputs; i += blockDim.x) {
    const int tok = i / outputs, e = i - tok * outputs;
    if (first + e >= all) continue;
    finish_output(p, tok, first + e, [&](int k) {
      const int r = ((e >> 3) * p.parts + k) * 8 + (e & 7);
      float sum = sums.total(p, r, tok * F::TERMS);
      if constexpr (F::TERMS == 2) sum += F::SECOND * sums.total(p, r, tok * 2 + 1);
      return out_rounded(p, scaled(p, sum, row_scale[r], act_scale[tok]));
    });
  }
}

// U: the steps of weights a warp loads together (knob HOIST). The grid: COLS columns of activation rows by a tile.
template <class F, int U, Reads READS, int COLS>
__global__ void __launch_bounds__(32 * kTileWarps, 1) row_kernel(const Problem call) {
  constexpr int kActs = COLS * kColumn / F::TERMS;
  extern __shared__ __align__(16) unsigned char row_smem[];
  __shared__ float row_scale[kTileRows], act_scale[kActs], act_inverse[kActs];
  const Problem p = rows_of(call, blockIdx.x, kActs);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  const int team = (blockDim.x >> 5) / p.groups, group = warp / team, member = warp - group * team;
  const int rows = 16 * p.groups, first = blockIdx.y * rows, steps = (p.K + F::STEP - 1) / F::STEP;
  const int from = member * p.splits / team, to = (member + 1) * p.splits / team;   // the warp's splits of K ...
  const int lo = from * steps / p.splits, hi = to * steps / p.splits;               // ... and their steps
  const Sums<COLS> sums(p, row_smem);
  typename F::template Rows<READS> x(p, row_smem + Sums<COLS>::bytes(p));

  // A lane's matrix rows, gid and gid + 8 of its group (a row past N reads row N - 1's weights and writes nothing).
  const int at[2] = {matrix_row(p, min(first + 16 * group + gid, p.N - 1)),
                     matrix_row(p, min(first + 16 * group + gid + 8, p.N - 1))};
  typename F::Weights w[U];
  auto load = [&](int st) {
#pragma unroll
    for (int u = 0; u < U; ++u) w[u].load(p, at, st + u, tig, st + u < hi);
  };
  load(lo);
  float scale = 1.f;
  if (F::ROW_SCALED && threadIdx.x < rows)
    scale = __ldg(p.row_scale + matrix_row(p, min(first + (int)threadIdx.x, p.N - 1)));
  const bool makes_scales = READS == kOwn && F::makes_scales(p);
  if (threadIdx.x < kActs) act_scale[threadIdx.x] = 0.f;
  if (makes_scales) __syncthreads();
  griddep_start();
  if (!makes_scales && threadIdx.x < kActs)
    act_scale[threadIdx.x] = p.act_scale && threadIdx.x < p.M ? p.act_scale[threadIdx.x] : 1.f;
  x.make(p, act_scale, act_inverse);

  float c[COLS][4] = {};
  int split = from, end = (from + 1) * steps / p.splits;   // the chain's split, and the step it ends before
  for (int st0 = lo; st0 < hi; st0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st = st0 + u;
      if (st >= hi) break;
      x.multiply(c, w[u], p, st, lane);
      if (st + 1 == end) {
        sums.put(split, group, lane, c);
#pragma unroll
        for (int n = 0; n < COLS; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
        ++split;
        end = (split + 1) * steps / p.splits;
      }
    }
    if (st0 + U < hi) load(st0 + U);
  }
  if (threadIdx.x < rows) row_scale[threadIdx.x] = scale;
  __syncthreads();
  finish<F>(rows_of(call, blockIdx.x, kActs), sums, row_scale, act_scale);   // its own copy: the products' registers hold none
}

template <class F, Reads READS, int COLS>
size_t shared_bytes(const Problem& p) {
  return Sums<COLS>::bytes(p) + F::template Rows<READS>::bytes(rows_of(p, 0, COLS * kColumn / F::TERMS));
}

// The matrix's splits as this instruction's steps cut them: a split has a step at least (Problem::splits).
template <class F>
int splits_of(const Problem& p) {
  return std::min(p.splits, (p.K + F::STEP - 1) / F::STEP);
}

// The call's tile: the matrix rows the tuning picked (knob TILE), or where it picked none (0) as many as leave kTiles
// CTAs while each split of each group has a warp of its own, and no fewer than leave a CTA a multiprocessor. Where the
// chains fill half of the GPU or more and a CTA makes no rows (which each would make again), only as many as leave
// kSpread CTAs a multiprocessor, so that the work spreads evenly. At least the rows that hold the parts of an output, at
// most those a CTA has shared memory for. Whether it fits.
template <class F, Reads READS, int COLS>
bool tile(Problem& p, int rows) {
  p.splits = splits_of<F>(p);
  const int all = (p.N + 15) / 16, least = std::max(1, p.parts / 2), held = crit::kcore::multiprocessors();
  int picked = rows ? rows / 16 : std::max(std::min((all + kTiles - 1) / kTiles, kTileWarps / p.splits),
                                           (all + held - 1) / held);
  const int64_t chains = (int64_t)all * p.splits * ((p.M * F::TERMS + kColumn - 1) / kColumn);
  if (!rows && READS != kOwn && COLS == 1 && 2 * chains >= (int64_t)kTileWarps * held)
    picked = std::min(picked, std::max(1, all / (kSpread * held)));
  p.groups = std::max(least, std::min(picked, kTileRows / 16) / least * least);
  while (p.groups > least && shared_bytes<F, READS, COLS>(p) > kTileShared) p.groups -= least;
  return shared_bytes<F, READS, COLS>(p) <= kTileShared;
}

// The columns of activation rows a CTA of the call takes, `given` the tuning's (knob COLS): one or two on this tile, or a
// call of more than two on the prompt tile, where it takes the call. Untuned (0) as many as there are, so that a weight
// read and decoded once serves every row it can, where the GPU has no warp for every split of every column at once; else
// one, a CTA a column at work side by side.
inline int columns(const Problem& p, int given) {
  const int all = (p.M * terms_of(p.acts) + kColumn - 1) / kColumn;
  if (all < 2) return 1;
  const int64_t chains = (int64_t)((p.N + 15) / 16) * p.splits * all;
  const int picked = given ? given : chains > (int64_t)kTileWarps * crit::kcore::multiprocessors() ? kPromptColumns : 1;
  return picked > 2 && (all == 2 || !prompt_tile_takes(p)) ? 2 : picked;
}

// Whether the tiles make the call's activation rows themselves (the tuning's knob READS: kOwn always, kUntuned
// quantized rows of kOwnValues against a matrix of kOwnMatrix at most, else never; CRIT_OWN 0: never): rows the caller
// has not made, where a CTA's shared memory holds them.
template <class F>
bool owns(const Problem& given, int rows, int reads, int cols) {
  Problem p = given;
  const int taken = columns(p, cols);
  const bool untuned = F::OWNS && p.acts != kActBf16 && (int64_t)p.M * p.K <= kOwnValues &&
                       F::row_bytes(p) * p.N <= kOwnMatrix;
  return !p.quantized && taken <= 2 && (reads == kOwn || (reads == kUntuned && untuned)) &&
         (taken > 1 ? tile<F, kOwn, 2>(p, rows) : tile<F, kOwn, 1>(p, rows)) && crit::kcore::switch_on("CRIT_OWN");
}

template <class F, int U, Reads READS, int COLS>
cudaError_t launch_tile(Problem p, int rows, cudaStream_t stream) {
  if (!tile<F, READS, COLS>(p, rows)) return cudaErrorInvalidValue;
  const auto kernel = row_kernel<F, U, READS, COLS>;
  static crit::kcore::PerDevice<cudaError_t> optin;
  const cudaError_t e = crit::kcore::shared_memory_optin(optin, kernel, kTileShared);
  if (e != cudaSuccess) return e;
  constexpr int kActs = COLS * kColumn / F::TERMS;
  const dim3 grid((p.M + kActs - 1) / kActs, (p.N + 16 * p.groups - 1) / (16 * p.groups));
  // A warp a split of a group; while the GPU holds every CTA, as many more as finish two outputs a thread and hold in
  // their registers the rows the CTA quantizes (quantize_fp8 reads them twice else).
  int team = std::min(p.splits, kTileWarps / p.groups);
  const int rows_here = std::min(p.M, kActs), outputs = rows_here * 16 * p.groups / p.parts;
  const int wanted = std::max((outputs + 63) / 64, READS == kOwn && F::makes_scales(p) ? fp8_warps(rows_here, p.K) : 0);
  const int more = std::min(kTileWarps / p.groups, (wanted + p.groups - 1) / p.groups);
  if (more > team && (int64_t)grid.x * grid.y * p.groups * more <= (int64_t)kTileWarps * crit::kcore::multiprocessors())
    team = more;
  const int warps = p.groups * team;
  return crit::kcore::launch_programmatic(kernel, grid, dim3(32 * warps), shared_bytes<F, READS, COLS>(p), stream, p);
}

// The call on CTAs of COLS columns (columns), their rows read as READS says. Untuned, where they lie: a run a lane, or
// where a load of weights takes several runs (F::RUNS), which then lie a cache line or more apart from lane to lane, a
// line a quad as soon as L1 has too many of them to deliver. It has the more, the more rows and splits a CTA reads side
// by side and the more runs come to a load of weights, and the more of those, the less an exchange holds up the next
// weights: in CTAs of two columns, and in those of one from kExchange of rows x splits x RUNS^2 on, past kRunRows rows.
template <class F, int HOIST, Reads READS, int COLS>
cudaError_t launch_columns(const Problem& p, int rows, cudaStream_t stream) {
  constexpr Reads kReads = READS != kUntuned ? READS : F::RUNS > 1 ? kLines : kRuns;
  if constexpr (COLS != 1)
    if (columns(p, COLS) > 1) return launch_tile<F, HOIST ? HOIST : F::hoist(2), kReads, 2>(p, rows, stream);
  if constexpr (READS == kUntuned && kReads == kLines) {
    const int here = std::min(p.M, kColumn);
    if (here <= kRunRows || here * splits_of<F>(p) * F::RUNS * F::RUNS < kExchange)
      return launch_tile<F, HOIST ? HOIST : F::hoist(1), kRuns, 1>(p, rows, stream);
  }
  return launch_tile<F, HOIST ? HOIST : F::hoist(1), kReads, 1>(p, rows, stream);
}

// A call on the tuning's pick (TILE, HOIST, READS, COLS), its pre-pass first where it takes one.
template <class F, int HOIST, int READS, int COLS>
cudaError_t decode(Problem p, int rows, cudaStream_t stream) {
  if (columns(p, COLS) > 2) return enqueue_prompt(p, stream);
  if constexpr (READS == kOwn || (READS == kUntuned && F::OWNS))
    if (owns<F>(p, rows, READS, COLS)) return launch_columns<F, HOIST, kOwn, COLS>(p, rows, stream);
  if (const cudaError_t e = prepass(p, stream); e != cudaSuccess) return e;
  return launch_columns<F, HOIST, READS == kOwn ? kUntuned : Reads(READS), COLS>(p, rows, stream);
}

}  // namespace
}  // namespace crit::kernels::mma_rows
