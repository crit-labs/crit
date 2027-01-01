// Projections of 1 to 64 activation rows on tensor cores, one fixed order a matrix: an NVFP4, FP8, MXFP8, BF16 or INT4
// matrix [N][K] times rows [M][K] of BF16 activations, used as they are (weight only: W4A16, W8A16) or quantized as a
// prompt's activations are (FP8 per row: W8A8; NVFP4 per 16-value block: W4A4), FP32 sums, out [M][N].
//
// The weights are the A operand of an mma.sync m16n8, 16 matrix rows at a time; the activation rows are its B operand,
// 8 at a time. K goes in steps of 256 bytes a matrix row (step_values; 64 bytes on the FP4 MMA), and the steps split
// into `splits` contiguous parts: a sum is one chain of MMAs from zero a split, the splits' chains added in split
// order. That order depends on the matrix alone (its shape, format, activations and `splits`), never on M, the tuning
// or the rows beside it: a row gets the same bits alone, in a decode call or in a prompt's tile. row_tile.cuh's header
// has the kernel's course.
//
// Quantized activations come from a pre-pass that writes them into `scratch`, or each CTA quantizes the rows itself, one
// launch less, where the tuning finds that faster (owns_rows). Nothing allocates and nothing waits for the host: a CUDA
// graph captures a call (calls sharing `scratch` run in stream order).
//
// Weights (codes row major, one row after another):
//   NVFP4  codes [N][K / 2] bytes (element 2i in the low nibble of byte i), scales E4M3 [N][K / 16] (or cuBLASLt's
//          128 x 4 tiled layout: ct > 0 tiles of 4 blocks a row of tiles), row_scale [N] FP32: one over the row's
//          global scale.
//   FP8    codes [N][K] E4M3, row_scale [N] FP32.
//   MXFP8  codes [N][K] E4M3, scales E8M0 [N][K / 32] (2^(e - 127); 255 is NaN).
//   BF16   w [N][K].
//   INT4ZP INT4 with a zero point a group (AWQ, GPTQ in crit's rows: decode-gemv's repack_awq / repack_gptq): codes
//          [N][K / 2] unsigned (element 2i in the low nibble of byte i), scales FP16 [N][K / group], zeros [N][K /
//          group] bytes 0..16. A value (code - zero) * scale does not fit BF16: the decoder gives it as two BF16
//          parts, hi + lo, and each MMA runs twice, hi then lo, so every product is exact. group a multiple of 32
//          dividing K; BF16 activations only.
// Activations: x [M][K] BF16, rows ldx elements apart (16-byte aligned), K a multiple of 32.
//   kActBf16     x as it is.
//   kActFp8Rows  each row r in E4M3 by its own scale s_r = max(amax_r * fp32(1 / 448), 1e-12): q = e4m3(clamp(x / s_r,
//                -448, 448)); out = (sum * row_scale[n]) * s_r.
//   kActNvfp4    each 16-value block in E2M1 under input scale g: block scale b = e4m3(min((amax * fp32(1 / 6)) * g,
//                448)), d = b * fp32(1 / g), code = nearest E2M1 magnitude of x / d (ties to the even code; 0 when d is
//                0), value = e2m1(code) * b; out = (sum * row_scale[n]) * fp32(1 / g).
//   kActFp8Mma, kActNvfp4Mma  the same quantized rows, multiplied as codes on the instructions for them (enum Acts).
//   kActNvfp4Pair, kActFp8Pair  a row as the sum of two quantized rows under one scale s_r of the row, the second the
//                first's error quantized again, both multiplied as codes: out = ((sum1 + u sum2) * row_scale[n]) * s_r,
//                each sum a chain a split of its own. NVFP4 (u = 1): s_r = amax_r * fp32(1 / 2688), a block's scale
//                b = e4m3(amax * fp32(1 / s_r) * fp32(1 / 6)), its codes those of x / (b s_r); the error e, in units of
//                b s_r, in E2M1 again under e4m3(amax(|e| b) * fp32(1 / 6)): within 1 / 36 of a block's largest value. FP8
//                (u = 1 / 16): kActFp8Rows' codes q, then e4m3(16 (x / s_r - q)): 8 significant bits, as BF16 has.
// The quantizers are those of quantize_fp8_rows and quantize_nvfp4 (the same bits as the prompt rows' quantization).
// On mma.m16n8k16 (BF16 operands) every value enters exactly: an E2M1 code times its E4M3 block scale, an E4M3 code
// (times its E8M0 power of two for MXFP8), a BF16 weight; a BF16 activation or its quantized value. Row and input
// scales apply after the sum.
// Epilogues (enum Epilogue): the element-wise function that reads the products next, applied where the tile finishes
// them, one launch less. Each takes every product as it would be stored (rounded to out's type), so an output has the
// bits of the function's own kernel on the stored products.
//   kGlu        an MLP's gate and up projections in one matrix, silu(gate) * up: the matrix's rows hold the gate and up
//               rows interleaved by eights (rows 16 j .. 16 j + 7 are gate rows 8 j .. 8 j + 7, rows 16 j + 8 ..
//               16 j + 15 the up rows of the same eight; interleave_glu() in Python), N a multiple of 16, out
//               [M][N / 2]: the values of an activation product applied to the two projections, to the activation's
//               rounding.
//   kSiluGates  a low-rank mix's activation and gates (fused-norms' silu_gates): with v = product * inverse and
//               g = sigmoid(v), out [M][rank] is g v of the first rank rows, gates [M][N - rank] FP32 g * factor of
//               the others.
//   kStreamSum  a mix's gated sum over its streams (fused-norms' stream_sum): the matrix's rows are `parts` gate rows
//               of N / parts each, out [M][N / parts] is factor times the sum over the streams k, in order, of
//               act(product of part k) x stream k's value (streams [M][parts][N / parts] BF16).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace crit::kernels::mma_rows {

constexpr int kMaxRows = 64;     // activation rows a call takes
constexpr int kColumn = 8;       // activation rows an MMA takes, its B operand: a column of a CTA
constexpr int kMaxSplits = 32;
constexpr int kStep = 32;        // K is a multiple of it (a lane's sub-step)
#ifndef CRIT_MMA_LANE_BYTES
#define CRIT_MMA_LANE_BYTES 64
#endif
constexpr int kLaneBytes = CRIT_MMA_LANE_BYTES;   // a matrix row's contiguous bytes a lane reads a step

enum Weights : int { kNvfp4 = 0, kFp8 = 1, kMxfp8 = 2, kBf16 = 3, kInt4Zp = 4 };
// The rows as codes on their own tensor-core instruction, an order of its own:
//   kActNvfp4Mma  kActNvfp4's on the block-scaled FP4 MMA (E2M1 x E2M1 with each operand's UE4M3 scale per 16 along K):
//                 NVFP4 weights with blocked scales, K a multiple of 128, where fp4_mma().
//   kActFp8Mma    kActFp8Rows' on the E4M3 MMA: FP8 weights, where fp8_mma().
//   kActNvfp4Pair NVFP4 weights with blocked scales on the FP4 MMA (as kActNvfp4Mma), kActFp8Pair FP8 weights on the
//                 E4M3 MMA, K a multiple of 64, where fp8_pair(): two code rows an activation row, side by side in the
//                 MMA's B operand, so that one lane holds both sums of an output.
enum Acts : int { kActBf16 = 0, kActFp8Rows = 1, kActNvfp4 = 2, kActNvfp4Mma = 3, kActFp8Mma = 4, kActNvfp4Pair = 5,
                  kActFp8Pair = 6 };
// The code rows an activation row takes.
__host__ __device__ constexpr int terms_of(int acts) { return acts == kActNvfp4Pair || acts == kActFp8Pair ? 2 : 1; }
// The acts the code tiles run (code_tile.cuh, code_prompt.cuh), and the values of K a step of them covers: 64 bytes of
// a weight row, two MMAs.
__host__ __device__ constexpr bool on_code_tile(int acts) {
  return acts == kActNvfp4Mma || acts == kActNvfp4Pair || acts == kActFp8Pair;
}
__host__ __device__ constexpr int code_step(int weights) { return weights == kNvfp4 ? 128 : 64; }
enum Out : int { kOutF32 = 0, kOutBf16 = 1, kOutF16 = 2 };
enum Epilogue : int { kPlain = 0, kGlu = 1, kSiluGates = 2, kStreamSum = 3 };
constexpr int kMaxParts = 4;     // matrix rows an output takes at most: kGlu 2, kStreamSum 2 or 4 (a tile holds them all)

// K values a step covers on the BF16 MMA (4 x kLaneBytes of a matrix row): part of the sums' order.
__host__ __device__ constexpr int step_values(int weights) {
  return 4 * kLaneBytes * (weights == kNvfp4 || weights == kInt4Zp ? 2 : 1) / (weights == kBf16 ? 2 : 1);
}
// Bytes of `scratch` a call's quantized activations take: their values in BF16 (kActFp8Rows, kActNvfp4) or codes
// (kActFp8Mma), then the rows' scales; for kActNvfp4Mma codes [M][K / 2], then blocked scales of rows padded to 128; for
// the pairs their 2 M code rows so, then the rows' scales.
inline std::size_t scratch_bytes(int M, int K, int acts) {
  const std::size_t half = (std::size_t)M * K / 2, rows = (std::size_t)M;
  auto whole = [](std::size_t bytes) { return (bytes + 15) / 16 * 16; };
  if (acts == kActBf16) return 0;
  auto blocks = [K](std::size_t n) { return (n + 127) / 128 * 128 * ((K / 16 + 3) / 4 * 4); };
  if (acts == kActNvfp4Mma) return whole(half) + blocks(rows);
  if (acts == kActNvfp4Pair) return whole(2 * half) + blocks(2 * rows) + rows * 4;
  if (acts == kActFp8Pair) return whole(4 * half) + rows * 4;
  return whole(half * (acts == kActFp8Mma ? 2 : 4)) + rows * 4;
}

struct Problem {
  const void* x = nullptr;
  int64_t ldx = 0;
  const std::uint8_t* w = nullptr;
  const std::uint8_t* scales = nullptr;
  const float* row_scale = nullptr;
  float input_scale = 1.f, input_rcp = 1.f;   // kActNvfp4: g and fp32(1 / g)
  void* out = nullptr;
  int64_t ldo = 0;
  int out_kind = kOutF32;
  int M = 0, N = 0, K = 0;
  int weights = kNvfp4, acts = kActBf16;
  int ct = 0;            // blocked NVFP4 scales (> 0) or row major (0)
  int splits = 1;        // contiguous parts of K's steps: the sums' order, fixed per matrix (one that has no step
                         // changes no sum: a chain never ends at -0)
  int groups = 1;        // the row tile's 16-row groups of matrix rows a CTA (set by its launch)
  std::uint8_t* scratch = nullptr;   // quantized activations: scratch_bytes(M, K, acts), 16-byte aligned
  float* partial = nullptr;          // the prompt tile's partial sums, its splits in several CTAs ...
  std::size_t partial_size = 0;      // ... FP32 elements `partial` holds (0: a tile's splits in one CTA)
  int* counters = nullptr;           // ... and a counter a tile, zeros (left zero) ...
  int counter_count = 0;             // ... as many as `counters` holds
  const float* act_scale = nullptr;  // the FP8 row scales: the pre-pass's (in scratch), or the caller's (quantized)
  const std::uint8_t* act_blocks = nullptr;   // kActNvfp4Mma's block scales, in the blocked layout (the pre-pass's)
  bool quantized = false;            // x holds the rows as their quantizer gives them: each value in BF16, or for
                                     // kActFp8Mma and the code tiles' acts the codes (ldx bytes a row, a pair's two code
                                     // rows one after the other), and act_scale the FP8 rows' and pairs' scales [M].
                                     // The pre-pass's, or the caller's FP8 rows (no scratch then)
  const std::uint8_t* zeros = nullptr;   // kInt4Zp: zero points [N][K / group]
  int group = 0;                         // kInt4Zp: inputs a scale and zero point cover
  int epilogue = kPlain;                 // what the products go through before out (above)
  int parts = 1;                         // matrix rows an output takes: kGlu 2, kStreamSum its streams
  float factor = 1.f;                    // kSiluGates: the gates'; kStreamSum: the sum's
  float inverse = 1.f;                   // kSiluGates: fp32(1 / divisor)
  int rank = 0;                          // kSiluGates: the matrix rows whose outputs are activations
  float* gates = nullptr;                // kSiluGates: [M][N - rank]
  const void* streams = nullptr;         // kStreamSum: BF16, stream k's value d of row r at r ld_token + k ld_stream + d
  int64_t ld_token = 0, ld_stream = 0;
  int gate_act = 0;                      // kStreamSum: act (crit_kcore/epilogue.cuh's triton::Act)
};

// A call of 1 to kMaxRows rows on the row tile, or one of more than 16 on the prompt tile (enqueue_prompt() below, the
// same bits) where the tuning finds that faster (the knob COLS).
cudaError_t enqueue(const Problem& p, cudaStream_t stream);
// Whether enqueue() quantizes this call's rows in the tile's own launch, without a pre-pass (the tuning's knob READS,
// where a CTA's shared memory holds the rows; CRIT_OWN 0: never). The bits are the pre-pass's.
bool owns_rows(const Problem& p);
// The quantized activations' pre-pass of a call (acts other than kActBf16) into p.scratch, and p to its rows
// (p.quantized): kActFp8Rows and kActNvfp4 their values (BF16, exact), kActFp8Mma the codes [M][K] and scales [M],
// kActNvfp4Mma the codes [M][K / 2] and blocked scales. Nothing for kActBf16, and nothing for rows the caller quantized.
cudaError_t prepass(Problem& p, cudaStream_t stream);

// Whether this build multiplies kActFp8Mma and kActNvfp4Mma on the current device: the code for its architecture has the
// instruction.
bool fp8_mma();
bool fp4_mma();
bool fp8_pair();   // kActFp8Pair (kActNvfp4Pair runs where fp4_mma())

// The activations' quantizers alone, for a provider's GEMM on the same activations (prompt rows):
// FP8 rows: q [M][K] E4M3 bytes, scale [M] FP32, as kActFp8Rows. NVFP4: codes [M][K / 2] (two per byte, low nibble
// first), block scales E4M3 in cuBLASLt's 128 x 4 tiled layout ([ceil(M / 128) * 128][ceil(K / 64) * 4], zero padded:
// the padding is written too, unless `padded` is false, for a reader of the M rows alone), as kActNvfp4. x [M][K] BF16
// (K a multiple of 16; FP8 rows: any K), any M.
cudaError_t enqueue_quantize_fp8_rows(const void* x, int64_t ldx, int M, int K, std::uint8_t* q, int64_t ldq,
                                      float* scale, cudaStream_t stream);
cudaError_t enqueue_quantize_nvfp4(const void* x, int64_t ldx, int M, int K, float input_scale, float input_rcp,
                                   std::uint8_t* codes, std::uint8_t* blocked_scales, cudaStream_t stream,
                                   bool padded = true);
// NVFP4 rows each under an input scale of its own, 6 * 448 over the row's largest |value|: row_scale [M] FP32 is one over
// it, which the row's products are multiplied by (for weight-only matrices, which carry no input scale).
cudaError_t enqueue_quantize_nvfp4_rows(const void* x, int64_t ldx, int M, int K, std::uint8_t* codes,
                                        std::uint8_t* blocked_scales, float* row_scale, cudaStream_t stream);

// The prompt tile (prompt_tile.cu): out [M][N] for any number of activation rows M >= 1, every element with the bits
// enqueue() gives it at any row count (the same Problem: weights, scales, acts, splits; not for kActFp8Mma, whose
// prompt rows a GEMM of its own takes), each decoded weight reused for kPromptTokens rows a CTA. Quantized activations
// take scratch_bytes(M, K, acts) of scratch, as enqueue()'s pre-pass does. With splits > 1, `partial` (partial_size FP32
// elements) and `counters` (counter_count zeros, left zero) let a tile's splits run in several CTAs (the same additions
// in the same order); without them, or where they are too small, a CTA runs all of its tile's splits.
constexpr int kPromptTokens = 64;   // activation rows a prompt-tile CTA takes, untuned (knob PT)
cudaError_t enqueue_prompt(const Problem& p, cudaStream_t stream);
// Whether enqueue_prompt() takes a call that enqueue() takes, and runs its splits side by side: not kActFp8Mma's, no
// epilogue but kGlu, partial sums where there are splits to add, and on the FP4 MMA scales on 16-byte addresses and a step
// of K a split or more.
bool prompt_tile_takes(const Problem& p);
// The CTAs enqueue_prompt() launches for the projection of p (its pre-pass not counted; 0 for an invalid problem).
int prompt_ctas(const Problem& p);

}  // namespace crit::kernels::mma_rows
