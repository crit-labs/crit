#pragma once

#include <optional>

#include "crit_kcore/torch.cuh"

// out [M][N] (FP32, BF16 or FP16) = x [M][K] (M 1..64, BF16) times the matrix w (weights: 0 NVFP4 codes [N][K / 2]
// with E4M3 block scales and row_scale = one over each row's global scale; 1 FP8 E4M3 [N][K] with row_scale; 2 MXFP8
// E4M3 [N][K] with E8M0 scales [N][K / 32]; 3 BF16 [N][K]); acts: 0 x as it is, 1 x quantized per row to E4M3 (FP8
// weights), 2 x quantized per 16-value block to NVFP4 under input_scale (NVFP4 weights), 3 and 4 the rows of 2 and 1
// as codes on the FP4 and the FP8 MMA. blocked: NVFP4 scales in cuBLASLt's 128 x 4 tiled layout. splits (1..32):
// contiguous parts of K, the sums' order. Quantized activations take scratch (scratch_bytes). INT4 weights (4) take
// FP16 scales and uint8 zeros [N][K / group]. act_scale (FP32 [M], acts 1 and 4): x holds the rows already quantized,
// each E4M3 value in BF16 (acts 4: their bytes), and act_scale their scales, as the pre-pass would write them: no
// pre-pass and no scratch, the same bits (mm_prompt takes it with acts 1 too). epilogue (mma_rows.h's enum): 1 glu,
// interleaved gate and up rows, out [M][N / 2] = silu(gate) * up; 2 silu_gates, out [M][rank] and gates [M][N - rank]
// FP32 with inverse and factor; 3 stream_sum, out [M][N / parts] the sum over streams [M][parts][N / parts] under act
// gate_act of the products, times factor. partial and counters: mm_prompt's, for the calls of more than 16 rows that the
// tuning gives its tile.
void mm_rows(const torch::Tensor& x, const torch::Tensor& w, const std::optional<torch::Tensor>& scales,
             const std::optional<torch::Tensor>& row_scale, int64_t weights, int64_t acts, double input_scale,
             bool blocked, int64_t splits, const std::optional<torch::Tensor>& scratch, torch::Tensor& out,
             const std::optional<torch::Tensor>& zeros, int64_t group,
             const std::optional<torch::Tensor>& act_scale, int64_t epilogue, int64_t parts, int64_t rank,
             double inverse, double factor, const std::optional<torch::Tensor>& gates,
             const std::optional<torch::Tensor>& streams, int64_t gate_act,
             const std::optional<torch::Tensor>& partial, const std::optional<torch::Tensor>& counters);
// Whether mm_rows quantizes m rows for an n x k matrix inside its tile's launch, without a pre-pass (mma_rows.h's
// owns_rows): this build's tuning for the matrix and row count.
bool owns_rows(int64_t m, int64_t n, int64_t k, int64_t weights, int64_t acts, int64_t splits);
// q [M][K] E4M3 bytes and scale [M] FP32: x [M][K] BF16 quantized per row as mm_rows' acts 1.
void quantize_fp8_rows(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& scale);
// codes [M][K / 2] bytes and scales E4M3 bytes in cuBLASLt's 128 x 4 tiled layout: x [M][K] BF16 quantized per
// 16-value block under input_scale as mm_rows' acts 2.
void quantize_nvfp4(const torch::Tensor& x, double input_scale, torch::Tensor& codes, torch::Tensor& scales);
void quantize_nvfp4_rows(const torch::Tensor& x, torch::Tensor& codes, torch::Tensor& scales, torch::Tensor& row_scale);
// K values one step of mm_rows covers for `weights` (the plan's splits are of steps).
int64_t step_values(int64_t weights);
// Whether this build multiplies activations 3 (NVFP4 on the FP4 MMA) and 4 (FP8 rows on the FP8 MMA) on like's device.
bool fp4_mma(const torch::Tensor& like);
bool fp8_mma(const torch::Tensor& like);
bool fp8_pair(const torch::Tensor& like);
// Scratch bytes `rows` rows of K take with these activations.
int64_t scratch_bytes(int64_t rows, int64_t k, int64_t acts);
// out [M][N] for any number of rows M >= 1, each element with mm_rows' bits for the same matrix, activations and
// splits (the prompt tile: each decoded weight reused for 64 rows a CTA; not for activations 4). Quantized activations
// take scratch (scratch_bytes). partial (FP32) and counters (int32 zeros, left zero), given together, let a tile's
// splits run in several CTAs where they hold the partial sums (the same bits; without them a CTA runs every split).
void mm_prompt(const torch::Tensor& x, const torch::Tensor& w, const std::optional<torch::Tensor>& scales,
               const std::optional<torch::Tensor>& row_scale, int64_t weights, int64_t acts, double input_scale,
               bool blocked, int64_t splits, const std::optional<torch::Tensor>& scratch, torch::Tensor& out,
               const std::optional<torch::Tensor>& zeros, int64_t group, int64_t glu,
               const std::optional<torch::Tensor>& partial, const std::optional<torch::Tensor>& counters,
               const std::optional<torch::Tensor>& act_scale);
// The CTAs mm_prompt launches for m rows of an n x k matrix with these weights, activations and splits, given
// partial_elements of partial and `counters` counters (its pre-pass not counted).
int64_t prompt_ctas(int64_t m, int64_t n, int64_t k, int64_t weights, int64_t acts, int64_t splits,
                    int64_t partial_elements, int64_t counters);
