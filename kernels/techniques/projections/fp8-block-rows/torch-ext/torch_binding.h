#pragma once

#include "crit_kcore/torch.cuh"

// table: one Matrix per matrix (uint8); jobs: RowJob or GemmJob records (uint8); codes [rows, cols] uint8 E4M3 and
// scales [rows, cols / group] fp32: the quantized activations; out [rows, out_ld] fp32.
void rows(const torch::Tensor& table, const torch::Tensor& jobs, int64_t max_rows, const torch::Tensor& codes,
          const torch::Tensor& scales, int64_t group, torch::Tensor& out);
void gemm(const torch::Tensor& table, const torch::Tensor& jobs, int64_t max_rows, int64_t max_count,
          const torch::Tensor& codes, const torch::Tensor& scales, int64_t group, torch::Tensor& out);
// order 0: the plain activations; 1: quantize's visit order (codes' blocks in the kernel core's VisitOrder, scales
// [cols / group, rows]).
void gemm_staged(const torch::Tensor& table, const torch::Tensor& jobs, int64_t max_rows, int64_t max_count,
                 const torch::Tensor& codes, const torch::Tensor& scales, int64_t group, int64_t order,
                 torch::Tensor& out);
// The prompt GEMM accumulated in the tensor cores (not the declared order); mx: the scales are MXFP8's powers of two.
// out fp32 or bf16.
void gemm_native(const torch::Tensor& table, const torch::Tensor& jobs, int64_t max_rows, int64_t max_count,
                 const torch::Tensor& codes, const torch::Tensor& scales, int64_t group, bool mx, torch::Tensor& out);
// The same for matrices whose scales do not change along K and one activation scale a token (scales [rows, 1]): the
// scales applied in the epilogue; out fp32 or bf16.
void gemm_native_channel(const torch::Tensor& table, const torch::Tensor& jobs, int64_t max_rows, int64_t max_count,
                         const torch::Tensor& codes, const torch::Tensor& scales, torch::Tensor& out);
// x [rows, cols] fp32 or bf16 -> codes uint8 E4M3 and scales fp32 per group (kind 0: MXFP8, 1: amax / 448), in the
// plain order (0: scales [rows, cols / group]) or gemm_staged's visit order (1: scales [cols / group, rows]).
void quantize(const torch::Tensor& x, int64_t group, int64_t kind, int64_t order, torch::Tensor& codes,
              torch::Tensor& scales);
// The same codes times their scales, out [rows, cols] bf16, in one launch.
void quantized_values(const torch::Tensor& x, int64_t group, int64_t kind, torch::Tensor& out);
