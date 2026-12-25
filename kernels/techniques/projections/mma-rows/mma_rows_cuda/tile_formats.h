// mma-rows' tiles' launches for one weight format (and activations), each compiled in a file of its own: a build compiles a
// tile's template copies for every configuration its tuning answers a format with, and one file of them all was a first
// build's longest compile (194 s of nvcc for the prompt tile and mma-rows' shipped table). mma_rows.cu and
// prompt_tile.cu dispatch a call to them, for the weight formats the build compiled (crit_formats.h: kernel.json's
// formats).
#pragma once
#include "mma_rows.h"

namespace crit::kernels::mma_rows {

// The row tile on the BF16 MMA (bf16_mma.cuh's decode_on and owns_on<WF>), BF16 activations or the values of quantized
// ones: decode_<weights>.cu.
cudaError_t decode_nvfp4(const Problem& p, cudaStream_t stream);
cudaError_t decode_fp8(const Problem& p, cudaStream_t stream);
cudaError_t decode_mxfp8(const Problem& p, cudaStream_t stream);
cudaError_t decode_bf16(const Problem& p, cudaStream_t stream);
cudaError_t decode_int4_zp(const Problem& p, cudaStream_t stream);
bool owns_nvfp4(const Problem& p);   // owns_rows() for the formats that take quantized activations
bool owns_fp8(const Problem& p);

// The prompt tile (prompt_tile.cuh's launch_prompt<WF, ACT>; ctas: its CTAs counted instead):
// prompt_<weights>_<activations>.cu.
cudaError_t prompt_nvfp4_bf16(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_nvfp4_nvfp4(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_fp8_bf16(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_fp8_rows(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_mxfp8_bf16(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_bf16_bf16(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_int4_zp_bf16(const Problem& p, cudaStream_t stream, int* ctas);

}  // namespace crit::kernels::mma_rows
