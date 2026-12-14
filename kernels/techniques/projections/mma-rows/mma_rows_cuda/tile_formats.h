// mma-rows' two tiles' launches for one weight format and activations, each compiled in a file of its own
// (<tile>_<weights>_<acts>.cu): a build compiles a tile's template copies for every configuration its tuning answers a
// format with, and one file of them all was a first build's longest compile (194 s of nvcc for the prompt tile and
// mma-rows' shipped table, 84 s for the decode tile). mma_rows.cu and prompt_tile.cu dispatch a call to them, for the
// weight formats the build compiled (crit_formats.h: kernel.json's formats).
#pragma once
#include "mma_rows.h"

namespace crit::kernels::mma_rows {

// The decode tile (decode_tile.cuh's by_tile<WF, ACT>) and its resident CTAs a multiprocessor for BF16 activations
// (decode_ctas).
cudaError_t decode_nvfp4_bf16(const Problem& p, cudaStream_t stream);    // decode_nvfp4_bf16.cu
cudaError_t decode_nvfp4_nvfp4(const Problem& p, cudaStream_t stream);   // decode_nvfp4_nvfp4.cu
cudaError_t decode_fp8_bf16(const Problem& p, cudaStream_t stream);      // decode_fp8_bf16.cu
cudaError_t decode_fp8_rows(const Problem& p, cudaStream_t stream);      // decode_fp8_rows.cu
cudaError_t decode_mxfp8_bf16(const Problem& p, cudaStream_t stream);    // decode_mxfp8_bf16.cu
cudaError_t decode_bf16_bf16(const Problem& p, cudaStream_t stream);     // decode_bf16_bf16.cu
cudaError_t decode_int4_zp_bf16(const Problem& p, cudaStream_t stream);  // decode_int4_zp_bf16.cu
int decode_ctas_nvfp4();     // decode_nvfp4_bf16.cu
int decode_ctas_fp8();       // decode_fp8_bf16.cu
int decode_ctas_mxfp8();     // decode_mxfp8_bf16.cu
int decode_ctas_bf16();      // decode_bf16_bf16.cu
int decode_ctas_int4_zp();   // decode_int4_zp_bf16.cu

// The prompt tile (prompt_tile.cuh's launch_prompt<WF, ACT>; ctas: its CTAs counted instead).
cudaError_t prompt_nvfp4_bf16(const Problem& p, cudaStream_t stream, int* ctas);    // prompt_nvfp4_bf16.cu
cudaError_t prompt_nvfp4_nvfp4(const Problem& p, cudaStream_t stream, int* ctas);   // prompt_nvfp4_nvfp4.cu
cudaError_t prompt_fp8_bf16(const Problem& p, cudaStream_t stream, int* ctas);      // prompt_fp8_bf16.cu
cudaError_t prompt_fp8_rows(const Problem& p, cudaStream_t stream, int* ctas);      // prompt_fp8_rows.cu
cudaError_t prompt_mxfp8_bf16(const Problem& p, cudaStream_t stream, int* ctas);    // prompt_mxfp8_bf16.cu
cudaError_t prompt_bf16_bf16(const Problem& p, cudaStream_t stream, int* ctas);     // prompt_bf16_bf16.cu
cudaError_t prompt_int4_zp_bf16(const Problem& p, cudaStream_t stream, int* ctas);  // prompt_int4_zp_bf16.cu

}  // namespace crit::kernels::mma_rows
