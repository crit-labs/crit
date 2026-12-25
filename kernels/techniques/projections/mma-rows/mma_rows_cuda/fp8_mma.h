// The E4M3 tensor-core path of mma-rows (activations kActFp8Mma): FP8 weights times activation rows quantized to E4M3,
// both as codes on mma.m16n8k32 (the block-scaled kind::mxf8f6f4 with unit scales where the target has it, twice the
// plain instruction's rate: crit_kcore/mma_fp8.cuh).
#pragma once
#include <cuda_runtime.h>

#include "mma_rows.h"

namespace crit::kernels::mma_rows {

constexpr int kFp8Step = 256;    // the FP8 MMA's step: 256 bytes of a row, a quad's 64 bytes a lane, eight k32 MMAs

cudaError_t decode_fp8_mma(const Problem& p, cudaStream_t stream);   // enqueue()'s calls with kActFp8Mma
bool owns_fp8_mma(const Problem& p);                                 // owns_rows() for them

}  // namespace crit::kernels::mma_rows
