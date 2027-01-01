// The code tiles of mma-rows (activations kActNvfp4Mma, kActNvfp4Pair, kActFp8Pair): both operands as codes on the
// tensor-core instruction for them, 32 bytes of a weight row an MMA, in the operands' own layout. NVFP4 weights with
// blocked scales times NVFP4 rows on mma.sync kind::mxf4nvf4 m16n8k64 (E2M1 codes with a UE4M3 scale per 16 values on
// both), FP8 weights times E4M3 rows on the E4M3 m16n8k32 (crit_kcore/mma_fp8.cuh).
#pragma once
#include <cuda_runtime.h>

#include "mma_rows.h"

namespace crit::kernels::mma_rows {

// enqueue()'s calls with these acts (code_tile.cuh), a file a weight format, and owns_rows() for them.
cudaError_t decode_fp4_mma(const Problem& p, cudaStream_t stream);
cudaError_t decode_fp8_pair(const Problem& p, cudaStream_t stream);
bool owns_fp4_mma(const Problem& p);
bool owns_fp8_pair(const Problem& p);

// The code prompt tile (code_prompt.cuh): out [M][N] for any number of rows M >= 1, every element with the bits the code
// row tile gives it at any row count (the same Problem: weights, blocked scales, input scale, splits), each weight
// reused for the CTA's tokens. `partial` (partial_size) and `counters` (counter_count) let a tile's splits run in
// several CTAs, as enqueue_prompt()'s. enqueue_prompt_codes() quantizes the rows and launches the acts' tile, prompt_*
// one each (ctas: its CTAs counted instead).
cudaError_t enqueue_prompt_codes(const Problem& p, cudaStream_t stream);
int prompt_code_ctas(const Problem& p);   // the CTAs of the projection of p (its quantizer not counted; 0 on an error)
cudaError_t prompt_fp4_mma(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_fp4_pair(const Problem& p, cudaStream_t stream, int* ctas);
cudaError_t prompt_fp8_pair(const Problem& p, cudaStream_t stream, int* ctas);

}  // namespace crit::kernels::mma_rows
