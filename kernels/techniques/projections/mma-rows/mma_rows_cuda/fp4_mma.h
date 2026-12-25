// The block-scaled FP4 MMA path of mma-rows (activations kActNvfp4Mma): NVFP4 weights with blocked scales times the
// activations quantized to NVFP4, both as E2M1 codes with their UE4M3 block scales on mma.sync kind::mxf4nvf4.
#pragma once
#include <cuda_runtime.h>

#include "mma_rows.h"

namespace crit::kernels::mma_rows {

constexpr int kFp4Step = 128;    // the FP4 MMA's step: 64 bytes of a row (two k64 MMAs), a quad's 16 bytes a lane

cudaError_t decode_fp4_mma(const Problem& p, cudaStream_t stream);   // enqueue()'s calls with kActNvfp4Mma (fp4_mma.cu)
bool owns_fp4_mma(const Problem& p);                                 // owns_rows() for them

// The FP4 prompt tile (fp4_prompt.cu): out [M][N] for any number of rows M >= 1, every element with the bits
// decode_fp4_mma() gives it at any row count (the same Problem: weights, blocked scales, input scale, splits), each
// weight reused for the CTA's tokens. `partial` (partial_size) and `counters` (counter_count) let a tile's splits run in
// several CTAs, as enqueue_prompt()'s.
cudaError_t enqueue_prompt_fp4(const Problem& p, cudaStream_t stream);
// The CTAs enqueue_prompt_fp4() launches for the projection of p (its quantizer not counted; 0 on an error).
int prompt_fp4_ctas(const Problem& p);

}  // namespace crit::kernels::mma_rows
