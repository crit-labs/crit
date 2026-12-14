// The prompt tile for FP8 weights and FP8 row activations (prompt_tile.cuh, tile_formats.h).
#include "prompt_tile.cuh"
#include "tile_formats.h"

#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the tiles' dispatch)

namespace crit::kernels::mma_rows {

cudaError_t prompt_fp8_rows(const Problem& p, cudaStream_t stream, int* ctas) {
  return launch_prompt<kFp8, kActFp8Rows>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows

#endif
