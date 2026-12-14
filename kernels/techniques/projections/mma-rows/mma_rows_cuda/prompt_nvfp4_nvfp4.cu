// The prompt tile for NVFP4 weights and NVFP4 activations (prompt_tile.cuh, tile_formats.h).
#include "prompt_tile.cuh"
#include "tile_formats.h"

#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the tiles' dispatch)

namespace crit::kernels::mma_rows {

cudaError_t prompt_nvfp4_nvfp4(const Problem& p, cudaStream_t stream, int* ctas) {
  return launch_prompt<kNvfp4, kActNvfp4>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows

#endif
