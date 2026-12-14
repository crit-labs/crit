// The prompt tile for MXFP8 weights and BF16 activations (prompt_tile.cuh, tile_formats.h).
#include "prompt_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t prompt_mxfp8_bf16(const Problem& p, cudaStream_t stream, int* ctas) {
  return launch_prompt<kMxfp8, kActBf16>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
