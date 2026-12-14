// The prompt tile for BF16 weights and BF16 activations (prompt_tile.cuh, tile_formats.h).
#include "prompt_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t prompt_bf16_bf16(const Problem& p, cudaStream_t stream, int* ctas) {
  return launch_prompt<kBf16, kActBf16>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
