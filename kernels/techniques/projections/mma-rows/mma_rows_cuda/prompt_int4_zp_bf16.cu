// The prompt tile for INT4 (zero point) weights and BF16 activations (prompt_tile.cuh, tile_formats.h).
#include "prompt_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t prompt_int4_zp_bf16(const Problem& p, cudaStream_t stream, int* ctas) {
  return launch_prompt<kInt4Zp, kActBf16>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
