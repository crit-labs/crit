// The decode tile for NVFP4 weights and BF16 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_nvfp4_bf16(const Problem& p, cudaStream_t stream) {
  return by_tile<kNvfp4, kActBf16>(p, stream);
}

int decode_ctas_nvfp4() {
  return resident_ctas<kNvfp4>();
}

}  // namespace crit::kernels::mma_rows
