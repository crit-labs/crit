// The decode tile for MXFP8 weights and BF16 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_mxfp8_bf16(const Problem& p, cudaStream_t stream) {
  return by_tile<kMxfp8, kActBf16>(p, stream);
}

int decode_ctas_mxfp8() {
  return resident_ctas<kMxfp8>();
}

}  // namespace crit::kernels::mma_rows
