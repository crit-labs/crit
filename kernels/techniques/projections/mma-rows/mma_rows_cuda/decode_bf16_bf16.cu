// The decode tile for BF16 weights and BF16 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_bf16_bf16(const Problem& p, cudaStream_t stream) {
  return by_tile<kBf16, kActBf16>(p, stream);
}

int decode_ctas_bf16() {
  return resident_ctas<kBf16>();
}

}  // namespace crit::kernels::mma_rows
