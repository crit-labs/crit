// The decode tile for FP8 weights and BF16 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_fp8_bf16(const Problem& p, cudaStream_t stream) {
  return by_tile<kFp8, kActBf16>(p, stream);
}

int decode_ctas_fp8() {
  return resident_ctas<kFp8>();
}

}  // namespace crit::kernels::mma_rows
