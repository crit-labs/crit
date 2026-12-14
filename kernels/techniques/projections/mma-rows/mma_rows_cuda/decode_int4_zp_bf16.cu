// The decode tile for INT4 (zero point) weights and BF16 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_int4_zp_bf16(const Problem& p, cudaStream_t stream) {
  return by_tile<kInt4Zp, kActBf16>(p, stream);
}

int decode_ctas_int4_zp() {
  return resident_ctas<kInt4Zp>();
}

}  // namespace crit::kernels::mma_rows
