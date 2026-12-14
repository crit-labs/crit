// The decode tile for FP8 weights and FP8 row activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the tiles' dispatch)

namespace crit::kernels::mma_rows {

cudaError_t decode_fp8_rows(const Problem& p, cudaStream_t stream) {
  return by_tile<kFp8, kActFp8Rows>(p, stream);
}

}  // namespace crit::kernels::mma_rows

#endif
