// The decode tile for NVFP4 weights and NVFP4 activations (decode_tile.cuh, tile_formats.h).
#include "decode_tile.cuh"
#include "tile_formats.h"

#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the tiles' dispatch)

namespace crit::kernels::mma_rows {

cudaError_t decode_nvfp4_nvfp4(const Problem& p, cudaStream_t stream) {
  return by_tile<kNvfp4, kActNvfp4>(p, stream);
}

}  // namespace crit::kernels::mma_rows

#endif
