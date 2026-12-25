// The row tile on the BF16 MMA for MXFP8 weights (bf16_mma.cuh, tile_formats.h).
#include "bf16_mma.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_mxfp8(const Problem& p, cudaStream_t stream) { return decode_on<kMxfp8>(p, stream); }

}  // namespace crit::kernels::mma_rows
