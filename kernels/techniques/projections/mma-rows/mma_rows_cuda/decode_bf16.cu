// The row tile on the BF16 MMA for BF16 weights (bf16_mma.cuh, tile_formats.h).
#include "bf16_mma.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_bf16(const Problem& p, cudaStream_t stream) { return decode_on<kBf16>(p, stream); }

}  // namespace crit::kernels::mma_rows
