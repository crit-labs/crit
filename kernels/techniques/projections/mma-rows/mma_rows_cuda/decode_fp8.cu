// The row tile on the BF16 MMA for FP8 weights (bf16_mma.cuh, tile_formats.h).
#include "bf16_mma.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_fp8(const Problem& p, cudaStream_t stream) { return decode_on<kFp8>(p, stream); }
bool owns_fp8(const Problem& p) { return owns_on<kFp8>(p); }

}  // namespace crit::kernels::mma_rows
