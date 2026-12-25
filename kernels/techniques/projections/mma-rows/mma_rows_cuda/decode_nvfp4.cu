// The row tile on the BF16 MMA for NVFP4 weights (bf16_mma.cuh, tile_formats.h).
#include "bf16_mma.cuh"
#include "tile_formats.h"

namespace crit::kernels::mma_rows {

cudaError_t decode_nvfp4(const Problem& p, cudaStream_t stream) { return decode_on<kNvfp4>(p, stream); }
bool owns_nvfp4(const Problem& p) { return owns_on<kNvfp4>(p); }

}  // namespace crit::kernels::mma_rows
