// The code row tile (code_tile.cuh) for FP8 weights: rows as pairs in E4M3.
#include "code_tile.cuh"

namespace crit::kernels::mma_rows {

cudaError_t decode_fp8_pair(const Problem& p, cudaStream_t stream) { return decode_codes<kFp8, 2>(p, stream); }
bool owns_fp8_pair(const Problem& p) { return owns_codes<kFp8, 2>(p); }

}  // namespace crit::kernels::mma_rows
