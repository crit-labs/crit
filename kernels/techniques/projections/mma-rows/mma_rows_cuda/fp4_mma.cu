// The code row tile (code_tile.cuh) for NVFP4 weights: rows in NVFP4, one code row each or a pair.
#include "code_tile.cuh"

namespace crit::kernels::mma_rows {

cudaError_t decode_fp4_mma(const Problem& p, cudaStream_t stream) {
  return terms_of(p.acts) == 2 ? decode_codes<kNvfp4, 2>(p, stream) : decode_codes<kNvfp4, 1>(p, stream);
}
bool owns_fp4_mma(const Problem& p) {
  return terms_of(p.acts) == 2 ? owns_codes<kNvfp4, 2>(p) : owns_codes<kNvfp4, 1>(p);
}

}  // namespace crit::kernels::mma_rows
