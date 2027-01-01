// The code prompt tile (code_prompt.cuh) for NVFP4 weights times rows as pairs in NVFP4.
#include "code_prompt.cuh"

namespace crit::kernels::mma_rows {

cudaError_t prompt_fp4_pair(const Problem& p, cudaStream_t stream, int* ctas) {
  return prompt_codes<kNvfp4, 2>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
