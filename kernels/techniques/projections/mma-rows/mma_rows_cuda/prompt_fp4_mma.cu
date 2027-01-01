// The code prompt tile (code_prompt.cuh) for NVFP4 weights times NVFP4 rows.
#include "code_prompt.cuh"

namespace crit::kernels::mma_rows {

cudaError_t prompt_fp4_mma(const Problem& p, cudaStream_t stream, int* ctas) {
  return prompt_codes<kNvfp4, 1>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
