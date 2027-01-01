// The code prompt tile (code_prompt.cuh) for FP8 weights times rows as pairs in E4M3.
#include "code_prompt.cuh"

namespace crit::kernels::mma_rows {

cudaError_t prompt_fp8_pair(const Problem& p, cudaStream_t stream, int* ctas) {
  return prompt_codes<kFp8, 2>(p, stream, ctas);
}

}  // namespace crit::kernels::mma_rows
