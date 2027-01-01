#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "mm_rows(Tensor x, Tensor w, Tensor? scales, Tensor? row_scale, int weights, int acts, float input_scale, "
      "bool blocked, int splits, Tensor(c!)? scratch, Tensor! out, Tensor? zeros=None, int group=0, "
      "Tensor? act_scale=None, int epilogue=0, int parts=1, int rank=0, float inverse=1, float factor=1, "
      "Tensor(d!)? gates=None, Tensor? streams=None, int gate_act=0, Tensor(a!)? partial=None, "
      "Tensor(b!)? counters=None) -> ()");
  ops.def("owns_rows(int m, int n, int k, int weights, int acts, int splits) -> bool");
  ops.def("quantize_fp8_rows(Tensor x, Tensor! q, Tensor! scale) -> ()");
  ops.def("quantize_nvfp4(Tensor x, float input_scale, Tensor! codes, Tensor! scales) -> ()");
  ops.def("quantize_nvfp4_rows(Tensor x, Tensor! codes, Tensor! scales, Tensor! row_scale) -> ()");
  ops.def("step_values(int weights) -> int");
  ops.def("fp4_mma(Tensor like) -> bool");
  ops.def("fp8_mma(Tensor like) -> bool");
  ops.def("fp8_pair(Tensor like) -> bool");
  ops.def("scratch_bytes(int rows, int k, int acts) -> int");
  ops.def(
      "mm_prompt(Tensor x, Tensor w, Tensor? scales, Tensor? row_scale, int weights, int acts, float input_scale, "
      "bool blocked, int splits, Tensor(c!)? scratch, Tensor! out, Tensor? zeros=None, int group=0, int glu=0, "
      "Tensor(a!)? partial=None, Tensor(b!)? counters=None, Tensor? act_scale=None) -> ()");
  ops.def(
      "prompt_ctas(int m, int n, int k, int weights, int acts, int splits, int partial_elements, int counters) -> int");
#if defined(CUDA_KERNEL)
  ops.impl("mm_rows", torch::kCUDA, &mm_rows);
  ops.impl("owns_rows", &owns_rows);
  ops.impl("quantize_fp8_rows", torch::kCUDA, &quantize_fp8_rows);
  ops.impl("quantize_nvfp4", torch::kCUDA, &quantize_nvfp4);
  ops.impl("quantize_nvfp4_rows", torch::kCUDA, &quantize_nvfp4_rows);
  ops.impl("step_values", &step_values);
  ops.impl("fp4_mma", torch::kCUDA, &fp4_mma);
  ops.impl("fp8_mma", torch::kCUDA, &fp8_mma);
  ops.impl("fp8_pair", torch::kCUDA, &fp8_pair);
  ops.impl("scratch_bytes", &scratch_bytes);
  ops.impl("mm_prompt", torch::kCUDA, &mm_prompt);
  ops.impl("prompt_ctas", &prompt_ctas);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
